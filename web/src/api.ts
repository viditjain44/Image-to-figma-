import type { Doc, Job, JobSummary, Options } from "./types";

export class SignedOut extends Error {}

async function check(r: Response): Promise<Response> {
  if (r.ok) return r;
  const text = await r.text();
  let detail = text;
  try { detail = JSON.parse(text).detail ?? text; } catch { /* not JSON */ }
  if (r.status === 401) throw new SignedOut(detail);
  throw new Error(typeof detail === "string" ? detail : `${r.status} ${text}`);
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await check(await fetch(`/api${path}`, init));
  return r.json() as Promise<T>;
}

const CHUNK = 4_000_000; // Vercel rejects requests over 4.5 MB, so bigger images go up in pieces

/** Starts a conversion. A server takes one image at a time; when Vercel picks a busy one, try again:
 *  it adds servers under load, and otherwise the busy one frees up. */
async function startConversion(form: FormData, onLog: (line: string) => void): Promise<Response> {
  const giveUp = Date.now() + 15 * 60_000;
  for (let tries = 0; ; tries++) {
    const r = await fetch("/api/convert/stream", { method: "POST", body: form });
    if (r.status !== 429 || Date.now() > giveUp) return check(r);
    if (tries === 0) onLog("Waiting for a free server…");
    await new Promise((done) => setTimeout(done, 2000 + Math.random() * 3000));
  }
}

/** Cloud version: the whole conversion is one request that reports progress line by line. */
async function convertStream(file: File, options: Options, onLog: (line: string) => void): Promise<Doc> {
  const form = new FormData();
  form.append("options", JSON.stringify(options));
  form.append("name", file.name);
  if (file.size <= CHUNK) {
    form.append("image", file, file.name);
  } else {
    const id = crypto.randomUUID().replace(/-/g, "");
    const chunks = Math.ceil(file.size / CHUNK);
    if (chunks > 10) throw new Error("This image is over 40 MB. Please export a smaller version.");
    for (let n = 0; n < chunks; n++) {
      onLog(`Uploading ${n + 1}/${chunks}…`);
      await check(await fetch(`/api/uploads/${id}/${n}`, { method: "PUT", body: file.slice(n * CHUNK, (n + 1) * CHUNK) }));
    }
    form.append("upload_id", id);
    form.append("chunks", String(chunks));
  }
  const r = await startConversion(form, onLog);
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  while (true) {
    const { value, done } = await reader.read();
    const lines = (rest + (value ?? "")).split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line) as { log?: string; error?: string; document?: Doc };
      if (event.log) onLog(event.log);
      if (event.error) throw new Error(event.error);
      if (event.document) return event.document;
    }
    if (done) throw new Error("The server stopped before the conversion finished. Try again, or use a smaller image.");
  }
}

export const fileUrl = (path: string) => `/files/${path}`;

export const api = {
  health: () => call<{ ok: boolean; cloud?: boolean }>("/health"),
  signIn: (password: string) => {
    const form = new FormData();
    form.append("password", password);
    return call<{ token: string }>("/login", { method: "POST", body: form });
  },
  signOut: () => call<{ ok: boolean }>("/logout", { method: "POST" }),
  convertStream,
  defaults: () => call<Options>("/defaults"),
  jobs: () => call<JobSummary[]>("/jobs"),
  job: (id: string) => call<Job>(`/jobs/${id}`),
  convert: (file: File, options: Options) => {
    const form = new FormData();
    form.append("image", file, file.name);
    form.append("options", JSON.stringify(options));
    return call<{ job_id: string; position_in_queue: number }>("/convert", { method: "POST", body: form });
  },
  save: (doc: Doc) =>
    call<{ ok: boolean }>(`/jobs/${doc.job_id}/document`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(doc),
    }),
};
