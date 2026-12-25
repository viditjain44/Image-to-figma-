import { useCallback, useEffect, useRef, useState } from "react";
import { api, SignedOut } from "./api";
import type { Doc, Options } from "./types";

export interface BatchItem {
  id: number;
  file: File;
  options: Options;
  status: "queued" | "running" | "error";
  log: string[];
  error: string;
}

const AT_ONCE = 5;

/** Converts several images side by side (cloud version). Finished ones leave the list: from then on
 *  they are saved conversions like any other. */
export function useBatch(onDone: (doc: Doc, alone: boolean) => void, onSignedOut: () => void) {
  const [items, setItems] = useState<BatchItem[]>([]);
  const nextId = useRef(1);
  const started = useRef(new Set<number>());
  const alone = useRef(new Set<number>()); // dropped on its own, so open it when it is ready
  const callbacks = useRef({ onDone, onSignedOut });
  callbacks.current = { onDone, onSignedOut };

  const patch = useCallback((id: number, change: (i: BatchItem) => BatchItem) =>
    setItems((all) => all.map((i) => (i.id === id ? change(i) : i))), []);

  const add = useCallback((files: File[], options: Options) => {
    const fresh = files.map((file): BatchItem =>
      ({ id: nextId.current++, file, options, status: "queued", log: [], error: "" }));
    if (fresh.length === 1) alone.current.add(fresh[0].id);
    setItems((all) => [...all, ...fresh]);
  }, []);

  const remove = useCallback((id: number) => setItems((all) => all.filter((i) => i.id !== id)), []);

  const retry = useCallback((id: number) => {
    started.current.delete(id);
    patch(id, (i) => ({ ...i, status: "queued", log: [], error: "" }));
  }, [patch]);

  useEffect(() => {
    let free = AT_ONCE - items.filter((i) => i.status === "running").length;
    for (const item of items) {
      if (free <= 0) break;
      if (item.status !== "queued" || started.current.has(item.id)) continue;
      started.current.add(item.id);
      free--;
      patch(item.id, (i) => ({ ...i, status: "running" }));
      api.convertStream(item.file, item.options, (line) => patch(item.id, (i) => ({ ...i, log: [...i.log, line] })))
        .then((doc) => {
          remove(item.id);
          callbacks.current.onDone(doc, alone.current.has(item.id));
        })
        .catch((e) => {
          patch(item.id, (i) => ({ ...i, status: "error", error: e instanceof Error ? e.message : String(e) }));
          if (e instanceof SignedOut) callbacks.current.onSignedOut();
        });
    }
  }, [items, patch, remove]);

  // Closing the tab stops the conversions that are still going
  const active = items.some((i) => i.status !== "error");
  useEffect(() => {
    if (!active) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [active]);

  return { items, add, remove, retry };
}
