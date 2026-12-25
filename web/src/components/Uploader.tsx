import { useState } from "react";
import type { Options } from "../types";

interface Props {
  cloud: boolean;
  options: Options;
  setOptions: (o: Options) => void;
  busy: boolean;
  onConvert: (files: File[]) => void;
}

export default function Uploader({ cloud, options, setOptions, busy, onConvert }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [preview, setPreview] = useState("");
  const [over, setOver] = useState(false);

  const show = (chosen: File[]) => {
    setFiles(chosen);
    setPreview((old) => { if (old) URL.revokeObjectURL(old); return chosen.length ? URL.createObjectURL(chosen[0]) : ""; });
  };
  const pick = (list?: FileList | null) => {
    const images = [...(list ?? [])].filter((f) => f.type.startsWith("image/"));
    if (images.length) show(cloud ? images : images.slice(0, 1)); // on the Mac: one at a time
  };

  const set = <K extends keyof Options>(k: K, v: Options[K]) => setOptions({ ...options, [k]: v });

  return (
    <section className="panel">
      <label
        className={`drop${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
      >
        <input type="file" accept="image/*" multiple={cloud} hidden
          onChange={(e) => { pick(e.target.files); e.target.value = ""; }} />
        {preview ? (
          <>
            <img src={preview} alt="" />
            <span className="muted">{files.length > 1 ? `${files.length} images` : files[0]?.name}</span>
          </>
        ) : (
          <span>{cloud ? "Drop one or more images, or click to choose" : "Drop an image or click to choose"}<br /><span className="muted">or paste a screenshot anywhere (⌘V)</span></span>
        )}
      </label>

      <div className="opts">
        <label className="check">
          <input type="checkbox" checked={options.cutout_subject} onChange={(e) => set("cutout_subject", e.target.checked)} />
          Cut out main subject
        </label>
        {!cloud && ( /* needs Ollama, which only runs on your own computer */
          <label className="check">
            <input type="checkbox" checked={options.use_llm} onChange={(e) => set("use_llm", e.target.checked)} />
            AI labels (Qwen3-VL)
          </label>
        )}
        <label>
          Scale
          <select value={options.scale} onChange={(e) => set("scale", +e.target.value)}>
            <option value={1}>1× (ad / export)</option>
            <option value={2}>2× (retina screenshot)</option>
          </select>
        </label>
        <label>Sans font<input value={options.sans_font} onChange={(e) => set("sans_font", e.target.value)} /></label>
        <label>Serif font<input value={options.serif_font} onChange={(e) => set("serif_font", e.target.value)} /></label>
      </div>

      <button className="primary" disabled={!files.length || busy}
        onClick={() => { onConvert(files); if (cloud) show([]); }}>
        {busy ? "Converting…" : files.length > 1 ? `Convert ${files.length} images` : "Convert"}
      </button>
    </section>
  );
}
