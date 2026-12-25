import type { BatchItem } from "../useBatch";

interface Props {
  items: BatchItem[];
  onRetry: (id: number) => void;
  onRemove: (id: number) => void;
}

export default function BatchList({ items, onRetry, onRemove }: Props) {
  if (!items.length) return null;
  return (
    <section className="panel" aria-live="polite">
      <h3>Converting</h3>
      <ul className="batch">
        {items.map((i) => (
          <li key={i.id}>
            <b title={i.file.name}>{i.file.name}</b>
            {i.status === "error" ? (
              <>
                <span className="batch-error">{i.error}</span>
                <span className="batch-actions">
                  <button className="chip" onClick={() => onRetry(i.id)}>Try again</button>
                  <button className="chip" onClick={() => onRemove(i.id)}>Remove</button>
                </span>
              </>
            ) : (
              <>
                <span className="muted">{i.status === "queued" ? "Waiting for its turn…" : i.log[i.log.length - 1] ?? "Starting…"}</span>
                <span className={`batch-bar ${i.status}`} />
              </>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
