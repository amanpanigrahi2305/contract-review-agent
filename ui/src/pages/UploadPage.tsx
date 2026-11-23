import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type ContractSummary } from "../api";
import { StatusBadge } from "../components";

interface UploadNote {
  name: string;
  message: string;
  ok: boolean;
}

const ACCEPT = ".pdf,.txt";

export default function UploadPage() {
  const [contracts, setContracts] = useState<ContractSummary[]>([]);
  const [notes, setNotes] = useState<UploadNote[]>([]);
  const [dragging, setDragging] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setContracts(await api.listContracts());
      setLoadError(null);
    } catch (e) {
      setLoadError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [refresh]);

  async function uploadFiles(files: FileList | File[]) {
    for (const file of Array.from(files)) {
      try {
        const r = await api.upload(file);
        const message = r.duplicate ? "Already uploaded: showing the existing result." : "Uploaded. Processing...";
        setNotes((n) => [{ name: file.name, message, ok: true }, ...n].slice(0, 8));
      } catch (e) {
        setNotes((n) => [{ name: file.name, message: (e as Error).message, ok: false }, ...n].slice(0, 8));
      }
    }
    void refresh();
  }

  return (
    <section>
      <h1>Upload contracts</h1>
      <label
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void uploadFiles(e.dataTransfer.files);
        }}
      >
        <input
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          onChange={(e) => e.target.files && void uploadFiles(e.target.files)}
        />
        <strong>Drop PDF or TXT files here</strong>
        <span className="muted">or click to choose. Max 10 MB each. The same file is never processed twice.</span>
      </label>

      {notes.length > 0 && (
        <ul className="notes">
          {notes.map((n, i) => (
            <li key={i} className={n.ok ? "ok" : "error"}>
              <strong>{n.name}</strong>: {n.message}
            </li>
          ))}
        </ul>
      )}

      <h2>Contracts</h2>
      {loadError && <p className="error">Could not load contracts: {loadError}</p>}
      {contracts.length === 0 ? (
        <p className="muted">No contracts yet.</p>
      ) : (
        <table className="grid">
          <thead>
            <tr>
              <th>File</th>
              <th>Status</th>
              <th>To review</th>
              <th>Pages</th>
              <th>Cost</th>
              <th>Uploaded</th>
            </tr>
          </thead>
          <tbody>
            {contracts.map((c) => (
              <tr key={c.id}>
                <td>
                  <Link to={`/contracts/${c.id}`}>{c.filename}</Link>
                  {c.error && <div className="error small">{c.error}</div>}
                  {c.stop_reason && <div className="warn small">Partial result: {c.stop_reason.replace(/_/g, " ")}</div>}
                </td>
                <td>
                  <StatusBadge status={c.status} />
                </td>
                <td>{c.pending_reviews || ""}</td>
                <td>{c.n_pages}</td>
                <td>${c.cost_usd.toFixed(4)}</td>
                <td className="small">{new Date(c.created_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
