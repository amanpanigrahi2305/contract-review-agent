import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Clause, type ContractDetail, type ContractText } from "../api";
import { ConfidenceBadge, flagText, HighlightedText, PresentCell, StatusBadge } from "../components";

export default function ContractPage() {
  const { id = "" } = useParams();
  const [detail, setDetail] = useState<ContractDetail | null>(null);
  const [text, setText] = useState<ContractText | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function load() {
      try {
        const d = await api.getContract(id);
        if (stop) return;
        setDetail(d);
        setError(null);
        if (d.status === "queued" || d.status === "processing") timer = setTimeout(load, 1500);
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
    }
    void load();
    api.getText(id).then(setText, (e: Error) => setError(e.message));
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
    };
  }, [id]);

  if (error) return <p className="error">{error}</p>;
  if (!detail) return <p className="muted">Loading...</p>;

  const clause: Clause | undefined = detail.clauses.find((c) => c.clause === selected);
  const busy = detail.status === "queued" || detail.status === "processing";

  return (
    <section>
      <div className="title-row">
        <h1>{detail.filename}</h1>
        <StatusBadge status={detail.status} />
        <a className="button secondary" href={api.exportUrl(detail.id)} download>
          Export CSV
        </a>
      </div>
      <p className="muted small">
        {detail.n_pages} page(s) · {detail.model_calls} model calls · ${detail.cost_usd.toFixed(4)}
        {detail.latency_ms != null && ` · ${(detail.latency_ms / 1000).toFixed(1)} s`}
        {detail.pending_reviews > 0 && (
          <>
            {" · "}
            <Link to="/review">{detail.pending_reviews} to review</Link>
          </>
        )}
      </p>
      {detail.stop_reason && (
        <p className="warn">Partial result ({detail.stop_reason.replace(/_/g, " ")}): clauses marked "not processed" were skipped.</p>
      )}
      {busy && <p className="muted">Processing. This page updates by itself.</p>}

      <div className="split">
        <div className="pane">
          <table className="grid clickable">
            <thead>
              <tr>
                <th>Clause</th>
                <th>Present</th>
                <th>Value</th>
                <th>Confidence</th>
                <th>Page</th>
              </tr>
            </thead>
            <tbody>
              {detail.clauses.map((c) => (
                <tr
                  key={c.clause}
                  className={`${c.clause === selected ? "selected" : ""} ${c.status === "needs_review" || c.status === "missing" ? "flagged" : ""}`}
                  onClick={() => setSelected(c.clause)}
                >
                  <td>
                    {c.label}
                    {c.status === "reviewed" && <span className="badge reviewed">reviewed</span>}
                  </td>
                  <td>
                    <PresentCell clause={c} />
                  </td>
                  <td>{c.normalized_value ?? ""}</td>
                  <td>
                    <ConfidenceBadge clause={c} />
                  </td>
                  <td>{c.page ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {clause && (
            <div className="card">
              <h3>{clause.label}</h3>
              {clause.reason && <p>{clause.reason}</p>}
              {clause.quote && clause.start_char == null && (
                <p className="error small">This quote was not found in the contract text (ungrounded):</p>
              )}
              {clause.quote && clause.present === false && (
                <p className="warn small">Candidate passage, not accepted as this clause:</p>
              )}
              {clause.quote && <blockquote>{clause.quote}</blockquote>}
              {clause.start_char != null && (
                <p className="muted small">
                  Characters {clause.start_char}–{clause.end_char}, page {clause.page}
                </p>
              )}
              {clause.flags.length > 0 && (
                <ul className="flags">
                  {clause.flags.map((f) => (
                    <li key={f}>{flagText(f)}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
        <div className="pane doc-pane">
          {text ? (
            <HighlightedText text={text.text} start={clause?.start_char ?? null} end={clause?.end_char ?? null} />
          ) : (
            <p className="muted">Loading text...</p>
          )}
        </div>
      </div>
    </section>
  );
}
