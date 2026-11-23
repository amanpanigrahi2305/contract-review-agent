import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Decision, type ReviewItem } from "../api";
import { ConfidenceBadge, flagText, HighlightedText, PresentCell } from "../components";

const REVIEWER_KEY = "cra.reviewer";

function ReviewCard({ item, reviewer, onDone }: { item: ReviewItem; reviewer: string; onDone: () => void }) {
  const a = item.answer;
  const [editing, setEditing] = useState(false);
  const [present, setPresent] = useState<boolean>(a.present ?? true);
  const [quote, setQuote] = useState(a.quote ?? "");
  const [value, setValue] = useState(a.normalized_value ?? "");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function send(d: Omit<Decision, "reviewer">) {
    if (!reviewer.trim()) {
      setError("Enter your name first (it is saved with the decision).");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.decide(item.id, { ...d, reviewer: reviewer.trim() });
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card review">
      <div className="title-row">
        <h3>{item.label}</h3>
        <ConfidenceBadge clause={a} />
        <Link className="small" to={`/contracts/${item.contract_id}`}>
          {item.filename}
        </Link>
      </div>
      <ul className="flags">
        {item.reasons.map((r) => (
          <li key={r}>{flagText(r)}</li>
        ))}
      </ul>
      <p>
        Model answer: <PresentCell clause={a} />
        {a.normalized_value && (
          <>
            {" · "}value <strong>{a.normalized_value}</strong>
          </>
        )}
      </p>
      {a.reason && <p className="muted small">{a.reason}</p>}
      {item.context != null ? (
        <div className="context">
          <HighlightedText text={item.context} start={a.start_char} end={a.end_char} offset={item.context_start ?? 0} />
        </div>
      ) : (
        a.quote && <blockquote>{a.quote}</blockquote>
      )}

      {editing ? (
        <div className="edit">
          <label className="row">
            <input type="checkbox" checked={present} onChange={(e) => setPresent(e.target.checked)} /> Clause is present
          </label>
          {present && (
            <>
              <label>
                Quote (copy it from the contract; it must match the text)
                <textarea rows={4} value={quote} onChange={(e) => setQuote(e.target.value)} />
              </label>
              <label>
                Normalized value
                <input value={value} onChange={(e) => setValue(e.target.value)} placeholder="e.g. Delaware, 2025-12-31, P1Y" />
              </label>
            </>
          )}
          <div className="actions">
            <button
              disabled={busy}
              onClick={() =>
                send({
                  action: "edit",
                  present,
                  quote: present && quote !== a.quote ? quote : null,
                  normalized_value: present ? value || null : null,
                })
              }
            >
              Save correction
            </button>
            <button className="secondary" onClick={() => setEditing(false)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="actions">
          <button disabled={busy || a.status === "missing"} onClick={() => send({ action: "accept" })}>
            Accept
          </button>
          <button className="secondary" disabled={busy} onClick={() => setEditing(true)}>
            Edit
          </button>
          <button className="danger" disabled={busy} onClick={() => send({ action: "reject" })}>
            Reject
          </button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

export default function ReviewPage() {
  const [items, setItems] = useState<ReviewItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? "");

  const refresh = useCallback(async () => {
    try {
      setItems(await api.reviewQueue());
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return (
    <section>
      <h1>Review queue</h1>
      <p className="muted">
        Low-confidence answers wait here. Accept, edit or reject each one; your name and the time are saved with the
        decision, and the contract finishes when its last item is decided.
      </p>
      <label className="row reviewer">
        Reviewer
        <input
          value={reviewer}
          onChange={(e) => {
            setReviewer(e.target.value);
            localStorage.setItem(REVIEWER_KEY, e.target.value);
          }}
          placeholder="Your name"
        />
      </label>
      {error && <p className="error">{error}</p>}
      {items == null ? (
        <p className="muted">Loading...</p>
      ) : items.length === 0 ? (
        <p className="muted">Nothing to review.</p>
      ) : (
        items.map((it) => <ReviewCard key={it.id} item={it} reviewer={reviewer} onDone={refresh} />)
      )}
    </section>
  );
}
