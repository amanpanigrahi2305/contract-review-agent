import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Decision, type ReviewItem } from "../api";
import {
  AnswerBadge,
  Confidence,
  DocumentText,
  FileTile,
  Flags,
  Icon,
  middleTruncate,
  queueChanged,
  Toasts,
  useToasts,
  ValueChip,
} from "../components";

const REVIEWER_KEY = "cra.reviewer";
const DONE: Record<Decision["action"], string> = { accept: "Accepted", edit: "Corrected", reject: "Rejected" };

function ReviewCard({
  item,
  reviewer,
  needName,
  onDone,
}: {
  item: ReviewItem;
  reviewer: string;
  needName: () => void;
  onDone: (action: Decision["action"]) => void;
}) {
  const a = item.answer;
  const missing = a.status === "missing";
  const located = a.start_char != null && a.end_char != null;
  const [editing, setEditing] = useState(false);
  const [present, setPresent] = useState<boolean>(a.present ?? true);
  const [quote, setQuote] = useState(a.quote ?? "");
  const [value, setValue] = useState(a.normalized_value ?? "");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function send(d: Omit<Decision, "reviewer">) {
    if (!reviewer.trim()) {
      needName();
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.decide(item.id, { ...d, reviewer: reviewer.trim() });
      onDone(d.action);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }

  const titleId = `item-${item.id}`;
  return (
    <article className="panel review-card" aria-labelledby={titleId}>
      <div className="review-head">
        <h3 id={titleId}>{item.label}</h3>
        <AnswerBadge clause={a} />
        <ValueChip value={a.normalized_value} />
        <span className="spacer" />
        <Confidence clause={a} />
      </div>

      <Flags flags={item.reasons} />

      {item.context != null ? (
        <div className="context" data-scroll tabIndex={0} role="region" aria-label={`Passage for ${item.label}`}>
          <DocumentText
            text={item.context}
            offset={item.context_start ?? 0}
            spans={located ? [{ key: "quote", start: a.start_char!, end: a.end_char! }] : []}
            selected="quote"
            candidate={a.present === false}
          />
        </div>
      ) : (
        a.quote && <blockquote className={`quote${located ? "" : " bad"}`}>{a.quote}</blockquote>
      )}

      {editing ? (
        <form
          className="edit"
          onSubmit={(e) => {
            e.preventDefault();
            void send({
              action: "edit",
              present,
              quote: present && quote !== a.quote ? quote : null,
              normalized_value: present ? value || null : null,
            });
          }}
        >
          <fieldset className="field">
            <legend className="visually-hidden">Answer</legend>
            <div className="segmented">
              <label>
                <input type="radio" name={`present-${item.id}`} checked={present} onChange={() => setPresent(true)} />
                Present
              </label>
              <label>
                <input
                  type="radio"
                  name={`present-${item.id}`}
                  checked={!present}
                  onChange={() => setPresent(false)}
                />
                Not Present
              </label>
            </div>
          </fieldset>
          {present && (
            <div className="edit-grid">
              <label className="field">
                <span>Quote</span>
                <textarea
                  rows={3}
                  value={quote}
                  onChange={(e) => setQuote(e.target.value)}
                  title="Checked against the contract text."
                />
                <span className="hint">Must match the contract word for word.</span>
              </label>
              <label className="field">
                <span>Value</span>
                <input value={value} onChange={(e) => setValue(e.target.value)} placeholder="Delaware · 2025-12-31 · P1Y" />
              </label>
            </div>
          )}
          <div className="actions">
            <button type="submit" className="btn primary" disabled={busy}>
              <Icon name="check" size={14} />
              Save
            </button>
            <button type="button" className="btn" disabled={busy} onClick={() => setEditing(false)}>
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <div className="review-foot">
          <div className="actions">
            <button
              type="button"
              className="btn primary"
              disabled={busy || missing}
              title={missing ? "Not processed, so there is nothing to accept. Edit or reject it." : undefined}
              onClick={() => void send({ action: "accept" })}
            >
              <Icon name="check" size={14} />
              Accept
            </button>
            <button type="button" className="btn" disabled={busy} onClick={() => setEditing(true)}>
              <Icon name="pencil" size={14} />
              Edit…
            </button>
            <button
              type="button"
              className="btn"
              disabled={busy}
              title="Mark the clause as not present"
              onClick={() => void send({ action: "reject" })}
            >
              <Icon name="cross" size={14} />
              Reject
            </button>
          </div>
          {a.reason && (
            <details className="why">
              <summary>
                Model’s Reason
                <Icon name="chevron" size={14} />
              </summary>
              <p>{a.reason}</p>
            </details>
          )}
        </div>
      )}
      {error && (
        <p className="error-text callout" role="alert">
          {error}
        </p>
      )}
    </article>
  );
}

export default function ReviewPage() {
  const [items, setItems] = useState<ReviewItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? "");
  const [nameMissing, setNameMissing] = useState(false);
  const nameInput = useRef<HTMLInputElement>(null);
  const toasts = useToasts();

  useEffect(() => {
    document.title = "Review – Contract Review";
  }, []);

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

  const groups = useMemo(() => {
    const byContract = new Map<string, { id: string; filename: string; items: ReviewItem[] }>();
    for (const it of items ?? []) {
      const g = byContract.get(it.contract_id) ?? { id: it.contract_id, filename: it.filename, items: [] };
      g.items.push(it);
      byContract.set(it.contract_id, g);
    }
    return [...byContract.values()];
  }, [items]);

  const showNameError = nameMissing && !reviewer.trim();

  return (
    <section className="review-page" aria-labelledby="page-title">
      <div className="page-head">
        <div className="title-line">
          <h1 id="page-title">Review</h1>
          {items != null && items.length > 0 && (
            <span className="count large tnum" aria-label={`${items.length} open`}>
              {items.length}
            </span>
          )}
        </div>
        <div className="reviewer">
          <label className={`name-field${showNameError ? " invalid" : ""}`}>
            <Icon name="user" size={14} />
            <span className="visually-hidden">Reviewer name</span>
            <input
              id="reviewer"
              ref={nameInput}
              value={reviewer}
              autoComplete="name"
              placeholder="Your name"
              title="Saved with every decision"
              aria-invalid={showNameError || undefined}
              aria-describedby={showNameError ? "reviewer-error" : undefined}
              onChange={(e) => {
                setReviewer(e.target.value);
                localStorage.setItem(REVIEWER_KEY, e.target.value);
              }}
            />
          </label>
          {showNameError && (
            <span id="reviewer-error" className="error-text callout">
              Enter your name first.
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="banner tone-bad" role="alert">
          <Icon name="warning" />
          <div className="banner-body">Couldn’t load the review queue ({error}).</div>
        </div>
      )}

      {items == null ? (
        !error && <p className="secondary">Loading…</p>
      ) : items.length === 0 ? (
        <div className="panel empty">
          <span className="empty-icon tone-ok">
            <Icon name="check" size={24} />
          </span>
          <strong>All caught up</strong>
          <span>
            Nothing to review. <Link to="/">Upload contracts</Link>
          </span>
        </div>
      ) : (
        groups.map((g) => (
          <section className="group" key={g.id} aria-labelledby={`group-${g.id}`}>
            <div className="group-head">
              <FileTile name={g.filename} />
              <h2 id={`group-${g.id}`} title={g.filename}>
                {middleTruncate(g.filename, 72)}
              </h2>
              <span className="badge tnum">{g.items.length}</span>
              <span className="spacer" />
              <Link className="btn plain" to={`/contracts/${g.id}`}>
                Open Contract
                <Icon name="arrow" size={14} />
              </Link>
            </div>
            {g.items.map((it) => (
              <ReviewCard
                key={it.id}
                item={it}
                reviewer={reviewer}
                needName={() => {
                  setNameMissing(true);
                  nameInput.current?.focus();
                }}
                onDone={(action) => {
                  toasts.push({ tone: "ok", title: `${DONE[action]} ${it.label}`, detail: it.filename });
                  void refresh();
                  queueChanged();
                }}
              />
            ))}
          </section>
        ))
      )}

      <Toasts items={toasts.items} onDismiss={toasts.dismiss} />
    </section>
  );
}
