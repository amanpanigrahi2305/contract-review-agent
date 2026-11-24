import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ApiError, api, type Clause, type ContractDetail, type ContractText } from "../api";
import {
  AnswerBadge,
  AnswerGlyph,
  ClauseMap,
  Confidence,
  DocumentText,
  FileTile,
  Flags,
  fmt,
  humanValue,
  Icon,
  type Span,
  StatusBadge,
  ValueChip,
} from "../components";

const CLAUSE_TYPES = 10;

/** Open on the first answer that needs a person, else the first clause that was found. */
function firstToShow(clauses: Clause[]): string | null {
  const pick =
    clauses.find((c) => c.status === "needs_review" || c.status === "missing") ??
    clauses.find((c) => c.present && c.start_char != null) ??
    clauses[0];
  return pick?.clause ?? null;
}

/** One short line under each clause name. */
function rowDetail(c: Clause): string {
  if (c.status === "missing") return "Not processed";
  if (!c.present) return "Not found";
  const parts = [c.normalized_value ? humanValue(c.normalized_value) : null, c.page ? `p. ${c.page}` : null];
  return parts.filter(Boolean).join(" · ") || "Found";
}

function Evidence({ clause, onShow }: { clause: Clause | undefined; onShow: () => void }) {
  if (!clause) {
    return (
      <div className="panel evidence">
        <p className="secondary">Pick a clause.</p>
      </div>
    );
  }
  const located = clause.start_char != null && clause.end_char != null;
  const ungrounded = clause.quote != null && !located;
  const candidate = clause.quote != null && located && clause.present === false;
  return (
    <section className="panel evidence" aria-labelledby="evidence-title">
      <div className="evidence-head">
        <h2 id="evidence-title">{clause.label}</h2>
        <AnswerBadge clause={clause} />
        <span className="spacer" />
        <Confidence clause={clause} />
      </div>

      <div className="chips">
        <ValueChip value={clause.normalized_value} />
        {located && (
          <span
            className="chip"
            title={`Characters ${fmt.int(clause.start_char!)}–${fmt.int(clause.end_char!)}`}
          >
            Page {clause.page ?? "?"}
          </span>
        )}
        {clause.status === "auto_accepted" && (
          <span className="chip" title="Confident and the quote matched the file, so no review was needed.">
            <Icon name="check" size={12} />
            Auto-Accepted
          </span>
        )}
        {clause.status === "needs_review" && (
          <span className="chip tone-warn">
            <Icon name="clock" size={12} />
            Waiting for Review
          </span>
        )}
      </div>

      {ungrounded && (
        <>
          <div className="banner compact tone-bad" role="note">
            <Icon name="warning" size={14} />
            <div className="banner-body">Quote not found in the contract.</div>
          </div>
          <blockquote className="quote bad">{clause.quote}</blockquote>
        </>
      )}
      {candidate && (
        <div className="banner compact tone-warn" role="note">
          <Icon name="warning" size={14} />
          <div className="banner-body">Candidate passage, not accepted. Outlined in the text.</div>
        </div>
      )}

      <Flags flags={clause.flags} />

      <div className="evidence-foot">
        {clause.reason && (
          <details className="why">
            <summary>
              Model’s Reason
              <Icon name="chevron" size={14} />
            </summary>
            <p>{clause.reason}</p>
          </details>
        )}
        <span className="spacer" />
        {clause.status === "needs_review" && (
          <Link className="btn" to="/review">
            Review
            <Icon name="arrow" size={14} />
          </Link>
        )}
        {located && (
          <button type="button" className="btn" onClick={onShow}>
            <Icon name="scope" size={14} />
            Show in Text
          </button>
        )}
      </div>
    </section>
  );
}

export default function ContractPage() {
  const { id = "" } = useParams();
  const [detail, setDetail] = useState<ContractDetail | null>(null);
  const [text, setText] = useState<ContractText | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [scrollKey, setScrollKey] = useState(0);
  const [error, setError] = useState<{ status: number; message: string } | null>(null);
  const rows = useRef<(HTMLButtonElement | null)[]>([]);

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setDetail(null);
    setText(null);
    setSelected(null);
    async function load() {
      try {
        const d = await api.getContract(id);
        if (stop) return;
        setDetail(d);
        setError(null);
        if (d.status === "queued" || d.status === "processing") timer = setTimeout(load, 1500);
      } catch (e) {
        if (!stop) setError({ status: e instanceof ApiError ? e.status : 0, message: (e as Error).message });
      }
    }
    void load();
    api.getText(id).then(
      (t) => !stop && setText(t),
      () => undefined, // the detail request reports the error
    );
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
    };
  }, [id]);

  useEffect(() => {
    document.title = `${detail?.filename ?? "Contract"} – Contract Review`;
  }, [detail?.filename]);

  useEffect(() => {
    if (detail && selected == null) setSelected(firstToShow(detail.clauses));
  }, [detail, selected]);

  const clauses = useMemo(() => detail?.clauses ?? [], [detail]);
  const clause = clauses.find((c) => c.clause === selected);
  const spans = useMemo<Span[]>(
    () =>
      clauses
        .filter((c) => c.start_char != null && c.end_char != null && (c.present || c.clause === selected))
        .map((c) => ({ key: c.clause, start: c.start_char!, end: c.end_char!, label: c.label })),
    [clauses, selected],
  );

  if (error) {
    return (
      <div className="panel empty">
        <Icon name="doc" size={28} />
        <strong>{error.status === 404 ? "Contract not found" : "Couldn’t load this contract"}</strong>
        <span>
          {error.status === 404 ? "" : `${error.message}. `}
          <Link to="/">Back to Contracts</Link>
        </span>
      </div>
    );
  }
  if (!detail) return <p className="secondary">Loading…</p>;

  const busy = detail.status === "queued" || detail.status === "processing";
  const found = clauses.filter((c) => c.present).length;

  function pick(key: string) {
    setSelected(key);
    setScrollKey((k) => k + 1);
  }

  function onListKey(e: KeyboardEvent<HTMLUListElement>) {
    const i = clauses.findIndex((c) => c.clause === selected);
    const last = clauses.length - 1;
    const next =
      e.key === "ArrowDown"
        ? Math.min(last, i + 1)
        : e.key === "ArrowUp"
          ? Math.max(0, i - 1)
          : e.key === "Home"
            ? 0
            : e.key === "End"
              ? last
              : null;
    if (next == null || next < 0) return;
    e.preventDefault();
    pick(clauses[next].clause);
    rows.current[next]?.focus();
  }

  return (
    <section aria-labelledby="page-title">
      <div className="contract-head">
        <Link to="/" className="icon-btn" aria-label="Back to Contracts" title="Back to Contracts">
          <Icon name="back" size={16} />
        </Link>
        <FileTile name={detail.filename} />
        <div className="head-text">
          <div className="title-line">
            <h1 id="page-title" title={detail.filename}>
              {detail.filename}
            </h1>
            <StatusBadge status={detail.status} />
          </div>
          <div className="meta tnum">
            <span>
              {detail.n_pages} {detail.n_pages === 1 ? "page" : "pages"}
            </span>
            <span>{fmt.int(detail.model_calls)} model calls</span>
            <span title={fmt.usd(detail.cost_usd)}>{fmt.usdShort(detail.cost_usd)}</span>
            {detail.latency_ms != null && <span>{fmt.seconds(detail.latency_ms)}</span>}
          </div>
        </div>
        <a className="btn" href={api.exportUrl(detail.id)} download title="Download this contract’s results as CSV">
          <Icon name="download" size={14} />
          Export CSV
        </a>
      </div>

      {busy && (
        <div className="banner tone-info" role="status">
          <span className="spinner" aria-hidden="true" />
          <div className="banner-body">
            Analyzing {CLAUSE_TYPES} clauses…
            <div className="progress" aria-hidden="true" />
          </div>
        </div>
      )}
      {detail.status === "failed" && (
        <div className="banner tone-bad" role="alert">
          <Icon name="warning" />
          <div className="banner-body">Processing failed{detail.error ? `: ${detail.error}` : "."}</div>
        </div>
      )}
      {detail.stop_reason && (
        <div className="banner tone-warn" role="note">
          <Icon name="warning" />
          <div className="banner-body">
            Partial result ({detail.stop_reason.replace(/_/g, " ")}). Skipped clauses are in{" "}
            <Link to="/review">Review</Link>.
          </div>
        </div>
      )}

      <div className="workspace">
        <nav className="panel clause-panel" aria-label="Clauses">
          <div className="clause-list-title">
            <span>Clauses</span>
            {clauses.length > 0 && (
              <span className="secondary tnum">
                {found}/{clauses.length} found
              </span>
            )}
          </div>
          {clauses.length === 0 ? (
            <div className="doc-loading" style={{ padding: "0.5rem 0.75rem" }}>
              {Array.from({ length: CLAUSE_TYPES }, (_, i) => (
                <span key={i} className="skeleton" style={{ width: `${55 + ((i * 17) % 35)}%` }} />
              ))}
            </div>
          ) : (
            <ul className="clause-list" onKeyDown={onListKey}>
              {clauses.map((c, i) => {
                const flagged = c.status === "needs_review" || c.status === "missing";
                return (
                  <li key={c.clause}>
                    <button
                      type="button"
                      ref={(el) => {
                        rows.current[i] = el;
                      }}
                      className={`clause-row${c.present ? "" : " dim"}`}
                      aria-current={c.clause === selected ? "true" : undefined}
                      onClick={() => pick(c.clause)}
                    >
                      <AnswerGlyph clause={c} />
                      <span className="name">{c.label}</span>
                      <span className="detail">{rowDetail(c)}</span>
                      <span className="end">
                        {flagged ? (
                          <span className="badge tone-warn">
                            <Icon name="warning" size={12} />
                            Review
                          </span>
                        ) : (
                          <Confidence clause={c} />
                        )}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </nav>

        <div className="doc-column">
          <Evidence clause={clause} onShow={() => setScrollKey((k) => k + 1)} />
          <div className="doc-frame">
            <div className="doc-scroll" data-scroll tabIndex={0} role="region" aria-label="Contract text">
              <div className="paper">
                {text ? (
                  <DocumentText
                    text={text.text}
                    spans={spans}
                    selected={clause?.start_char != null ? selected : null}
                    candidate={clause?.present === false}
                    scrollKey={scrollKey}
                    onPick={pick}
                  />
                ) : (
                  <div className="doc-loading" aria-label="Loading contract text">
                    {Array.from({ length: 12 }, (_, i) => (
                      <span key={i} className="skeleton" style={{ width: `${70 + ((i * 13) % 30)}%` }} />
                    ))}
                  </div>
                )}
              </div>
            </div>
            <ClauseMap clauses={clauses} length={text?.text.length ?? 0} selected={selected} onPick={pick} />
          </div>
        </div>
      </div>
    </section>
  );
}
