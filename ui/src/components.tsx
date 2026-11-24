import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Clause, ContractStatus } from "./api";

/* ---------- Icons: one stroke set, 20-unit grid, drawn in the current text color ---------- */

const PATHS = {
  doc: (
    <>
      <path d="M5.5 2.5h6l3.5 3.5v10.5a1 1 0 0 1-1 1h-8.5a1 1 0 0 1-1-1v-13a1 1 0 0 1 1-1z" />
      <path d="M11.5 2.5V6H15" />
      <path d="M7.5 10h5M7.5 13h5" />
    </>
  ),
  upload: (
    <>
      <path d="M10 13V3.5" />
      <path d="M6.5 7 10 3.5 13.5 7" />
      <path d="M3.5 12.5v3A1.5 1.5 0 0 0 5 17h10a1.5 1.5 0 0 0 1.5-1.5v-3" />
    </>
  ),
  download: (
    <>
      <path d="M10 3.5V13" />
      <path d="M6.5 9.5 10 13l3.5-3.5" />
      <path d="M3.5 12.5v3A1.5 1.5 0 0 0 5 17h10a1.5 1.5 0 0 0 1.5-1.5v-3" />
    </>
  ),
  present: (
    <>
      <circle cx="10" cy="10" r="7.25" fill="currentColor" stroke="none" />
      <path className="knock" d="m6.9 10.2 2.1 2.1 4.1-4.6" />
    </>
  ),
  absent: <circle cx="10" cy="10" r="6.75" />,
  missing: <circle cx="10" cy="10" r="6.75" strokeDasharray="2.4 2.4" />,
  warning: (
    <>
      <path d="M8.7 3.3a1.5 1.5 0 0 1 2.6 0l6 10.5A1.5 1.5 0 0 1 16 16H4a1.5 1.5 0 0 1-1.3-2.2z" />
      <path d="M10 7.5V11M10 13.6v.1" />
    </>
  ),
  info: (
    <>
      <circle cx="10" cy="10" r="7.25" />
      <path d="M10 9v4.5M10 6.4v.1" />
    </>
  ),
  check: <path d="m4.5 10.5 3.5 3.5 7.5-8" />,
  cross: <path d="m6 6 8 8M14 6l-8 8" />,
  clock: (
    <>
      <circle cx="10" cy="10" r="7.25" />
      <path d="M10 6v4l2.5 1.5" />
    </>
  ),
  tray: (
    <>
      <path d="M3 11.5 5 4.5h10l2 7v4a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z" />
      <path d="M3 11.5h4l1 2h4l1-2h4" />
    </>
  ),
  back: <path d="M12 4.5 6.5 10l5.5 5.5" />,
  arrow: <path d="M4 10h11.5M11 5.5l4.5 4.5-4.5 4.5" />,
  chevron: <path d="m6 8 4 4 4-4" />,
  scope: (
    <>
      <circle cx="9" cy="9" r="5.25" />
      <path d="m13 13 3.5 3.5" />
    </>
  ),
  pencil: (
    <>
      <path d="M12.8 4.2a1.8 1.8 0 0 1 2.6 0l.4.4a1.8 1.8 0 0 1 0 2.6L7.5 15.5 4 16.5l1-3.5z" />
      <path d="m11.5 5.5 3 3" />
    </>
  ),
  user: (
    <>
      <circle cx="10" cy="7" r="3.25" />
      <path d="M3.75 16.75a6.25 6.25 0 0 1 12.5 0" />
    </>
  ),
  sparkle: (
    <>
      <path d="M8.5 3.5 9.9 7.6 14 9 9.9 10.4 8.5 14.5 7.1 10.4 3 9l4.1-1.4z" />
      <path d="M15 12.5v4M13 14.5h4" />
    </>
  ),
  coins: (
    <>
      <ellipse cx="8" cy="6" rx="4.5" ry="2" />
      <path d="M3.5 6v3.5c0 1.1 2 2 4.5 2s4.5-.9 4.5-2V6" />
      <path d="M7.5 13.4c.9 1 2.8 1.6 4.5 1.6 2.5 0 4.5-.9 4.5-2V9.5c0-.8-1-1.5-2.6-1.8" />
    </>
  ),
} satisfies Record<string, ReactNode>;

export type IconName = keyof typeof PATHS;

/** Decorative unless `label` is given (then it is announced as an image). */
export function Icon({ name, size = 16, label }: { name: IconName; size?: number; label?: string }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}

/* ---------- Status and confidence ---------- */

const STATUS: Record<ContractStatus, { label: string; tone: string; icon: IconName }> = {
  queued: { label: "Queued", tone: "", icon: "clock" },
  processing: { label: "Processing", tone: "tone-info", icon: "clock" },
  needs_review: { label: "Needs Review", tone: "tone-warn", icon: "warning" },
  done: { label: "Done", tone: "tone-ok", icon: "check" },
  failed: { label: "Failed", tone: "tone-bad", icon: "cross" },
};

export function StatusBadge({ status }: { status: ContractStatus }) {
  const s = STATUS[status] ?? { label: status, tone: "", icon: "info" as IconName };
  return (
    <span className={`badge ${s.tone}`}>
      {status === "processing" ? <span className="spinner" aria-hidden="true" /> : <Icon name={s.icon} size={12} />}
      {s.label}
    </span>
  );
}

const LEVEL: Record<Clause["confidence_level"], { label: string; bars: number }> = {
  high: { label: "High", bars: 3 },
  medium: { label: "Medium", bars: 2 },
  low: { label: "Low", bars: 1 },
};

/** Bars plus a number, so the level never depends on color. Reviewed answers say so instead. */
export function Confidence({ clause }: { clause: Clause }) {
  if (clause.status === "reviewed") {
    return (
      <span className="badge tone-info">
        <Icon name="check" size={12} />
        Reviewed
      </span>
    );
  }
  const level = LEVEL[clause.confidence_level] ?? LEVEL.low;
  const shown = clause.confidence == null ? level.label : `${Math.round(clause.confidence * 100)}%`;
  return (
    <span className={`confidence level-${clause.confidence_level}`} title={`${level.label} confidence`}>
      <span className="meter" aria-hidden="true">
        {[1, 2, 3].map((n) => (
          <i key={n} className={n <= level.bars ? "on" : ""} />
        ))}
      </span>
      <span className="visually-hidden">{level.label} confidence, </span>
      {shown}
    </span>
  );
}

export function answerText(c: Clause): string {
  if (c.status === "missing") return "Not Processed";
  if (c.present == null) return "Unknown";
  return c.present ? "Present" : "Not Present";
}

export function AnswerGlyph({ clause }: { clause: Clause }) {
  const kind = clause.status === "missing" ? "missing" : clause.present ? "present" : "absent";
  return (
    <span className={`glyph ${kind}`}>
      <Icon name={kind} size={18} />
    </span>
  );
}

/** The answer as a pill: glyph plus word. */
export function AnswerBadge({ clause }: { clause: Clause }) {
  return (
    <span className="badge answer">
      <AnswerGlyph clause={clause} />
      {answerText(clause)}
    </span>
  );
}

/* ---------- Flags: a short chip, with the full explanation on hover and for screen readers ---------- */

export const FLAG_HELP: Record<string, string> = {
  ungrounded_quote: "The quote was not found in the contract, even after a retry.",
  needed_retry: "The first answer failed the quote check.",
  low_model_confidence: "The model was not sure.",
  weak_retrieval: "The best matching passage was a weak match.",
  value_not_normalized: "The value could not be normalized.",
  missing: "Not processed (cost, time or call limit, or a model error).",
  quote_outside_excerpt: "The quote is in the contract but not where the model said.",
  relative_expiration: "The term is relative (e.g. 5 years from start), no fixed date.",
  verifier_rejected: "A second check by the large model says this passage does not meet the definition.",
  verify_skipped: "The second check did not run (limit or model error).",
};

const FLAG_SHORT: Record<string, string> = {
  ungrounded_quote: "Quote Not Found",
  needed_retry: "Retried",
  low_model_confidence: "Model Unsure",
  weak_retrieval: "Weak Match",
  value_not_normalized: "Value Unclear",
  missing: "Skipped",
  quote_outside_excerpt: "Quote Moved",
  relative_expiration: "Relative Date",
  verifier_rejected: "Verifier Disagreed",
  verify_skipped: "Not Verified",
};

const words = (s: string) => s.replace(/_/g, " ");

export function flagText(flag: string): string {
  if (flag.startsWith("conflict:")) return `Same passage as ${words(flag.slice(9))}.`;
  if (flag.startsWith("check:")) return `Check result: ${words(flag.slice(6))}.`;
  return FLAG_HELP[flag] ?? flag;
}

export function flagShort(flag: string): string {
  if (flag.startsWith("conflict:")) return `Overlaps ${words(flag.slice(9))}`;
  if (flag.startsWith("check:")) return words(flag.slice(6));
  return FLAG_SHORT[flag] ?? words(flag);
}

export function Flags({ flags }: { flags: string[] }) {
  if (flags.length === 0) return null;
  return (
    <ul className="chips" aria-label="Why it was flagged">
      {flags.map((f) => (
        <li key={f} className="chip tone-warn" title={flagText(f)}>
          <Icon name="warning" size={12} />
          {flagShort(f)}
          <span className="visually-hidden">: {flagText(f)}</span>
        </li>
      ))}
    </ul>
  );
}

/* ---------- Formatting ---------- */

/** Long file names keep their start and their end (the part people tell apart). */
export function middleTruncate(name: string, max = 64): string {
  if (name.length <= max) return name;
  const head = Math.ceil((max - 1) * 0.6);
  const tail = max - 1 - head;
  return `${name.slice(0, head)}…${name.slice(name.length - tail)}`;
}

const DATE = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const DAY = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const INT = new Intl.NumberFormat();

export const fmt = {
  date: (iso: string) => DATE.format(new Date(iso)),
  int: (n: number) => INT.format(n),
  /** Full precision, for tooltips and the CSV-minded. */
  usd: (n: number) => `$${n.toFixed(4)}`,
  /** Short form for tiles and tables. */
  usdShort: (n: number) => (n === 0 ? "$0" : n < 1 ? `$${n.toFixed(3)}` : `$${n.toFixed(2)}`),
  seconds: (ms: number) => `${(ms / 1000).toFixed(1)} s`,
};

const UNIT: Record<string, [string, string]> = { Y: ["year", "years"], M: ["month", "months"], D: ["day", "days"] };

/** "P1Y" -> "1 year", "P2Y after start" -> "2 years after start", "2025-12-31" -> "Dec 31, 2025". */
export function humanValue(v: string): string {
  const d = /^P(\d+)([YMD])(.*)$/.exec(v);
  if (d) {
    const n = Number(d[1]);
    const [one, many] = UNIT[d[2]];
    return `${n} ${n === 1 ? one : many}${d[3]}`;
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(v)) {
    const t = Date.parse(`${v}T00:00:00Z`);
    if (!Number.isNaN(t)) return DAY.format(t);
  }
  return v;
}

/** The normalized value as a chip; the raw value is in the tooltip when it was reworded. */
export function ValueChip({ value }: { value: string | null }) {
  if (!value) return null;
  const shown = humanValue(value);
  return (
    <span className="chip strong" title={shown === value ? undefined : value}>
      {shown}
    </span>
  );
}

/** File type tile ("PDF", "TXT"). Decorative: the name already says it. */
export function FileTile({ name }: { name: string }) {
  const ext = name.includes(".") ? name.split(".").pop()!.slice(0, 4).toUpperCase() : "DOC";
  return (
    <span className="file-tile" aria-hidden="true">
      {ext}
    </span>
  );
}

/* ---------- Toasts ---------- */

export interface ToastItem {
  key: number;
  tone: "ok" | "bad" | "info";
  title: string;
  detail?: string;
  to?: string;
}

/** Short-lived notices. Successes leave by themselves; errors stay until dismissed. */
export function useToasts() {
  const [items, setItems] = useState<ToastItem[]>([]);
  const next = useRef(0);
  const timers = useRef(new Map<number, ReturnType<typeof setTimeout>>());

  const dismiss = useCallback((key: number) => {
    setItems((all) => all.filter((t) => t.key !== key));
    clearTimeout(timers.current.get(key));
    timers.current.delete(key);
  }, []);

  const schedule = useCallback(
    (key: number, tone: ToastItem["tone"]) => {
      clearTimeout(timers.current.get(key));
      if (tone === "ok") timers.current.set(key, setTimeout(() => dismiss(key), 6000));
    },
    [dismiss],
  );

  const push = useCallback(
    (t: Omit<ToastItem, "key">) => {
      const key = ++next.current;
      setItems((all) => [{ ...t, key }, ...all].slice(0, 5));
      schedule(key, t.tone);
      return key;
    },
    [schedule],
  );

  const update = useCallback(
    (key: number, t: Omit<ToastItem, "key">) => {
      setItems((all) => all.map((x) => (x.key === key ? { ...t, key } : x)));
      schedule(key, t.tone);
    },
    [schedule],
  );

  useEffect(() => {
    const all = timers.current;
    return () => all.forEach(clearTimeout);
  }, []);

  return { items, push, update, dismiss };
}

export function Toasts({ items, onDismiss }: { items: ToastItem[]; onDismiss: (key: number) => void }) {
  return (
    <ol className="toasts" aria-live="polite" aria-label="Notifications">
      {items.map((t) => (
        <li key={t.key} className="toast" data-tone={t.tone}>
          <span className="toast-icon">
            {t.tone === "info" ? (
              <span className="spinner" aria-hidden="true" />
            ) : (
              <Icon name={t.tone === "ok" ? "check" : "warning"} size={16} />
            )}
          </span>
          <div className="toast-body">
            <strong title={t.title}>{middleTruncate(t.title, 40)}</strong>
            {t.detail && <span>{t.detail}</span>}
          </div>
          {t.to && (
            <Link className="toast-link" to={t.to}>
              Open
            </Link>
          )}
          <button type="button" className="icon-btn small" aria-label="Dismiss" onClick={() => onDismiss(t.key)}>
            <Icon name="cross" size={14} />
          </button>
        </li>
      ))}
    </ol>
  );
}

/* ---------- Document text with highlighted spans ---------- */

export function reducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** Scroll `el` into the upper third of its own scroll box only (never the whole page). */
export function scrollIntoBox(el: HTMLElement) {
  const box = el.closest<HTMLElement>("[data-scroll]");
  if (!box) return;
  const b = box.getBoundingClientRect();
  const r = el.getBoundingClientRect();
  const top = box.scrollTop + (r.top - b.top) - b.height / 3;
  box.scrollTo({ top: Math.max(0, top), behavior: reducedMotion() ? "auto" : "smooth" });
}

export interface Span {
  key: string;
  start: number;
  end: number;
  label?: string;
}

/**
 * Contract text (or an excerpt of it starting at `offset`) with the selected span marked and
 * the other spans shown as faint citations. Clicking a citation picks it.
 */
export function DocumentText({
  text,
  spans,
  selected,
  candidate = false,
  offset = 0,
  scrollKey = 0,
  onPick,
}: {
  text: string;
  spans: Span[];
  selected: string | null;
  candidate?: boolean;
  offset?: number;
  scrollKey?: number;
  onPick?: (key: string) => void;
}) {
  const preRef = useRef<HTMLPreElement>(null);

  const parts = useMemo(() => {
    const local = spans
      .map((s) => ({ ...s, start: Math.max(0, s.start - offset), end: Math.min(text.length, s.end - offset) }))
      .filter((s) => s.end > s.start);
    const cuts = new Set<number>([0, text.length]);
    for (const s of local) {
      cuts.add(s.start);
      cuts.add(s.end);
    }
    const points = [...cuts].sort((a, b) => a - b);
    const out: { from: number; to: number; keys: Span[] }[] = [];
    for (let i = 0; i < points.length - 1; i++) {
      const from = points[i];
      const to = points[i + 1];
      out.push({ from, to, keys: local.filter((s) => s.start <= from && s.end >= to) });
    }
    return out;
  }, [text, spans, offset]);

  useEffect(() => {
    const mark = preRef.current?.querySelector<HTMLElement>("mark");
    if (mark) scrollIntoBox(mark);
  }, [selected, scrollKey, text]);

  return (
    <pre className="doc" ref={preRef}>
      {parts.map(({ from, to, keys }) => {
        const chunk = text.slice(from, to);
        if (keys.length === 0) return chunk;
        if (selected != null && keys.some((k) => k.key === selected)) {
          // The key changes with the selection, so the mark remounts and its pulse replays.
          return (
            <mark key={`m${from}-${selected}-${scrollKey}`} className={candidate ? "candidate" : "sel"}>
              {chunk}
            </mark>
          );
        }
        const first = keys[0];
        return (
          <span
            key={`c${from}`}
            className="cite"
            title={keys.map((k) => k.label ?? k.key).join(", ")}
            onClick={onPick ? () => onPick(first.key) : undefined}
          >
            {chunk}
          </span>
        );
      })}
    </pre>
  );
}

/** Where each found clause sits in the document. Pointer shortcut; the clause list is the keyboard path. */
export function ClauseMap({
  clauses,
  length,
  selected,
  onPick,
}: {
  clauses: Clause[];
  length: number;
  selected: string | null;
  onPick: (clause: string) => void;
}) {
  if (length <= 0) return <div className="rail" aria-hidden="true" />;
  return (
    <div className="rail" aria-hidden="true">
      {clauses
        .filter((c) => c.start_char != null && (c.present || c.clause === selected))
        .map((c) => {
          const top = Math.min(98.5, Math.max(1.5, ((c.start_char ?? 0) / length) * 100));
          const flagged = c.status === "needs_review" || c.status === "missing";
          return (
            <button
              key={c.clause}
              type="button"
              tabIndex={-1}
              className={`tick${c.clause === selected ? " current" : ""}${flagged ? " flagged" : ""}`}
              style={{ top: `${top}%` }}
              title={`${c.label}${c.page ? ` · page ${c.page}` : ""}`}
              onClick={() => onPick(c.clause)}
            />
          );
        })}
    </div>
  );
}

/** Tells the toolbar badge that the review queue may have changed. */
export function queueChanged() {
  window.dispatchEvent(new Event("cra:queue"));
}
