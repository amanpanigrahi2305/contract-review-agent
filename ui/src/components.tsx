import { useEffect, useRef } from "react";
import type { Clause, ContractStatus } from "./api";

const STATUS_LABEL: Record<ContractStatus, string> = {
  queued: "Queued",
  processing: "Processing",
  needs_review: "Needs review",
  done: "Done",
  failed: "Failed",
};

export function StatusBadge({ status }: { status: ContractStatus }) {
  return <span className={`badge status-${status}`}>{STATUS_LABEL[status] ?? status}</span>;
}

export function ConfidenceBadge({ clause }: { clause: Clause }) {
  const pct = clause.confidence == null ? "" : ` ${Math.round(clause.confidence * 100)}%`;
  return <span className={`badge conf-${clause.confidence_level}`}>{clause.confidence_level + pct}</span>;
}

export function PresentCell({ clause }: { clause: Clause }) {
  if (clause.status === "missing") return <span className="muted">not processed</span>;
  if (clause.present == null) return <span className="muted">?</span>;
  return clause.present ? <strong>Present</strong> : <span className="muted">Not present</span>;
}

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

export function flagText(flag: string): string {
  if (flag.startsWith("conflict:")) return `Same passage as ${flag.slice(9).replace(/_/g, " ")}.`;
  if (flag.startsWith("check:")) return `Check result: ${flag.slice(6).replace(/_/g, " ")}.`;
  return FLAG_HELP[flag] ?? flag;
}

/** Contract text with one highlighted span, scrolled into view. */
export function HighlightedText({
  text,
  start,
  end,
  offset = 0,
}: {
  text: string;
  start: number | null;
  end: number | null;
  offset?: number;
}) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [start, end, text]);
  if (start == null || end == null) return <pre className="doc">{text}</pre>;
  const s = Math.max(0, start - offset);
  const e = Math.min(text.length, end - offset);
  return (
    <pre className="doc">
      {text.slice(0, s)}
      <mark ref={ref}>{text.slice(s, e)}</mark>
      {text.slice(e)}
    </pre>
  );
}
