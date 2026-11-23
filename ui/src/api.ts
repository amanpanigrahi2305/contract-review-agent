// Typed client for the FastAPI backend (same origin; Vite proxies in dev).

export type ContractStatus = "queued" | "processing" | "needs_review" | "done" | "failed";

export interface ContractSummary {
  id: string;
  filename: string;
  source_type: string;
  status: ContractStatus;
  n_pages: number;
  created_at: string;
  pending_reviews: number;
  cost_usd: number;
  latency_ms: number | null;
  stop_reason: string | null;
  error: string | null;
}

export interface UploadResult extends ContractSummary {
  duplicate: boolean;
}

export interface Clause {
  clause: string;
  label: string;
  present: boolean | null;
  quote: string | null;
  start_char: number | null;
  end_char: number | null;
  page: number | null;
  normalized_value: string | null;
  confidence: number | null;
  confidence_level: "high" | "medium" | "low";
  reason: string | null;
  status: "auto_accepted" | "needs_review" | "reviewed" | "missing";
  flags: string[];
  attempts: number;
  grounded: boolean | null;
  review_item_id: number | null;
}

export interface ContractDetail extends ContractSummary {
  job_status: string | null;
  model_calls: number;
  clauses: Clause[];
}

export interface ContractText {
  id: string;
  text: string;
  page_map: [number, number, number][];
}

export interface ReviewItem {
  id: number;
  contract_id: string;
  filename: string;
  clause: string;
  label: string;
  reasons: string[];
  created_at: string;
  answer: Clause;
  context: string | null;
  context_start: number | null;
}

export interface Decision {
  action: "accept" | "edit" | "reject";
  reviewer: string;
  present?: boolean | null;
  quote?: string | null;
  normalized_value?: string | null;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message);
  }
  return (await res.json()) as T;
}

export const api = {
  listContracts: () => call<ContractSummary[]>("/contracts"),
  getContract: (id: string) => call<ContractDetail>(`/contracts/${encodeURIComponent(id)}`),
  getText: (id: string) => call<ContractText>(`/contracts/${encodeURIComponent(id)}/text`),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<UploadResult>("/contracts", { method: "POST", body: form });
  },
  reviewQueue: () => call<ReviewItem[]>("/review"),
  decide: (itemId: number, d: Decision) =>
    call<Clause>(`/review/${itemId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(d),
    }),
  exportUrl: (contractId?: string) =>
    contractId ? `/export.csv?contract_id=${encodeURIComponent(contractId)}` : "/export.csv",
};
