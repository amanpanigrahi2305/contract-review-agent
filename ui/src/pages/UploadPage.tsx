import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, type ContractSummary } from "../api";
import {
  FileTile,
  fmt,
  Icon,
  type IconName,
  middleTruncate,
  queueChanged,
  StatusBadge,
  Toasts,
  useToasts,
} from "../components";

const ACCEPT = ".pdf,.txt";

type Filter = "all" | "needs_review" | "done";

function Stat({
  icon,
  tone,
  label,
  value,
  title,
  to,
}: {
  icon: IconName;
  tone: string;
  label: string;
  value: ReactNode;
  title?: string;
  to?: string;
}) {
  const body = (
    <>
      <span className={`stat-icon ${tone}`}>
        <Icon name={icon} size={18} />
      </span>
      <span className="stat-label">{label}</span>
      <span className="stat-value tnum">{value}</span>
    </>
  );
  return to ? (
    <Link className="panel stat link" to={to} title={title}>
      {body}
    </Link>
  ) : (
    <div className="panel stat" title={title}>
      {body}
    </div>
  );
}

export default function UploadPage() {
  const [contracts, setContracts] = useState<ContractSummary[] | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const toasts = useToasts();
  const navigate = useNavigate();

  useEffect(() => {
    document.title = "Contracts – Contract Review";
  }, []);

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
      const key = toasts.push({ title: file.name, detail: "Uploading…", tone: "info" });
      try {
        const r = await api.upload(file);
        toasts.update(key, {
          title: file.name,
          detail: r.duplicate ? "Already uploaded" : "Uploaded · analyzing",
          tone: "ok",
          to: `/contracts/${r.id}`,
        });
      } catch (e) {
        toasts.update(key, { title: file.name, detail: (e as Error).message, tone: "bad" });
      }
    }
    void refresh();
    queueChanged();
  }

  const all = useMemo(() => contracts ?? [], [contracts]);
  const stats = useMemo(
    () => ({
      total: all.length,
      toReview: all.reduce((n, c) => n + c.pending_reviews, 0),
      done: all.filter((c) => c.status === "done").length,
      spend: all.reduce((n, c) => n + c.cost_usd, 0),
    }),
    [all],
  );
  const counts: Record<Filter, number> = {
    all: all.length,
    needs_review: all.filter((c) => c.status === "needs_review").length,
    done: stats.done,
  };
  const q = query.trim().toLowerCase();
  const shown = all.filter((c) => (filter === "all" || c.status === filter) && c.filename.toLowerCase().includes(q));

  return (
    <section aria-labelledby="page-title">
      <div className="page-head">
        <h1 id="page-title">Contracts</h1>
      </div>

      <div className="hero">
        <div
          className={`dropzone${dragging ? " dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void uploadFiles(e.dataTransfer.files);
          }}
        >
          <span className="dz-icon">
            <Icon name="upload" size={24} />
          </span>
          <strong className="dz-title">Drop contracts here</strong>
          <span className="dz-sub" title="Scanned PDFs without a text layer can’t be read.">
            PDF or TXT · up to 10 MB
          </span>
          <button type="button" className="btn primary large" onClick={() => input.current?.click()}>
            Choose Files…
          </button>
          <input
            ref={input}
            className="visually-hidden"
            type="file"
            accept={ACCEPT}
            multiple
            tabIndex={-1}
            aria-hidden="true"
            onChange={(e) => {
              if (e.target.files) void uploadFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        <div className="stats">
          <Stat icon="doc" tone="tone-neutral" label="Contracts" value={contracts ? stats.total : "–"} />
          <Stat
            icon="warning"
            tone="tone-warn"
            label="To Review"
            value={contracts ? stats.toReview : "–"}
            to="/review"
          />
          <Stat icon="check" tone="tone-ok" label="Done" value={contracts ? stats.done : "–"} />
          <Stat
            icon="coins"
            tone="tone-neutral"
            label="Model Spend"
            value={contracts ? fmt.usdShort(stats.spend) : "–"}
            title={contracts ? fmt.usd(stats.spend) : undefined}
          />
        </div>
      </div>

      <div className="list-head">
        <h2 className="section-title">All Contracts</h2>
        <div className="segmented" role="radiogroup" aria-label="Show">
          {(
            [
              ["all", "All"],
              ["needs_review", "Needs Review"],
              ["done", "Done"],
            ] as const
          ).map(([key, label]) => (
            <label key={key}>
              <input type="radio" name="filter" checked={filter === key} onChange={() => setFilter(key)} />
              {label}
              <span className="seg-count tnum">{counts[key]}</span>
            </label>
          ))}
        </div>
        <label className="search">
          <Icon name="scope" size={14} />
          <span className="visually-hidden">Search contracts</span>
          <input type="search" value={query} placeholder="Search" onChange={(e) => setQuery(e.target.value)} />
        </label>
      </div>

      {loadError && (
        <div className="banner tone-bad" role="alert">
          <Icon name="warning" />
          <div className="banner-body">Couldn’t load contracts ({loadError}). Retrying…</div>
        </div>
      )}
      {contracts == null ? (
        !loadError && (
          <div className="panel list-loading">
            {Array.from({ length: 4 }, (_, i) => (
              <span key={i} className="skeleton" />
            ))}
          </div>
        )
      ) : all.length === 0 ? (
        <div className="panel empty">
          <Icon name="doc" size={28} />
          <strong>No contracts yet</strong>
          <span>Drop a file above to start.</span>
        </div>
      ) : shown.length === 0 ? (
        <div className="panel empty">
          <Icon name="scope" size={28} />
          <strong>No matches</strong>
          <button
            type="button"
            className="btn plain"
            onClick={() => {
              setFilter("all");
              setQuery("");
            }}
          >
            Clear Filters
          </button>
        </div>
      ) : (
        <div className="panel table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">File</th>
                <th scope="col">Status</th>
                <th scope="col" className="num hide-sm">
                  To Review
                </th>
                <th scope="col" className="num hide-sm">
                  Cost
                </th>
              </tr>
            </thead>
            <tbody>
              {shown.map((c) => (
                <tr key={c.id} onClick={() => navigate(`/contracts/${c.id}`)}>
                  <td>
                    <div className="file-cell">
                      <FileTile name={c.filename} />
                      <div className="file-text">
                        <Link to={`/contracts/${c.id}`} title={c.filename} onClick={(e) => e.stopPropagation()}>
                          {middleTruncate(c.filename)}
                        </Link>
                        <span className="sub tnum">
                          {c.n_pages} {c.n_pages === 1 ? "page" : "pages"} · {fmt.date(c.created_at)}
                        </span>
                        {c.error && <span className="sub bad">{c.error}</span>}
                        {c.stop_reason && <span className="sub warn">Partial: {c.stop_reason.replace(/_/g, " ")}</span>}
                      </div>
                    </div>
                  </td>
                  <td>
                    <StatusBadge status={c.status} />
                  </td>
                  <td className="num hide-sm">
                    {c.pending_reviews > 0 ? (
                      <Link
                        className="count-link"
                        to="/review"
                        aria-label={`${c.pending_reviews} to review`}
                        onClick={(e) => e.stopPropagation()}
                      >
                        {c.pending_reviews}
                      </Link>
                    ) : (
                      <span className="secondary" aria-label="None">
                        –
                      </span>
                    )}
                  </td>
                  <td className="num hide-sm secondary" title={fmt.usd(c.cost_usd)}>
                    {fmt.usdShort(c.cost_usd)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <Toasts items={toasts.items} onDismiss={toasts.dismiss} />
    </section>
  );
}
