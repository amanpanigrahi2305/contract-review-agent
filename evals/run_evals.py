"""Run one approach on a fixed sample and write evals/results/<run_id>.json.

    uv run python -m evals.run_evals --approach B --split test --n 60 --mode auto

--mode real  needs OPENAI_API_KEY (calls stop when the spend ledger reaches SPEND_LIMIT_USD)
--mode fake  the keyword fake model (no tokens; checks the pipeline, not the model)
--mode auto  real if OPENAI_API_KEY is set, else fake

Metrics files (no contract text) are committed. Per-clause details with quotes go to
evals/results/raw/ (git-ignored: CUAD text stays out of the repo).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app import runlog
from app.clauses import CLAUSE_KEYS
from app.config import Settings
from app.cost import SpendGuard
from app.llm.factory import build_models
from app.tracing import flush, setup_tracing
from evals.approaches import VARIANTS, ContractRun, run_baseline, run_graph
from evals.cuad import CuadContract, load_sample, master_answers_for
from evals.metrics import Item, compute, percentile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
log = logging.getLogger("evals")


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.strip()
    except Exception:
        return None


def to_items(c: CuadContract, run: ContractRun) -> list[Item]:
    from app.checks.normalizers import gold_expiration, gold_jurisdictions

    master = master_answers_for(c.title) or {}
    items = []
    for a in run.answers:
        k = a["clause"]
        spans = [s.text for s in c.labels.get(k, [])]
        it = Item(
            contract=c.title,
            clause=k,
            gold_present=bool(spans),
            pred_present=a.get("present") is True,
            gold_spans=spans,
            pred_quote=a.get("quote"),
            reviewed=a.get("status") in ("needs_review", "missing"),
            grounded_first_try=a.get("grounded_first_try"),
            value_pred=a.get("normalized_value"),
        )
        if k == "governing_law" and master.get(k):
            it.value_gold_set = sorted(gold_jurisdictions(master[k])) or None
        if k == "expiration_date" and master.get(k):
            it.value_gold = gold_expiration(master[k])
        items.append(it)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", choices=["A", "B", "C"], required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--mode", choices=["auto", "real", "fake"], default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")

    over: dict[str, Any] = {}
    if args.mode == "fake":
        over["model_mode"] = "fake"
    elif args.mode == "real":
        over["model_mode"] = "openai"
    settings = Settings(**over)
    models = build_models(settings)
    mode = "real" if models.mode == "openai" else "fake"
    if args.approach == "C" and "C" not in VARIANTS:
        sys.exit("approach C is not defined yet (see evals/LEDGER.md)")

    contracts = load_sample(args.split, args.n)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{args.approach}-{args.split}{len(contracts)}-{mode}-{stamp}" + (
        f"-{args.tag}" if args.tag else ""
    )
    runlog.configure(settings.runlog_path)
    setup_tracing(settings.phoenix_collector_endpoint, settings.service_name)
    spend = (
        SpendGuard(settings.spend_ledger_path, settings.spend_limit_usd) if mode == "real" else None
    )
    spend_before = spend.total() if spend else 0.0
    print(f"{run_id}: {len(contracts)} contracts, models={models.mode}")
    print(f"spend ledger so far: ${spend_before:.4f}")

    def one(c: CuadContract) -> ContractRun:
        if args.approach == "A":
            return run_baseline(c, models, settings, run_id)
        return run_graph(c, models, settings, run_id, VARIANTS[args.approach])

    t0 = time.perf_counter()
    runs: dict[str, ContractRun] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, c): c for c in contracts}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            r = f.result()
            runs[c.title] = r
            secs = r.latency_ms / 1000
            stop = r.stop_reason or ""
            print(f"  [{i}/{len(contracts)}] ${r.cost_usd:.4f} {secs:.1f}s {stop} {c.title[:60]}")
    wall = time.perf_counter() - t0
    flush()

    items: list[Item] = []
    for c in contracts:
        items.extend(to_items(c, runs[c.title]))
    metrics = compute(items, CLAUSE_KEYS)
    costs = [runs[c.title].cost_usd for c in contracts]
    lats = [runs[c.title].latency_ms for c in contracts]
    cache = {"calls": 0, "cached": 0}
    run_spend = 0.0  # this run only (the global ledger is shared with other processes)
    for m in (models.chat_small, models.chat_large, models.embedder):
        st = getattr(m, "stats", None)
        if st:
            cache["calls"] += int(st["calls"])
            cache["cached"] += int(st["cached"])
            run_spend += float(st.get("spent_usd", 0.0))
    stop_reasons = sorted({r.stop_reason for r in runs.values() if r.stop_reason})
    result = {
        "run_id": run_id,
        "approach": args.approach,
        "split": args.split,
        "n_contracts": len(contracts),
        "mode": mode,
        "models": {
            "small": settings.chat_model_small if mode == "real" else "fake-chat",
            "large": settings.chat_model_large if mode == "real" else "fake-chat-large",
            "embed": settings.embed_model if mode == "real" else "fake-embed",
            "used": settings.chat_model_large
            if args.approach == "A"
            else settings.chat_model_small,
        },
        "settings": {
            "chunk_tokens": settings.chunk_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "retrieval_k": settings.retrieval_k,
            "retry_k": settings.retry_k,
            "rrf_k": settings.rrf_k,
            "baseline_max_input_tokens": settings.baseline_max_input_tokens,
            "min_model_confidence": settings.min_model_confidence,
            "high_model_confidence": settings.high_model_confidence,
            "weak_retrieval_cosine": settings.weak_retrieval_cosine,
            "variant": asdict(VARIANTS[args.approach]) if args.approach in VARIANTS else None,
        },
        "git_commit": _git_commit(),
        "finished_at": datetime.now(UTC).isoformat(),
        "wall_s": round(wall, 1),
        "spend_usd": round(run_spend, 6),
        "llm_cache": settings.llm_cache,
        "llm_calls": cache["calls"],
        "cache_hits": cache["cached"],
        "stop_reasons": stop_reasons,
        "truncated_contracts": sum(r.truncated for r in runs.values()),
        "ops": {
            "cost_per_contract_mean": sum(costs) / len(costs),
            "cost_total": sum(costs),
            "latency_p50_ms": percentile(lats, 50),
            "latency_p95_ms": percentile(lats, 95),
        },
        "metrics": metrics,
        "contracts": [
            {
                "title": c.title,
                "cost_usd": round(runs[c.title].cost_usd, 6),
                "latency_ms": round(runs[c.title].latency_ms, 1),
                "stop_reason": runs[c.title].stop_reason,
                "truncated": runs[c.title].truncated,
                "input_tokens": runs[c.title].input_tokens,
            }
            for c in contracts
        ],
    }
    if "variant" in result["settings"] and result["settings"]["variant"]:
        result["settings"]["variant"].pop("query", None)  # a function, not data
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{run_id}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    raw = RESULTS / "raw"
    raw.mkdir(exist_ok=True)
    with (raw / f"{run_id}.jsonl").open("w") as f:
        for c in contracts:
            for it, a in zip(to_items(c, runs[c.title]), runs[c.title].answers, strict=True):
                f.write(
                    json.dumps(
                        {
                            **{k: v for k, v in asdict(it).items()},
                            "jaccard": round(it.jaccard, 3),
                            "span_ok": it.span_ok,
                            "value_ok": it.value_ok if it.value_evaluable else None,
                            "status": a.get("status"),
                            "flags": a.get("flags"),
                            "confidence": a.get("confidence"),
                            "attempts": a.get("attempts"),
                            "reason": a.get("reason"),
                            "error": a.get("error"),
                        }
                    )
                    + "\n"
                )
    o = metrics["overall"]
    print(f"done in {wall:.0f}s: F1={o['f1']} spanF1={o['span_f1']}")
    print(f"  grounded1st={o['grounded_first_try']} review={o['review_rate']}")
    cpc = result["ops"]["cost_per_contract_mean"]
    print(f"  cost/contract=${cpc:.4f} spent=${result['spend_usd']:.4f} hits={cache['cached']}")
    print(f"wrote evals/results/{run_id}.json")


if __name__ == "__main__":
    main()
