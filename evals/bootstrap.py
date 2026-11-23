"""95% bootstrap confidence intervals over contracts, from existing runs (no model calls).

    uv run python -m evals.bootstrap

For every test-split run with a raw file (evals/results/raw/<run_id>.jsonl, written by
run_evals) it resamples the contracts with replacement RESAMPLES times (fixed SEED) and
recomputes detection F1, span F1 and auto-accepted precision on each resample. The
interval is the 2.5th to 97.5th percentile (percentile bootstrap).

Why contracts and not single answers: the 10 answers of one contract share one text and
one model run, so they are not independent. Resampling whole contracts keeps that.

It also gives paired intervals for the differences between the runs that report.py shows
(C - A, C - B, B - A), using the same resampled contracts for both runs. That is a
sharper test than checking whether two separate intervals overlap.

The point estimates are recomputed from the raw file with the metrics code and must equal
the metrics in the run's result file. Writes evals/results/bootstrap.json (committed;
report.py reads it), so the README does not need the raw files.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from evals.metrics import Item, percentile, prf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
OUT = RESULTS / "bootstrap.json"
SEED = 2305
RESAMPLES = 1000
LEVEL = 0.95
METRICS = ("f1", "span_f1", "auto_precision")
PAIRS = (("A", "C"), ("B", "C"), ("A", "B"))  # difference = second - first


@dataclass(frozen=True)
class Counts:
    """The counts the three metrics need, for one contract or a sum of contracts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    span_ok: int = 0
    auto_tp: int = 0
    auto_fp: int = 0

    def __add__(self, o: Counts) -> Counts:
        return Counts(*(a + b for a, b in zip(self.astuple(), o.astuple(), strict=True)))

    def astuple(self) -> tuple[int, ...]:
        return (self.tp, self.fp, self.fn, self.span_ok, self.auto_tp, self.auto_fp)


def counts_of(items: Iterable[Item]) -> Counts:
    tp = fp = fn = span = a_tp = a_fp = 0
    for i in items:
        tp += i.pred_present and i.gold_present
        fp += i.pred_present and not i.gold_present
        fn += not i.pred_present and i.gold_present
        span += i.span_ok
        if not i.reviewed:
            a_tp += i.pred_present and i.gold_present
            a_fp += i.pred_present and not i.gold_present
    return Counts(tp, fp, fn, span, a_tp, a_fp)


def scores(c: Counts) -> dict[str, float | None]:
    """Same formulas as metrics.summarize (checked against the result files in main)."""
    f1 = prf(c.tp, c.fp, c.fn)[2]
    n_pred, n_gold = c.tp + c.fp, c.tp + c.fn
    sp = c.span_ok / n_pred if n_pred else None
    sr = c.span_ok / n_gold if n_gold else None
    sf = (
        2 * sp * sr / (sp + sr)
        if sp and sr
        else (0.0 if sp is not None and sr is not None else None)
    )
    auto = c.auto_tp / (c.auto_tp + c.auto_fp) if c.auto_tp + c.auto_fp else None
    return {"f1": f1, "span_f1": sf, "auto_precision": auto}


def draws(n: int, resamples: int = RESAMPLES, seed: int = SEED) -> list[list[int]]:
    """Resampled contract indices; the same for every run with the same n (paired)."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]


def resampled_scores(per_contract: Sequence[Counts], idx: list[list[int]]) -> list[dict]:
    out = []
    for d in idx:
        total = Counts()
        for j in d:
            total = total + per_contract[j]
        out.append(scores(total))
    return out


def interval(values: Sequence[float | None], level: float = LEVEL) -> dict[str, Any]:
    xs = [v for v in values if v is not None]
    tail = (1 - level) / 2 * 100
    return {
        "lo": percentile(xs, tail),
        "hi": percentile(xs, 100 - tail),
        "undefined_resamples": len(values) - len(xs),
    }


def load_items(run_id: str) -> list[Item]:
    names = [f.name for f in fields(Item)]
    rows = [json.loads(line) for line in (RESULTS / "raw" / f"{run_id}.jsonl").open()]
    return [Item(**{k: r[k] for k in names}) for r in rows]


def per_contract_counts(items: Iterable[Item], titles: Sequence[str]) -> list[Counts]:
    by: dict[str, list[Item]] = {t: [] for t in titles}
    for i in items:
        by[i.contract].append(i)
    return [counts_of(by[t]) for t in titles]


def analyse_run(per_contract: Sequence[Counts], idx: list[list[int]]) -> dict[str, Any]:
    point = scores(sum(per_contract, Counts()))
    boot = resampled_scores(per_contract, idx)
    return {m: {"point": point[m], **interval([b[m] for b in boot])} for m in METRICS}


def paired(
    a: Sequence[Counts], b: Sequence[Counts], idx: list[list[int]]
) -> dict[str, dict[str, Any]]:
    pa, pb = scores(sum(a, Counts())), scores(sum(b, Counts()))
    ba, bb = resampled_scores(a, idx), resampled_scores(b, idx)
    out = {}
    for m in METRICS:
        diffs = [
            y[m] - x[m] if x[m] is not None and y[m] is not None else None
            for x, y in zip(ba, bb, strict=True)
        ]
        defined = [d for d in diffs if d is not None]
        pm_a, pm_b = pa[m], pb[m]
        out[m] = {
            "diff": pm_b - pm_a if pm_a is not None and pm_b is not None else None,
            **interval(diffs),
            "share_second_higher": sum(d > 0 for d in defined) / len(defined) if defined else None,
        }
    return out


def main() -> None:
    from evals.report import load_runs, pick

    all_runs = [r for r in load_runs() if r["split"] == "test"]
    runs = [r for r in all_runs if (RESULTS / "raw" / f"{r['run_id']}.jsonl").exists()]
    # Raw files are git-ignored. In a fresh clone, keep the committed intervals of runs whose
    # raw file is missing instead of dropping them (only if computed with the same settings).
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    keep = (old.get("seed"), old.get("resamples"), old.get("level")) == (SEED, RESAMPLES, LEVEL)
    counts: dict[str, list[Counts]] = {}
    titles_of: dict[str, list[str]] = {}
    result: dict[str, Any] = {
        "kind": "bootstrap",
        "unit": "contract",
        "method": "percentile bootstrap",
        "seed": SEED,
        "resamples": RESAMPLES,
        "level": LEVEL,
        "runs": {},
        "paired": [],
    }
    for r in sorted(runs, key=lambda r: r["run_id"]):
        titles = sorted(c["title"] for c in r["contracts"])
        items = load_items(r["run_id"])
        pc = per_contract_counts(items, titles)
        stored = r["metrics"]["overall"]
        recomputed = scores(sum(pc, Counts()))
        for m in METRICS:  # the raw file must reproduce the published metrics
            a, b = stored[m], recomputed[m]
            if (a is None) != (b is None) or (
                a is not None and b is not None and abs(a - b) > 1e-9
            ):
                raise SystemExit(f"{r['run_id']}: {m} {b} from raw != {a} in result file")
        counts[r["run_id"]], titles_of[r["run_id"]] = pc, titles
        result["runs"][r["run_id"]] = {
            "approach": r["approach"],
            "n_contracts": len(titles),
            **analyse_run(pc, draws(len(titles))),
        }
        print(
            f"{r['run_id']}: "
            + ", ".join(
                f"{m} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
                for m, v in result["runs"][r["run_id"]].items()
                if isinstance(v, dict)
            )
        )
    if keep:
        for run_id, entry in old.get("runs", {}).items():
            if run_id not in result["runs"]:
                result["runs"][run_id] = entry
                print(f"{run_id}: no raw file, kept the committed intervals")
    for first, second in PAIRS:
        ra, rb = pick(all_runs, first), pick(all_runs, second)  # the runs report.py shows
        if ra is None or rb is None:
            continue
        ia, ib = ra["run_id"], rb["run_id"]
        if ia not in counts or ib not in counts:
            kept = [p for p in old.get("paired", []) if (p["first"], p["second"]) == (ia, ib)]
            if keep and kept:
                result["paired"].append(kept[0])
                print(f"{second} - {first}: no raw file, kept the committed paired interval")
            continue
        if titles_of[ia] != titles_of[ib]:
            raise SystemExit(f"{ia} and {ib} cover different contracts; no paired comparison")
        diff = paired(counts[ia], counts[ib], draws(len(titles_of[ia])))
        result["paired"].append({"first": ia, "second": ib, **diff})
        print(
            f"{second} - {first}: "
            + ", ".join(
                f"{m} {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for m, v in diff.items()
            )
        )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
