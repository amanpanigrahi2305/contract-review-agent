"""Write the results tables from evals/results/*.json (no numbers typed by hand).

For each approach it picks the latest test-split run, preferring real-model runs without
cache replays, then real runs with cache replays, then fake-model runs. Writes
evals/RESULTS.md and replaces the block between the RESULTS markers in README.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.clauses import CLAUSES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
APPROACHES = {
    "A": "A. Baseline: full contract, one call",
    "B": "B. RAG: hybrid retrieval + small model + grounding check/retry",
    "C": "C. B + large-model verifier on present answers",
}
NOT_MEASURED = "not measured yet"


def load_runs() -> list[dict[str, Any]]:
    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
    return [r for r in runs if "approach" in r]  # skip other result files (injection check)


def pick(runs: list[dict[str, Any]], approach: str, split: str = "test") -> dict[str, Any] | None:
    cands = [r for r in runs if r["approach"] == approach and r["split"] == split]

    def rank(r: dict[str, Any]) -> tuple[int, str]:
        tier = (
            0
            if r["mode"] == "real" and r.get("cache_hits", 0) == 0
            else 1
            if r["mode"] == "real"
            else 2
        )
        return (-tier, r["finished_at"])

    return max(cands, key=rank) if cands else None


def models_used(r: dict[str, Any]) -> str:
    m = r["models"]
    if r["approach"] == "A":
        return f"`{m['large']}`"
    variant = (r.get("settings") or {}).get("variant") or {}
    out = f"`{m['small']}` + `{m['embed']}`"
    if variant.get("verify_with") == "large":
        out += f" + `{m['large']}` verifier"
    return out


def f3(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def secs(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def overall_table(runs: list[dict[str, Any]]) -> str:
    head = (
        "| Approach | Model | Contracts | Detection P / R / F1 | Span F1 | Gov. law value acc. | "
        "Expiration value acc. | Grounded 1st try | Review rate | Auto-accepted precision | "
        "Cost / contract | Latency p50 / p95 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for key, name in APPROACHES.items():
        r = pick(runs, key)
        if r is None:
            rows.append(f"| {name} | {NOT_MEASURED} |" + " |" * 10)
            continue
        o = r["metrics"]["overall"]
        pc = r["metrics"]["per_clause"]
        label = name + (" (fake model)" if r["mode"] == "fake" else "")
        lat = f"{secs(r['ops']['latency_p50_ms'])} / {secs(r['ops']['latency_p95_ms'])}"
        if r.get("cache_hits"):
            lat += " (cache replay)"
        gl, ex = pc["governing_law"], pc["expiration_date"]
        rows.append(
            f"| {label} | {models_used(r)} | {r['n_contracts']} | "
            f"{f3(o['precision'])} / {f3(o['recall'])} / {f3(o['f1'])} | {f3(o['span_f1'])} | "
            f"{pct(gl['value_accuracy'])} (n={gl['value_n']}) | "
            f"{pct(ex['value_accuracy'])} (n={ex['value_n']}) | "
            f"{pct(o['grounded_first_try'])} | {pct(o['review_rate'])} | "
            f"{f3(o['auto_precision'])} | ${r['ops']['cost_per_contract_mean']:.4f} | {lat} |"
        )
    return head + "\n".join(rows) + "\n"


def per_clause_table(runs: list[dict[str, Any]]) -> str:
    picked = {k: pick(runs, k) for k in APPROACHES}
    cols = [k for k, r in picked.items() if r is not None]
    if not cols:
        return ""
    head = "| Clause | Labeled present | " + " | ".join(f"{k}: F1 / span F1" for k in cols) + " |\n"
    head += "|---|---|" + "---|" * len(cols) + "\n"
    rows = []
    for c in CLAUSES:
        any_run = picked[cols[0]]
        assert any_run is not None
        m0 = any_run["metrics"]["per_clause"][c.key]
        cells = []
        for k in cols:
            r = picked[k]
            assert r is not None
            m = r["metrics"]["per_clause"][c.key]
            cells.append(f"{f3(m['f1'])} / {f3(m['span_f1'])}")
        rows.append(f"| {c.label} | {m0['tp'] + m0['fn']} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def sources(runs: list[dict[str, Any]]) -> str:
    lines = []
    for k in APPROACHES:
        r = pick(runs, k)
        if r is None:
            lines.append(f"- {k}: {NOT_MEASURED}")
        else:
            lines.append(
                f"- {k}: `evals/results/{r['run_id']}.json` ({r['mode']} model, "
                f"{r['n_contracts']} contracts, run cost ${r['spend_usd']:.4f})"
            )
    return "\n".join(lines) + "\n"


def cost_section(runs: list[dict[str, Any]]) -> str:
    """Cost per contract: tokens x list price (cache hits priced too), from the result files."""
    lines = []
    total = 0.0
    for k, name in APPROACHES.items():
        r = pick(runs, k)
        if r is None or r["mode"] != "real":
            lines.append(f"- {name}: {NOT_MEASURED}")
            continue
        costs = sorted(c["cost_usd"] for c in r["contracts"])
        total += r["spend_usd"]
        lines.append(
            f"- {name}: mean ${r['ops']['cost_per_contract_mean']:.4f} per contract "
            f"(min ${costs[0]:.4f}, max ${costs[-1]:.4f}; {models_used(r)})"
        )
    lines.append(f"- Billed for these three test runs together: ${total:.2f}")
    return "\n".join(lines) + "\n"


def build() -> str:
    runs = load_runs()
    any_test = [r for r in runs if r["split"] == "test"]
    n = max((r["n_contracts"] for r in any_test), default=0)
    intro = (
        f"Test sample: {n} contracts from the official CUAD v1 test split (fixed seed), "
        "10 clause types each. Generated by `evals/report.py` from the result files.\n\n"
        if n
        else ""
    )
    return (
        intro
        + overall_table(runs)
        + "\n**Per clause type (test sample):**\n\n"
        + per_clause_table(runs)
        + "\n**Cost per contract** (token counts x list prices in `app/config.py`):\n\n"
        + cost_section(runs)
        + "\n**Source files:**\n\n"
        + sources(runs)
    )


def main() -> None:
    body = build()
    (ROOT / "evals" / "RESULTS.md").write_text("# Eval results\n\n" + body)
    print("wrote evals/RESULTS.md")
    if README.exists():
        text = README.read_text()
        if START in text and END in text:
            pre, rest = text.split(START, 1)
            _, post = rest.split(END, 1)
            README.write_text(f"{pre}{START}\n{body}{END}{post}")
            print("updated README.md results block")
        else:
            print("README.md has no RESULTS markers; skipped")


if __name__ == "__main__":
    main()
