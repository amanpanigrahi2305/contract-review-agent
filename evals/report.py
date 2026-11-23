"""Write the results tables from evals/results/*.json (no numbers typed by hand).

For each approach it picks the latest test-split run, preferring real-model runs without
cache replays, then real runs with cache replays, then fake-model runs. Confidence
intervals come from evals/results/bootstrap.json (written by evals/bootstrap.py); an
interval is shown only if it was computed for the run shown. Writes evals/RESULTS.md and
replaces the block between the RESULTS markers in README.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.clauses import CLAUSES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
README = ROOT / "README.md"
BOOT = RESULTS / "bootstrap.json"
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


def load_boot() -> dict[str, Any]:
    return json.loads(BOOT.read_text()) if BOOT.exists() else {}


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


def boot_run(boot: dict[str, Any], r: dict[str, Any] | None) -> dict[str, Any] | None:
    return boot.get("runs", {}).get(r["run_id"]) if r else None


def boot_pair(
    boot: dict[str, Any], first: dict[str, Any] | None, second: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not first or not second:
        return None
    for p in boot.get("paired", []):
        if p["first"] == first["run_id"] and p["second"] == second["run_id"]:
            return p
    return None


def with_ci(r: dict[str, Any], metric: str, boot: dict[str, Any]) -> str:
    value = f3(r["metrics"]["overall"][metric])
    b = (boot_run(boot, r) or {}).get(metric)
    if not b or b["lo"] is None or b["hi"] is None:
        return value
    return f"{value} [{b['lo']:.2f}, {b['hi']:.2f}]"


def diff_ci(d: dict[str, Any]) -> str:
    return f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def overall_table(runs: list[dict[str, Any]], boot: dict[str, Any]) -> str:
    cols = [
        "Approach",
        "Model",
        "Contracts",
        "Detection P / R",
        "Detection F1 [95% CI]",
        "Span F1 [95% CI]",
        "Gov. law value acc.",
        "Expiration value acc.",
        "Grounded 1st try",
        "Review rate",
        "Auto-accepted precision [95% CI]",
        "Cost / contract",
        "Latency p50 / p95",
    ]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = []
    for key, name in APPROACHES.items():
        r = pick(runs, key)
        if r is None:
            rows.append(f"| {name} | {NOT_MEASURED} |" + " |" * (len(cols) - 2))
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
            f"{f3(o['precision'])} / {f3(o['recall'])} | {with_ci(r, 'f1', boot)} | "
            f"{with_ci(r, 'span_f1', boot)} | "
            f"{pct(gl['value_accuracy'])} (n={gl['value_n']}) | "
            f"{pct(ex['value_accuracy'])} (n={ex['value_n']}) | "
            f"{pct(o['grounded_first_try'])} | {pct(o['review_rate'])} | "
            f"{with_ci(r, 'auto_precision', boot)} | "
            f"${r['ops']['cost_per_contract_mean']:.4f} | {lat} |"
        )
    return head + "\n".join(rows) + "\n"


def ci_note(boot: dict[str, Any]) -> str:
    if not boot:
        return ""
    return (
        f"\n95% CI in brackets: {boot['method']} over contracts ({boot['resamples']:,} resamples, "
        f"seed {boot['seed']}) by `evals/bootstrap.py`, from the runs' raw answers; no model "
        "calls. A contract is the unit, because its 10 answers share one text and one run.\n"
    )


def paired_table(runs: list[dict[str, Any]], boot: dict[str, Any]) -> str:
    rows = []
    for first, second in (("A", "C"), ("B", "C"), ("A", "B")):
        p = boot_pair(boot, pick(runs, first), pick(runs, second))
        if p is None:
            continue
        rows.append(
            f"| {second} - {first} | {diff_ci(p['f1'])} | {diff_ci(p['span_f1'])} | "
            f"{diff_ci(p['auto_precision'])} |"
        )
    if not rows:
        return ""
    return (
        "\n**Paired differences** (the same resampled contracts for both approaches; an "
        "interval that includes 0 means no clear difference on this sample):\n\n"
        "| Difference | Detection F1 [95% CI] | Span F1 [95% CI] | "
        "Auto-accepted precision [95% CI] |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
    )


def a_vs_c(runs: list[dict[str, Any]], boot: dict[str, Any]) -> str:
    """A plain-words comparison of A and C, worded from the intervals (not typed by hand)."""
    ra, rc = pick(runs, "A"), pick(runs, "C")
    ba, bc, p = boot_run(boot, ra), boot_run(boot, rc), boot_pair(boot, ra, rc)
    if ra is None or rc is None or not ba or not bc or not p:
        return ""

    def overlap(m: str) -> bool:
        return ba[m]["lo"] <= bc[m]["hi"] and bc[m]["lo"] <= ba[m]["hi"]

    def iv(b: dict[str, Any], m: str) -> str:
        return f"{b[m]['point']:.3f} [{b[m]['lo']:.3f}, {b[m]['hi']:.3f}]"

    oa, oc = ra["metrics"]["overall"], rc["metrics"]["overall"]
    if overlap("f1") and overlap("span_f1"):
        text = (
            "**A and C are not different in quality on this sample.** Their 95% intervals "
            f"overlap for detection F1 (A {iv(ba, 'f1')}, C {iv(bc, 'f1')}) and span F1 "
            f"(A {iv(ba, 'span_f1')}, C {iv(bc, 'span_f1')}); the paired difference C - A is "
            f"{diff_ci(p['f1'])} for F1."
        )
    else:
        text = (
            "**A and C differ in quality on this sample:** detection F1 "
            f"A {iv(ba, 'f1')}, C {iv(bc, 'f1')}; span F1 A {iv(ba, 'span_f1')}, "
            f"C {iv(bc, 'span_f1')}."
        )
    ca, cc = ra["ops"]["cost_per_contract_mean"], rc["ops"]["cost_per_contract_mean"]
    change = 1 - cc / ca
    text += (
        f" C costs {100 * abs(change):.0f}% {'less' if change > 0 else 'more'} per contract "
        f"(${cc:.4f} vs ${ca:.4f})"
    )
    m = "auto_precision"
    if p[m]["lo"] > 0 or p[m]["hi"] < 0:
        how = (
            f"the two intervals overlap only from {bc[m]['lo']:.3f} to {ba[m]['hi']:.3f}, "
            "but the paired difference"
            if overlap(m)
            else "the intervals do not overlap, and the paired difference"
        )
        word = "higher" if p[m]["lo"] > 0 else "lower"
        text += (
            f" and has {word} auto-accepted precision ({oc[m]:.3f} vs {oa[m]:.3f}; {how}, "
            f"{diff_ci(p[m])}, does not include 0)."
        )
    else:
        text += (
            f"; its auto-accepted precision is not clearly different from A's ({oc[m]:.3f} vs "
            f"{oa[m]:.3f}; paired difference {diff_ci(p[m])})."
        )
    costs = []
    if oc["recall"] < oa["recall"]:
        costs.append(f"lower recall ({oc['recall']:.3f} vs {oa['recall']:.3f})")
    if oc["review_rate"] > oa["review_rate"]:
        costs.append(
            f"a larger review queue ({pct(oc['review_rate'])} vs {pct(oa['review_rate'])} "
            "of clauses)"
        )
    if costs:
        text += " The price is " + " and ".join(costs) + "."
    return "\n" + text + "\n"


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
    boot = load_boot()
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
        + overall_table(runs, boot)
        + ci_note(boot)
        + a_vs_c(runs, boot)
        + paired_table(runs, boot)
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
