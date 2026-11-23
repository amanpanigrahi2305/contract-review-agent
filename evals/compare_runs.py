"""Compare two runs of the same sample answer by answer (from evals/results/raw/, no model calls).

    uv run python -m evals.compare_runs C-test60-real-20261123T100536Z C-test60-real-...-nfkc

Prints how many (contract, clause) answers changed between the runs, which of the changes
were right or wrong against the labels, grounding failures in each run, and which test
contracts contain characters that Unicode NFKC folding changes (where the NFKC grounding
fix can act). Needs the raw files written by run_evals and, for the NFKC part, `make data`.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

RAW = Path(__file__).resolve().parent / "results" / "raw"


def load_raw(run_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    rows = [json.loads(line) for line in (RAW / f"{run_id}.jsonl").read_text().splitlines()]
    return {(r["contract"], r["clause"]): r for r in rows}


def nfkc_changed(text: str) -> Counter[str]:
    return Counter(ch for ch in text if ch >= "\x80" and unicodedata.normalize("NFKC", ch) != ch)


def grounding_failures(rows: dict[tuple[str, str], dict[str, Any]]) -> tuple[int, int]:
    first = sum(r.get("grounded_first_try") is False for r in rows.values())
    final = sum("ungrounded_quote" in (r.get("flags") or []) for r in rows.values())
    return first, final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    args = ap.parse_args()
    old, new = load_raw(args.old), load_raw(args.new)
    if old.keys() != new.keys():
        raise SystemExit("the two runs do not cover the same (contract, clause) pairs")

    changed = [k for k in old if old[k]["pred_present"] != new[k]["pred_present"]]
    fixed = sum(new[k]["pred_present"] == new[k]["gold_present"] for k in changed)
    status = sum(old[k]["status"] != new[k]["status"] for k in old)
    span = sum(old[k]["span_ok"] != new[k]["span_ok"] for k in old)
    rej_old = sum("verifier_rejected" in (r.get("flags") or []) for r in old.values())
    rej_new = sum("verifier_rejected" in (r.get("flags") or []) for r in new.values())
    print(f"answers compared: {len(old)}")
    print(
        f"present / not-present changed: {len(changed)} ({fixed} now right, "
        f"{len(changed) - fixed} now wrong)"
    )
    print(f"review status changed: {status}; span correctness changed: {span}")
    print(f"verifier rejections: {rej_old} -> {rej_new}")
    for name, rows in (("old", old), ("new", new)):
        first, final = grounding_failures(rows)
        print(f"{name}: not grounded on 1st try {first}, still ungrounded after retry {final}")

    affected: dict[str, Counter[str]] = {}
    try:
        from evals.cuad import load_sample

        titles = {c for c, _ in old}
        for c in load_sample("test"):
            if c.title in titles and (n := nfkc_changed(c.text)):
                affected[c.title] = n
    except FileNotFoundError:
        print("CUAD not downloaded (make data): NFKC part skipped")
        return
    chars: Counter[str] = Counter()
    for n in affected.values():
        chars.update(n)
    print(
        f"contracts with characters NFKC changes: {len(affected)}; characters: "
        + ", ".join(f"U+{ord(ch):04X} x{v}" for ch, v in chars.most_common())
    )
    in_affected = [k for k in changed if k[0] in affected]
    print(f"changed answers in those contracts: {len(in_affected)}")
    for k in changed:
        o, n = old[k], new[k]
        mark = "NFKC" if k[0] in affected else "    "
        print(
            f"  {mark} {k[1]:<28} gold={'yes' if o['gold_present'] else 'no ':<3} "
            f"{'yes' if o['pred_present'] else 'no'} -> {'yes' if n['pred_present'] else 'no'} "
            f"{k[0][:55]}"
        )


if __name__ == "__main__":
    main()
