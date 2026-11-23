from typing import Any

import pytest

from evals.bootstrap import (
    Counts,
    analyse_run,
    counts_of,
    draws,
    paired,
    per_contract_counts,
    scores,
)
from evals.metrics import Item, summarize
from evals.report import a_vs_c

SPAN = "governed by the laws of Delaware"


def _contract(name: str, tp: int, fp: int, fn: int, reviewed_fp: int = 0) -> list[Item]:
    items = [Item(name, "governing_law", True, True, [SPAN], SPAN) for _ in range(tp)]
    items += [Item(name, "exclusivity", False, True, [], "some text") for _ in range(fp)]
    items += [
        Item(name, "non_compete", False, True, [], "x", reviewed=True) for _ in range(reviewed_fp)
    ]
    items += [Item(name, "renewal_term", True, False, ["renews yearly"]) for _ in range(fn)]
    return items


def _mixed() -> list[Item]:
    out: list[Item] = []
    for i, (tp, fp, fn, rfp) in enumerate([(3, 1, 0, 0), (1, 0, 2, 1), (2, 2, 1, 0), (4, 0, 0, 1)]):
        out += _contract(f"c{i}", tp, fp, fn, rfp)
    out.append(Item("c0", "cap_on_liability", True, True, ["liability capped"], "unrelated"))
    return out


def test_scores_match_metrics_summarize() -> None:
    items = _mixed()
    want = summarize(items)
    got = scores(counts_of(items))
    for m in ("f1", "span_f1", "auto_precision"):
        assert got[m] == pytest.approx(want[m])


def test_counts_add() -> None:
    assert Counts(1, 2, 3, 4, 5, 6) + Counts(1, 1, 1, 1, 1, 1) == Counts(2, 3, 4, 5, 6, 7)


def test_draws_are_seeded_and_paired() -> None:
    assert draws(5, 20, seed=1) == draws(5, 20, seed=1)
    assert draws(5, 20, seed=1) != draws(5, 20, seed=2)
    assert all(len(d) == 5 and all(0 <= j < 5 for j in d) for d in draws(5, 20))


def test_identical_contracts_give_a_zero_width_interval() -> None:
    items = [i for k in range(6) for i in _contract(f"c{k}", 2, 1, 1)]
    pc = per_contract_counts(items, [f"c{k}" for k in range(6)])
    res = analyse_run(pc, draws(6, 50))
    for m in ("f1", "span_f1", "auto_precision"):
        assert res[m]["lo"] == pytest.approx(res[m]["point"])
        assert res[m]["hi"] == pytest.approx(res[m]["point"])


def test_interval_contains_the_point_estimate() -> None:
    items = _mixed()
    pc = per_contract_counts(items, ["c0", "c1", "c2", "c3"])
    res = analyse_run(pc, draws(4, 200))
    for m in ("f1", "span_f1", "auto_precision"):
        assert res[m]["lo"] <= res[m]["point"] <= res[m]["hi"]
        assert res[m]["lo"] < res[m]["hi"]


def test_paired_difference_of_a_run_with_itself_is_zero() -> None:
    pc = per_contract_counts(_mixed(), ["c0", "c1", "c2", "c3"])
    diff = paired(pc, pc, draws(4, 100))
    for m in ("f1", "span_f1", "auto_precision"):
        assert diff[m]["diff"] == 0 and diff[m]["lo"] == 0 and diff[m]["hi"] == 0
        assert diff[m]["share_second_higher"] == 0


def _run(approach: str, recall: float, review: float, ap: float, cost: float) -> dict[str, Any]:
    return {
        "run_id": f"{approach}-test",
        "approach": approach,
        "split": "test",
        "mode": "real",
        "cache_hits": 0,
        "finished_at": "2026-11-23T00:00:00",
        "metrics": {"overall": {"recall": recall, "review_rate": review, "auto_precision": ap}},
        "ops": {"cost_per_contract_mean": cost},
    }


def _ci(point: float, lo: float, hi: float) -> dict[str, float]:
    return {"point": point, "lo": lo, "hi": hi}


def _boot(c_f1: dict[str, float], diff_ap: dict[str, float]) -> dict[str, Any]:
    zero = {"diff": 0.0, "lo": -0.03, "hi": 0.03}
    return {
        "runs": {
            "A-test": {
                "f1": _ci(0.86, 0.83, 0.90),
                "span_f1": _ci(0.80, 0.76, 0.85),
                "auto_precision": _ci(0.83, 0.78, 0.88),
            },
            "C-test": {
                "f1": c_f1,
                "span_f1": _ci(0.80, 0.76, 0.84),
                "auto_precision": _ci(0.91, 0.87, 0.95),
            },
        },
        "paired": [
            {
                "first": "A-test",
                "second": "C-test",
                "f1": zero,
                "span_f1": zero,
                "auto_precision": diff_ap,
            }
        ],
    }


def test_a_vs_c_wording_follows_the_intervals() -> None:
    runs = [_run("A", 0.91, 0.03, 0.83, 0.0265), _run("C", 0.82, 0.15, 0.91, 0.0190)]
    text = a_vs_c(runs, _boot(_ci(0.86, 0.83, 0.89), {"diff": 0.08, "lo": 0.04, "hi": 0.12}))
    assert "A and C are not different in quality on this sample" in text
    assert "C costs 28% less per contract" in text
    assert "has higher auto-accepted precision" in text
    assert "lower recall (0.820 vs 0.910)" in text

    unclear = a_vs_c(runs, _boot(_ci(0.86, 0.83, 0.89), {"diff": 0.08, "lo": -0.01, "hi": 0.12}))
    assert "not clearly different from A's" in unclear

    apart = a_vs_c(runs, _boot(_ci(0.95, 0.92, 0.97), {"diff": 0.08, "lo": 0.04, "hi": 0.12}))
    assert "A and C differ in quality on this sample" in apart


def test_a_vs_c_is_empty_without_intervals_for_the_shown_runs() -> None:
    runs = [_run("A", 0.91, 0.03, 0.83, 0.0265), _run("C", 0.82, 0.15, 0.91, 0.0190)]
    assert a_vs_c(runs, {}) == ""
