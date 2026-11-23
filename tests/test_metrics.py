import pytest

from evals.metrics import Item, best_jaccard, compute, jaccard, percentile, prf, summarize


def test_jaccard_on_fixed_examples() -> None:
    assert jaccard("the laws of Delaware", "The LAWS of delaware.") == 1.0
    # {a,b,c} vs {b,c,d}: 2 shared / 4 total
    assert jaccard("a b c", "b c d") == pytest.approx(0.5)
    assert jaccard("a b", "c d") == 0.0
    assert jaccard("", "") == 1.0 and jaccard("a", "") == 0.0
    assert best_jaccard("a b c", ["x y", "a b c d"]) == pytest.approx(0.75)


def test_prf_on_fixed_examples() -> None:
    p, r, f = prf(tp=6, fp=2, fn=4)
    assert p == pytest.approx(0.75) and r == pytest.approx(0.6)
    assert f == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    assert prf(0, 0, 0) == (None, None, None)
    assert prf(0, 3, 2) == (0.0, 0.0, 0.0)


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([10], 95) == 10
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([], 50) is None


def _items() -> list[Item]:
    return [
        # TP with a good span
        Item(
            "c1",
            "governing_law",
            True,
            True,
            ["governed by the laws of Delaware"],
            "governed by the laws of Delaware",
            grounded_first_try=True,
            value_gold_set=["Delaware"],
            value_pred="Delaware",
        ),
        # TP with a bad span (Jaccard < 0.5)
        Item(
            "c1",
            "anti_assignment",
            True,
            True,
            ["may not assign without consent"],
            "notices shall be in writing to the address",
            grounded_first_try=False,
            reviewed=True,
        ),
        # FP
        Item("c1", "non_compete", False, True, [], "some text", grounded_first_try=True),
        # FN
        Item(
            "c2",
            "governing_law",
            True,
            False,
            ["laws of New York"],
            None,
            value_gold_set=["New York"],
        ),
        # TN, sent to review
        Item("c2", "non_compete", False, False, reviewed=True),
    ]


def test_summary_math() -> None:
    m = summarize(_items())
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["span_precision"] == pytest.approx(1 / 3)  # 1 correct span / 3 predicted
    assert m["span_recall"] == pytest.approx(1 / 3)  # 1 correct span / 3 labeled
    assert m["grounded_first_try"] == pytest.approx(2 / 3)
    assert m["review_rate"] == pytest.approx(2 / 5)
    # auto-accepted: items 1, 3, 4 -> TP, FP, FN -> precision 1/2
    assert m["auto_precision"] == pytest.approx(0.5)
    assert m["value_n"] == 2 and m["value_accuracy"] == pytest.approx(0.5)


def test_per_clause_breakdown() -> None:
    out = compute(_items(), ["governing_law", "non_compete", "anti_assignment"])
    gl = out["per_clause"]["governing_law"]
    assert (gl["tp"], gl["fn"]) == (1, 1) and gl["recall"] == pytest.approx(0.5)
    assert out["per_clause"]["non_compete"]["precision"] == 0.0
    assert out["overall"]["n"] == 5


def test_expiration_value_exact_match() -> None:
    i = Item(
        "c",
        "expiration_date",
        True,
        True,
        ["x"],
        "x",
        value_gold="2022-12-31",
        value_pred="2022-12-31",
    )
    assert i.value_ok
    i.value_pred = "perpetual"
    assert not i.value_ok
