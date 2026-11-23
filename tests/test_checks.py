import pytest

from app.checks.confidence import ConfidenceRules, find_conflicts, level, score
from app.checks.grounding import GroundingChecker, normalize_ws
from app.checks.normalizers import (
    PERPETUAL,
    gold_expiration,
    gold_jurisdictions,
    normalize_date,
    normalize_duration,
    normalize_expiration,
    normalize_jurisdiction,
)
from app.checks.schema import schema_problems

TEXT = (
    "12. GOVERNING LAW\n\n12.1  This Agreement shall be governed by the laws of\n"
    "the State of Delaware. Each party submits to the courts of New York.\n\n"
    "13. NOTICES — All notices shall be in writing (“Notice”)."
)


# ------------------------------------------------------------------ grounding
def test_grounding_pass_with_exact_offsets() -> None:
    g = GroundingChecker(TEXT)
    q = "This Agreement shall be governed by the laws of the State of Delaware."
    r = g.locate(q)
    assert r.passed and r.start is not None and r.end is not None
    assert normalize_ws(TEXT[r.start : r.end]) == q
    assert TEXT[r.start : r.end].startswith("This Agreement")
    assert g.verify_offsets(q, r.start, r.end)


def test_grounding_whitespace_cases() -> None:
    g = GroundingChecker(TEXT)
    # extra spaces, tabs and newlines in the quote; nbsp in the text
    assert g.locate("governed  by the\tlaws of\n\nthe State of Delaware. Each party").passed
    # curly quotes and em dash in the text, straight ones in the quote
    assert g.locate('13. NOTICES - All notices shall be in writing ("Notice").').passed
    # leading/trailing whitespace
    assert g.locate("   the courts of New York.  ").passed


def test_grounding_folds_unicode_compatibility_forms() -> None:
    # PDF text with a Greek question mark (U+037E) for ";" and an "fi" ligature
    text = "consent may be withheld at its discretion; provided that the ﬁrst Party"
    g = GroundingChecker(text)
    r = g.locate("consent may be withheld at its discretion; provided that the first Party")
    assert r.passed and r.start == 0 and r.end == len(text)


def test_grounding_ignores_layout_filler_but_not_words() -> None:
    text = "the rights pursuant ------------- hereto and the obligations ____ of the parties"
    g = GroundingChecker(text)
    r = g.locate("the rights pursuant hereto and the obligations of the parties")
    assert r.passed and r.start == 0 and r.end == len(text)
    assert not g.locate("the rights pursuant thereto and the obligations of the parties").passed


def test_grounding_fail_cases() -> None:
    g = GroundingChecker(TEXT)
    assert (
        g.locate("This Agreement shall be governed by the laws of California.").reason
        == "not_found"
    )
    assert g.locate("").reason == "empty_quote"
    assert not g.locate("shall be governed ... State of Delaware").passed  # elided text
    # case matters: an exact quote
    assert not g.locate("THIS AGREEMENT SHALL BE GOVERNED").passed


def test_grounding_prefers_occurrence_inside_cited_window() -> None:
    text = "Assignment requires consent. " * 2 + "END"
    g = GroundingChecker(text)
    second = text.index("Assignment", 5)
    r = g.locate("Assignment requires consent.", window=(second, len(text)))
    assert r.passed and r.start == second and r.in_window is True
    r = g.locate("Assignment requires consent.", window=(len(text) - 3, len(text)))
    assert r.passed and r.in_window is False


def test_verify_offsets_rejects_wrong_offsets() -> None:
    g = GroundingChecker(TEXT)
    assert not g.verify_offsets("the State of Delaware.", 0, 10)
    assert not g.verify_offsets("x", -1, 5)


def test_schema_problems() -> None:
    assert schema_problems(False, "", None, {1}) == []
    assert schema_problems(True, "  ", 1, {1}) == ["missing_quote"]
    assert schema_problems(True, "Delaware", 1, {1}) == ["quote_too_short"]
    assert schema_problems(True, "A long enough quote here.", 7, {1, 2}) == ["unknown_excerpt_id"]


# ---------------------------------------------------------------- normalizers
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Delaware", "Delaware"),
        ("the State of New York", "New York"),
        ("governed by the laws of Delaware; venue in the courts of New York", "Delaware"),
        (
            "The courts of New York ... governed by the laws of the Commonwealth of Pennsylvania",
            "Pennsylvania",
        ),
        ("laws of the State of West Virginia", "West Virginia"),
        ("laws of New Mexico", "New Mexico"),
        ("laws of England and Wales", "England"),
        ("laws of the Province of Ontario and the federal laws of Canada", "Ontario, Canada"),
        ("British Columbia, Canada", "British Columbia, Canada"),
        ("laws of the People's Republic of China", "People's Republic of China"),
        ("PRC law", "People's Republic of China"),
        ("Hong Kong SAR", "Hong Kong"),
        ("laws of Arkansas", "Arkansas"),
        ("laws of the District of Columbia", "District of Columbia"),
        ("no jurisdiction here", None),
        (None, None),
    ],
)
def test_normalize_jurisdiction(text: str | None, expected: str | None) -> None:
    assert normalize_jurisdiction(text) == expected


def test_gold_jurisdictions() -> None:
    assert gold_jurisdictions("Illinois; New York") == {"Illinois", "New York"}
    assert gold_jurisdictions("California; the state in which the breach occurs") == {"California"}
    assert gold_jurisdictions("[* * *]") == set()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("December 31, 2022", "2022-12-31"),
        ("Dec. 31, 2022", "2022-12-31"),
        ("31 December 2022", "2022-12-31"),
        ("the 31st day of December, 2022", "2022-12-31"),
        ("12/31/2022", "2022-12-31"),
        ("12/31/98", "1998-12-31"),
        ("2022-12-31", "2022-12-31"),
        ("February 30, 2022", None),
        ("no date", None),
    ],
)
def test_normalize_date(text: str, expected: str | None) -> None:
    assert normalize_date(text) == expected


def test_normalize_expiration_prefers_end_date() -> None:
    q = "commence on January 1, 2020 and shall continue until December 31, 2022"
    assert normalize_expiration(None, q) == "2022-12-31"
    assert normalize_expiration("2023-06-30", q) == "2023-06-30"  # model value first
    assert normalize_expiration(None, "This license is perpetual.") == PERPETUAL
    assert normalize_expiration(None, "for a period of five (5) years") is None


def test_gold_expiration() -> None:
    assert gold_expiration("4/30/18") == "2018-04-30"
    assert gold_expiration("12/31/98") == "1998-12-31"
    assert gold_expiration("Perpetual") == PERPETUAL
    assert gold_expiration("[]/[]/2016") is None
    assert gold_expiration("") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("successive one (1) year periods", "P1Y"),
        ("renew for additional twelve (12) month terms", "P1Y"),
        ("extended for 2 years", "P2Y"),
        ("renews for successive six month periods", "P6M"),
        ("thirty (30) days", "P30D"),
        ("renews annually", "P1Y"),
        ("P3Y", "P3Y"),
        ("no renewal", None),
    ],
)
def test_normalize_duration(text: str, expected: str | None) -> None:
    assert normalize_duration(text) == expected


def test_duration_uses_renewal_cue() -> None:
    q = "The initial term is five (5) years and shall renew for successive one (1) year terms."
    assert normalize_duration(None, q) == "P1Y"


# ------------------------------------------------------------------ confidence
def test_confidence_rules() -> None:
    rules = ConfidenceRules()
    conf, flags = score(
        model_confidence=0.95,
        present=True,
        grounded=True,
        attempts=1,
        top_cosine=0.5,
        needs_value=False,
        has_value=False,
        quote_in_window=True,
        rules=rules,
    )
    assert flags == [] and level(conf, flags, rules) == "high"
    conf, flags = score(
        model_confidence=0.95,
        present=True,
        grounded=True,
        attempts=2,
        top_cosine=0.5,
        needs_value=True,
        has_value=False,
        quote_in_window=True,
        rules=rules,
    )
    assert set(flags) == {"needed_retry", "value_not_normalized"}
    assert level(conf, flags, rules) == "low"
    conf, flags = score(
        model_confidence=0.7,
        present=False,
        grounded=None,
        attempts=1,
        top_cosine=0.1,
        needs_value=True,
        has_value=False,
        quote_in_window=None,
        rules=rules,
    )
    assert flags == [] and level(conf, flags, rules) == "medium"


def test_find_conflicts_ignores_compatible_pairs() -> None:
    spans = {
        "cap_on_liability": (0, 100),
        "uncapped_liability": (0, 100),
        "governing_law": (10, 90),
    }
    c = find_conflicts(spans)
    assert c["governing_law"] == {"cap_on_liability", "uncapped_liability"}
    assert "uncapped_liability" not in c["cap_on_liability"]
