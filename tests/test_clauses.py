import pytest

from app.clauses import CLAUSE_KEYS, CLAUSES
from evals import cuad


def test_ten_unique_clause_types() -> None:
    assert len(CLAUSES) == 10
    assert len(set(CLAUSE_KEYS)) == 10
    assert len({c.label for c in CLAUSES}) == 10


@pytest.mark.skipif(not cuad.SPLIT_FILES["test"].exists(), reason="CUAD not downloaded")
def test_labels_match_cuad_spelling() -> None:
    labels = cuad.category_labels("test")
    for c in CLAUSES:
        assert c.label in labels, c.label


def test_qa_label_parsing() -> None:
    assert cuad.qa_label("Some Title__Governing Law") == "Governing Law"
    assert cuad.qa_label("Some Title__Anti-Assignment_3") == "Anti-Assignment"
