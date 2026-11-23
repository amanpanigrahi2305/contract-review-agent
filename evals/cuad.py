"""Load CUAD v1 contracts, lawyer span labels and normalized answers from data/cuad/."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.clauses import CLAUSES, CLAUSES_BY_LABEL

ROOT = Path(__file__).resolve().parents[1]
CUAD_DIR = ROOT / "data" / "cuad"
SPLIT_FILES = {
    "test": CUAD_DIR / "split" / "test.json",
    "train": CUAD_DIR / "split" / "train_separate_questions.json",
}
MASTER_CSV = CUAD_DIR / "CUAD_v1" / "master_clauses.csv"
SPLITS_DIR = ROOT / "evals" / "splits"

# master_clauses.csv columns with lawyer-normalized answers we evaluate against
VALUE_COLUMNS = {
    "governing_law": "Governing Law-Answer",
    "expiration_date": "Expiration Date-Answer",
}


@dataclass(frozen=True)
class LabeledSpan:
    text: str
    start: int


@dataclass
class CuadContract:
    title: str
    text: str
    labels: dict[str, list[LabeledSpan]] = field(default_factory=dict)  # clause key -> spans

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def present(self, clause_key: str) -> bool:
        return bool(self.labels.get(clause_key))


def qa_label(qa_id: str) -> str:
    """Category label from a CUAD question id: "<title>__<Label>" (test) or
    "<title>__<Label>_<n>" (train_separate_questions)."""
    return re.sub(r"_\d+$", "", qa_id.rsplit("__", 1)[1])


def require_data() -> None:
    if not SPLIT_FILES["test"].exists():
        raise SystemExit("CUAD data not found. Run `make data` first.")


@lru_cache(maxsize=2)
def load_split(split: Literal["test", "train"]) -> dict[str, CuadContract]:
    """Return {title: contract} for an official CUAD split, keeping our 10 clause types."""
    require_data()
    raw = json.loads(SPLIT_FILES[split].read_text(encoding="utf-8"))
    out: dict[str, CuadContract] = {}
    for doc in raw["data"]:
        title = doc["title"]
        for para in doc["paragraphs"]:
            context = para["context"]
            c = out.setdefault(title, CuadContract(title=title, text=context))
            if c.text != context:
                raise ValueError(f"{title}: several different contexts in one contract")
            for qa in para["qas"]:
                label = qa_label(qa["id"])
                clause = CLAUSES_BY_LABEL.get(label)
                if clause is None:
                    continue
                spans = c.labels.setdefault(clause.key, [])
                for ans in qa["answers"]:
                    span = LabeledSpan(text=ans["text"], start=int(ans["answer_start"]))
                    if span not in spans:
                        spans.append(span)
    return out


@lru_cache(maxsize=1)
def category_labels(split: Literal["test", "train"] = "test") -> set[str]:
    """Every category label that appears in the split (to check our label spelling)."""
    require_data()
    raw = json.loads(SPLIT_FILES[split].read_text(encoding="utf-8"))
    return {qa_label(qa["id"]) for d in raw["data"] for p in d["paragraphs"] for qa in p["qas"]}


def _title_key(name: str) -> str:
    stem = name.strip()
    for ext in (".pdf", ".PDF", ".txt", ".TXT"):
        stem = stem.removesuffix(ext)
    # master_clauses.csv keeps "&" in file names; the JSON titles replace it with "_"
    return " ".join(stem.replace("&", "_").split()).lower()


@lru_cache(maxsize=1)
def load_master_answers() -> dict[str, dict[str, str]]:
    """{title key: {clause key: lawyer answer}} for Governing Law and Expiration Date."""
    require_data()
    out: dict[str, dict[str, str]] = {}
    with MASTER_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[_title_key(row["Filename"])] = {
                k: row[col].strip() for k, col in VALUE_COLUMNS.items()
            }
    return out


def master_answers_for(title: str) -> dict[str, str] | None:
    return load_master_answers().get(_title_key(title))


def load_sample(name: Literal["test", "dev"], n: int | None = None) -> list[CuadContract]:
    """Contracts of a fixed sample from evals/splits/<name>.json, in file order."""
    spec = json.loads((SPLITS_DIR / f"{name}.json").read_text())
    contracts = load_split(spec["source_split"])
    titles: list[str] = spec["titles"][: n or None]
    out = []
    for t in titles:
        c = contracts[t]
        if c.sha256 != spec["text_sha256"][t]:
            raise ValueError(f"{t}: contract text changed since the split was built")
        out.append(c)
    return out


ALL_LABELS = tuple(c.label for c in CLAUSES)
