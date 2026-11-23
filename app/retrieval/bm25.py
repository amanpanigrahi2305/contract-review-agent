"""BM25 over the chunks of one contract."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "hereby",
        "herein",
        "hereof",
        "hereto",
        "hereunder",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "such",
        "shall",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "upon",
        "was",
        "which",
        "will",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, texts: Sequence[str]) -> None:
        self._n = len(texts)
        corpus = [tokenize(t) or ["_empty_"] for t in texts]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (position, score) with a positive score, best first."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(self._n), key=lambda i: (-scores[i], i))
        return [(i, float(scores[i])) for i in ranked[:k] if scores[i] > 0]
