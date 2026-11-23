"""Token counting with tiktoken (o200k_base, used by gpt-4.1 / gpt-4o models)."""

from __future__ import annotations

import logging
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception as e:  # offline without a cached encoding file
        log.warning(
            "tiktoken unavailable (%s); using a 4-chars-per-token estimate", type(e).__name__
        )
        return None


def count_tokens(text: str) -> int:
    enc = _encoding()
    if enc is None:
        return max(1, len(text) // 4) if text else 0
    return len(enc.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> tuple[str, bool]:
    """Cut text to at most max_tokens. Returns (text, was_truncated)."""
    enc = _encoding()
    if enc is None:
        limit = max_tokens * 4
        return (text[:limit], len(text) > limit)
    ids = enc.encode(text, disallowed_special=())
    if len(ids) <= max_tokens:
        return text, False
    return enc.decode(ids[:max_tokens]), True
