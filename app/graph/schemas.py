"""Structured outputs the models must return (OpenAI structured outputs, strict JSON schema).

The model returns the quote and the id of the excerpt it copied it from. Character offsets
(`start_char`, `end_char`) are then resolved and verified by the deterministic grounding
check, because language models cannot count characters reliably.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClauseExtraction(BaseModel):
    """One clause type, from retrieved excerpts (approaches B and C)."""

    present: bool = Field(description="True only if the excerpts contain this clause type.")
    quote: str = Field(
        description="Exact text copied character for character from ONE excerpt: the shortest "
        "contiguous passage that states the clause (usually one sentence or subsection). "
        'Empty string when present is false. No paraphrasing, no "...".'
    )
    excerpt_id: int | None = Field(
        description="id of the excerpt the quote was copied from; null when present is false."
    )
    normalized_value: str | None = Field(
        description="Normalized value as described in the task, or null if not applicable."
    )
    confidence: float = Field(description="Probability from 0 to 1 that this answer is correct.")
    reason: str = Field(description="One short sentence explaining the answer.")


class ClauseFinding(BaseModel):
    """One clause type, from the full contract (approach A baseline)."""

    present: bool = Field(description="True only if the contract contains this clause type.")
    quote: str = Field(
        description="Exact text copied character for character from the contract: the shortest "
        "contiguous passage that states the clause. Empty string when present is false."
    )
    normalized_value: str | None = Field(
        description="Normalized value as described in the task, or null if not applicable."
    )
    confidence: float = Field(description="Probability from 0 to 1 that this answer is correct.")
    reason: str = Field(description="One short sentence explaining the answer.")


class Verification(BaseModel):
    """Second opinion on one "present" answer (approach C). Reason comes first, so the model
    explains before it decides."""

    reason: str = Field(description="One or two sentences: does the passage meet the definition?")
    establishes_clause: bool = Field(
        description="True only if the passage itself establishes this clause type."
    )
    confidence: float = Field(description="Probability from 0 to 1 that your decision is right.")


class BaselineExtraction(BaseModel):
    """All 10 clause types in one call (approach A)."""

    governing_law: ClauseFinding
    expiration_date: ClauseFinding
    renewal_term: ClauseFinding
    termination_for_convenience: ClauseFinding
    cap_on_liability: ClauseFinding
    uncapped_liability: ClauseFinding
    non_compete: ClauseFinding
    exclusivity: ClauseFinding
    change_of_control: ClauseFinding
    anti_assignment: ClauseFinding
