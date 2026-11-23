"""API request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ClauseOut(BaseModel):
    clause: str
    label: str
    present: bool | None
    quote: str | None
    start_char: int | None
    end_char: int | None
    page: int | None
    normalized_value: str | None
    confidence: float | None
    confidence_level: str
    reason: str | None
    status: str
    flags: list[str]
    attempts: int
    grounded: bool | None
    review_item_id: int | None = None


class ContractSummary(BaseModel):
    id: str
    filename: str
    source_type: str
    status: str
    n_pages: int
    created_at: datetime
    pending_reviews: int = 0
    cost_usd: float = 0.0
    latency_ms: float | None = None
    stop_reason: str | None = None
    error: str | None = None


class UploadOut(ContractSummary):
    duplicate: bool = False


class ContractDetail(ContractSummary):
    job_status: str | None = None
    model_calls: int = 0
    clauses: list[ClauseOut] = Field(default_factory=list)


class ContractText(BaseModel):
    id: str
    text: str
    page_map: list[list[int]]


class ReviewItemOut(BaseModel):
    id: int
    contract_id: str
    filename: str
    clause: str
    label: str
    reasons: list[str]
    created_at: datetime
    answer: ClauseOut
    context: str | None = None
    context_start: int | None = None


class ReviewDecisionIn(BaseModel):
    action: Literal["accept", "edit", "reject"]
    reviewer: str = Field(min_length=1, max_length=100)
    present: bool | None = None
    quote: str | None = Field(default=None, max_length=20_000)
    normalized_value: str | None = Field(default=None, max_length=255)


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    db: Literal["ok", "down"]
    model_mode: str
