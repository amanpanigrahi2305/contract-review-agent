"""Runtime settings, read from the environment or `.env`.

Secrets (OPENAI_API_KEY) are only read here and are never logged: `Settings.__repr__`
masks them, and nothing in the app prints the settings object.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens: (input, output). Embedding models have no output price.
# Source: OpenAI pricing page, checked 2026-11-23. Cached-input discounts are ignored on
# purpose, so the meter can only over-estimate real spend.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "fake-chat": (0.0, 0.0),
    "fake-embed": (0.0, 0.0),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- database ---
    database_url: str = "postgresql+psycopg://cra:cra@localhost:5433/cra"

    # --- models ---
    # auto = OpenAI when OPENAI_API_KEY is set, otherwise the fake model (no tokens).
    model_mode: Literal["auto", "openai", "fake"] = "auto"
    openai_api_key: SecretStr | None = None
    chat_model_small: str = "gpt-4.1-mini"
    chat_model_large: str = "gpt-4.1"
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    openai_timeout_s: float = 90.0
    openai_max_retries: int = 4
    prices: dict[str, tuple[float, float]] = Field(default_factory=lambda: dict(DEFAULT_PRICES))

    # --- spend guard (all real-model calls, across processes) ---
    spend_limit_usd: float = 9.0
    spend_ledger_path: str = "var/spend.json"
    llm_cache_dir: str = "var/llm_cache"
    llm_cache: bool = True

    # --- per-contract limits ---
    max_model_calls_per_contract: int = 40
    contract_timeout_s: float = 600.0
    contract_cost_cap_usd: float = 0.50

    # --- retrieval / chunking ---
    chunk_tokens: int = 400
    chunk_overlap_tokens: int = 60
    retrieval_k: int = 5
    retry_k: int = 10
    rrf_k: int = 60

    # --- approach C verifier (product default; see evals/LEDGER.md entry 5) ---
    # large = CHAT_MODEL_LARGE gives a second opinion on every grounded "present" answer;
    # off = approach B (no verifier)
    verify_with: Literal["large", "small", "off"] | None = "large"

    def verifier(self) -> str | None:
        return None if self.verify_with in (None, "off") else self.verify_with

    # --- confidence rules ---
    min_model_confidence: float = 0.6
    high_model_confidence: float = 0.85
    weak_retrieval_cosine: float = 0.20

    # --- baseline (approach A) ---
    baseline_max_input_tokens: int = 120_000

    # --- API / jobs ---
    max_upload_mb: float = 10.0
    max_text_chars: int = 2_000_000
    # worker   = a separate `python -m app.worker` process claims jobs (docker-compose, make dev)
    # embedded = the same worker loop in a thread of the API process (one-service deploys)
    # inline   = run each job as a request background task (tests)
    job_mode: Literal["worker", "embedded", "inline"] = "worker"
    job_lease_s: float = 120.0
    worker_poll_s: float = 1.0
    cors_origins: str = "http://localhost:5173"

    # --- observability ---
    runlog_path: str = "var/runlog/runs.jsonl"
    phoenix_collector_endpoint: str | None = None  # e.g. http://localhost:6006
    service_name: str = "contract-review-agent"
    log_level: str = "INFO"

    def has_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    def resolved_model_mode(self) -> Literal["openai", "fake"]:
        if self.model_mode == "auto":
            return "openai" if self.has_key() else "fake"
        return self.model_mode


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
