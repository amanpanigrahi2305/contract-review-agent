"""Build the models from settings: OpenAI when a key is set (or MODEL_MODE=openai), else fake."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.cost import SpendGuard
from app.llm.base import ChatModel, Embedder
from app.llm.cache import DiskCache
from app.llm.fake import FakeChatModel, FakeEmbedder


@dataclass
class Models:
    mode: str  # "openai" | "fake"
    chat_small: ChatModel
    chat_large: ChatModel
    embedder: Embedder
    spend: SpendGuard | None


def build_models(settings: Settings, *, verify: bool = True) -> Models:
    mode = settings.resolved_model_mode()
    if mode == "fake":
        return Models(
            "fake",
            FakeChatModel(),
            FakeChatModel(name="fake-chat-large"),
            FakeEmbedder(settings.embed_dim),
            None,
        )
    from openai import OpenAI

    from app.llm.openai_client import OpenAIChat, OpenAIEmbedder, check_models_available

    if settings.openai_api_key is None or not settings.has_key():
        raise RuntimeError("MODEL_MODE=openai needs OPENAI_API_KEY")
    client = OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.openai_timeout_s,
        max_retries=0,  # our backoff wrapper retries
    )
    wanted = (settings.chat_model_small, settings.chat_model_large, settings.embed_model)
    if verify:
        check_models_available(client, wanted)
    spend = SpendGuard(settings.spend_ledger_path, settings.spend_limit_usd)
    cache = DiskCache(settings.llm_cache_dir) if settings.llm_cache else None
    return Models(
        "openai",
        OpenAIChat(settings.chat_model_small, settings, client, spend, cache),
        OpenAIChat(settings.chat_model_large, settings, client, spend, cache),
        OpenAIEmbedder(
            settings.embed_model, settings, client, spend, cache, dim=settings.embed_dim
        ),
        spend,
    )
