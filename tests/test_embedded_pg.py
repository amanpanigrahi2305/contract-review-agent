"""JOB_MODE=embedded: the API process runs the worker loop itself (Postgres only)."""

import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import Engine

from app.api.main import create_app
from app.context import AppContext
from app.llm.factory import Models
from app.llm.fake import FakeChatModel, FakeEmbedder
from tests.fakes import answer, make_settings
from tests.helpers import SAMPLE_CONTRACT

pytestmark = pytest.mark.pg


def script(schema: type[BaseModel], ctx: dict[str, Any], n: int) -> dict[str, Any]:
    return answer(ctx["clause"], ctx["windows"])


def test_embedded_worker_processes_uploads(pg_engine: Engine, pg_url: str) -> None:
    s = make_settings(database_url=pg_url, job_mode="embedded", worker_poll_s=0.1)
    ctx = AppContext.create(
        s, models=Models("fake", FakeChatModel(script), FakeChatModel(), FakeEmbedder(), None)
    )
    try:
        with TestClient(create_app(ctx)) as client:
            cid = client.post(
                "/contracts", files={"file": ("e.txt", SAMPLE_CONTRACT.encode())}
            ).json()["id"]
            status = "queued"
            for _ in range(100):
                status = client.get(f"/contracts/{cid}").json()["status"]
                if status in ("done", "needs_review", "failed"):
                    break
                time.sleep(0.1)
            assert status == "done"
    finally:
        ctx.close()
