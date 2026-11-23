"""Worker path on real Postgres: job lease, crash recovery, pgvector search, Postgres
checkpointer, review resume. Skipped without Postgres."""

from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import Engine

from app.api.main import create_app
from app.context import AppContext
from app.jobs import queue
from app.jobs.runner import process_job
from app.llm.factory import Models
from app.llm.fake import FakeChatModel, FakeEmbedder
from app.store.models import Job, utcnow
from tests.fakes import answer, make_settings
from tests.helpers import SAMPLE_CONTRACT

pytestmark = pytest.mark.pg


def script(schema: type[BaseModel], ctx: dict[str, Any], n: int) -> dict[str, Any]:
    c = ctx["clause"]
    return answer(c, ctx["windows"], conf=0.4 if c == "cap_on_liability" else 0.95)


@pytest.fixture
def pg_ctx(pg_engine: Engine, pg_url: str) -> Iterator[AppContext]:
    s = make_settings(database_url=pg_url, job_mode="worker")
    models = Models("fake", FakeChatModel(script), FakeChatModel(), FakeEmbedder(), None)
    c = AppContext.create(s, models=models)
    yield c
    c.close()


def test_worker_claims_runs_and_review_resumes(pg_ctx: AppContext) -> None:
    with TestClient(create_app(pg_ctx)) as client:
        cid = client.post("/contracts", files={"file": ("a.txt", SAMPLE_CONTRACT.encode())}).json()[
            "id"
        ]
        assert client.get(f"/contracts/{cid}").json()["status"] == "queued"

        job = queue.claim_next(pg_ctx.sf, lease_s=60)
        assert job is not None and job.contract_id == cid
        assert queue.claim_next(pg_ctx.sf, lease_s=60) is None  # leased, not claimable
        assert process_job(pg_ctx, job) == "waiting_review"

        d = client.get(f"/contracts/{cid}").json()
        assert d["status"] == "needs_review"
        gl = next(c for c in d["clauses"] if c["clause"] == "governing_law")
        assert gl["normalized_value"] == "New York" and gl["grounded"]

        item = client.get("/review").json()[0]
        assert item["clause"] == "cap_on_liability"
        r = client.post(f"/review/{item['id']}", json={"action": "accept", "reviewer": "ana"})
        assert r.status_code == 200
        d = client.get(f"/contracts/{cid}").json()
        assert d["status"] == "done" and d["job_status"] == "done"


def test_expired_lease_is_reclaimed_and_continues(pg_ctx: AppContext) -> None:
    with TestClient(create_app(pg_ctx)) as client:
        cid = client.post("/contracts", files={"file": ("b.txt", SAMPLE_CONTRACT.encode())}).json()[
            "id"
        ]
    job = queue.claim_next(pg_ctx.sf, lease_s=60)
    assert job is not None
    # simulate a worker crash: the lease runs out while the job is "running"
    with pg_ctx.sf() as s:
        j = s.get(Job, job.id)
        assert j is not None
        j.lease_until = utcnow() - timedelta(seconds=1)
        s.commit()
    again = queue.claim_next(pg_ctx.sf, lease_s=60)
    assert again is not None and again.id == job.id and again.attempts == 2
    assert process_job(pg_ctx, again) == "waiting_review"
    assert again.contract_id == cid
