"""API endpoints, background jobs, idempotent upload, review flow and CSV export.

SQLite + in-process jobs + the scripted fake model: no Docker, no tokens.
"""

import csv
import io
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import func, select

from app.api.main import create_app
from app.context import AppContext
from app.llm.factory import Models
from app.llm.fake import FakeChatModel, FakeEmbedder
from app.store.models import Correction, Job
from tests.fakes import answer, make_settings
from tests.helpers import SAMPLE_CONTRACT, make_pdf

LOW_CONF = {"exclusivity", "renewal_term"}


def script(schema: type[BaseModel], ctx: dict[str, Any], n: int) -> dict[str, Any]:
    c = ctx["clause"]
    return answer(c, ctx["windows"], conf=0.4 if c in LOW_CONF else 0.95)


@pytest.fixture
def ctx() -> Iterator[AppContext]:
    s = make_settings(job_mode="inline", max_upload_mb=0.05)
    models = Models("fake", FakeChatModel(script), FakeChatModel(), FakeEmbedder(), None)
    c = AppContext.create(s, models=models)
    yield c
    c.close()


@pytest.fixture
def client(ctx: AppContext) -> Iterator[TestClient]:
    with TestClient(create_app(ctx)) as tc:
        yield tc


def upload(client: TestClient, data: bytes, name: str = "msa.txt") -> Any:
    return client.post("/contracts", files={"file": (name, data, "application/octet-stream")})


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "db": "ok", "model_mode": "fake"}


def test_upload_processes_in_background_and_cites_text(client: TestClient) -> None:
    r = upload(client, SAMPLE_CONTRACT.encode())
    assert r.status_code == 202
    cid = r.json()["id"]
    d = client.get(f"/contracts/{cid}").json()
    assert d["status"] == "needs_review"  # two low-confidence clauses
    assert d["job_status"] == "waiting_review"
    assert len(d["clauses"]) == 10
    text = client.get(f"/contracts/{cid}/text").json()["text"]
    gl = next(c for c in d["clauses"] if c["clause"] == "governing_law")
    assert gl["present"] and gl["normalized_value"] == "New York" and gl["page"] == 1
    assert text[gl["start_char"] : gl["end_char"]] == gl["quote"]
    listed = client.get("/contracts").json()
    assert listed[0]["id"] == cid and listed[0]["pending_reviews"] == 2


def test_idempotent_upload(client: TestClient, ctx: AppContext) -> None:
    first = upload(client, SAMPLE_CONTRACT.encode(), "a.txt").json()
    second = upload(client, SAMPLE_CONTRACT.encode(), "copy-of-a.txt")
    assert second.status_code == 200
    assert second.json()["id"] == first["id"] and second.json()["duplicate"] is True
    with ctx.sf() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 1  # processed once


@pytest.mark.parametrize(
    ("data", "name", "code", "msg"),
    [
        (b"%PDF-1.4 this is not really a pdf", "x.pdf", 422, "Could not read this PDF"),
        (b"plain text pretending", "x.pdf", 415, "not a PDF"),
        (b"MZ\x90\x00binary", "x.exe", 415, "Unsupported file type"),
        (b"", "x.txt", 422, "empty"),
        (b"a" * 60_000, "big.txt", 413, "too large"),
    ],
)
def test_upload_errors_are_clear(
    client: TestClient, data: bytes, name: str, code: int, msg: str
) -> None:
    r = upload(client, data, name)
    assert r.status_code == code
    assert msg in r.json()["detail"]


def test_scanned_pdf_has_clear_error(client: TestClient) -> None:
    r = upload(client, make_pdf(["", ""]), "scan.pdf")
    assert r.status_code == 422 and "OCR" in r.json()["detail"]


def test_pdf_upload_has_page_citations(client: TestClient) -> None:
    pages = [
        SAMPLE_CONTRACT[: SAMPLE_CONTRACT.index("3. ASSIGNMENT")],
        SAMPLE_CONTRACT[SAMPLE_CONTRACT.index("3. ASSIGNMENT") :],
    ]
    r = upload(client, make_pdf(pages), "msa.pdf")
    assert r.status_code == 202
    d = client.get(f"/contracts/{r.json()['id']}").json()
    pages_by_clause = {c["clause"]: c["page"] for c in d["clauses"] if c["present"]}
    assert pages_by_clause["governing_law"] == 2
    assert pages_by_clause["termination_for_convenience"] == 1


def test_review_queue_accept_edit_reject_and_audit(client: TestClient, ctx: AppContext) -> None:
    cid = upload(client, SAMPLE_CONTRACT.encode()).json()["id"]
    queue = client.get("/review").json()
    assert {i["clause"] for i in queue} == LOW_CONF
    by = {i["clause"]: i for i in queue}
    assert "low_model_confidence" in by["renewal_term"]["reasons"]
    assert by["renewal_term"]["context"] and "renew" in by["renewal_term"]["context"]

    bad = client.post(
        f"/review/{by['renewal_term']['id']}",
        json={"action": "edit", "reviewer": "ana", "quote": "words not in the contract at all"},
    )
    assert bad.status_code == 422

    r = client.post(
        f"/review/{by['renewal_term']['id']}",
        json={"action": "edit", "reviewer": "ana", "normalized_value": "P2Y"},
    )
    assert r.status_code == 200 and r.json()["status"] == "reviewed"
    assert r.json()["normalized_value"] == "P2Y"
    assert client.get(f"/contracts/{cid}").json()["status"] == "needs_review"  # one left

    r = client.post(
        f"/review/{by['exclusivity']['id']}", json={"action": "reject", "reviewer": "bo"}
    )
    assert r.status_code == 200
    d = client.get(f"/contracts/{cid}").json()
    assert d["status"] == "done" and d["job_status"] == "done"
    rt = next(c for c in d["clauses"] if c["clause"] == "renewal_term")
    assert rt["normalized_value"] == "P2Y" and rt["status"] == "reviewed"  # graph kept the edit
    assert client.get("/review").json() == []

    again = client.post(
        f"/review/{by['exclusivity']['id']}", json={"action": "accept", "reviewer": "bo"}
    )
    assert again.status_code == 409
    with ctx.sf() as s:
        corr = s.scalars(select(Correction).order_by(Correction.id)).all()
    assert [(c.clause, c.reviewer, c.action) for c in corr] == [
        ("renewal_term", "ana", "edit"),
        ("exclusivity", "bo", "reject"),
    ]
    assert corr[0].created_at is not None and corr[0].before["normalized_value"] == "P1Y"


def test_review_validation(client: TestClient) -> None:
    assert client.post("/review/999", json={"action": "accept", "reviewer": "x"}).status_code == 404
    assert client.post("/review/1", json={"action": "maybe", "reviewer": "x"}).status_code == 422
    assert client.post("/review/1", json={"action": "accept", "reviewer": ""}).status_code == 422


def test_export_csv(client: TestClient) -> None:
    cid = upload(client, SAMPLE_CONTRACT.encode(), "=HYPERLINK(evil).txt").json()["id"]
    r = client.get("/export.csv", params={"contract_id": cid})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = list(csv.reader(io.StringIO(r.text)))
    assert lines[0][:7] == [
        "contract_id",
        "filename",
        "clause",
        "label",
        "present",
        "normalized_value",
        "quote",
    ]
    assert len(lines) == 11
    assert "'=HYPERLINK(evil).txt" in r.text  # CSV formula injection neutralized
    assert "New York" in r.text
    all_rows = list(csv.reader(io.StringIO(client.get("/export.csv").text)))
    assert len(all_rows) == 11


def test_unknown_contract_404(client: TestClient) -> None:
    assert client.get("/contracts/nope").status_code == 404
    assert client.get("/contracts/nope/text").status_code == 404
