"""FastAPI app.

POST /contracts          upload a PDF/TXT (idempotent by SHA-256); processing runs in the
                         background (worker process, or in-process with JOB_MODE=inline)
GET  /contracts          list, with status
GET  /contracts/{id}     the 10 clauses with citations
GET  /contracts/{id}/text  full text and page map (for highlighting)
GET  /review             pending low-confidence items
POST /review/{id}        accept / edit / reject (resumes the graph)
GET  /export.csv         all results as CSV (optional ?contract_id=)
GET  /health             checks the DB
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.schemas import (
    ClauseOut,
    ContractDetail,
    ContractSummary,
    ContractText,
    Health,
    ReviewDecisionIn,
    ReviewItemOut,
    UploadOut,
)
from app.config import Settings, get_settings
from app.context import AppContext
from app.graph.answer import EditError
from app.ingest.text import IngestError, extract_document
from app.jobs import queue
from app.jobs.runner import ReviewError, decide, run_job_by_id
from app.store.db import ping
from app.store.models import ClauseResultRow, Contract, ReviewItem
from app.store.repo import row_to_answer

log = logging.getLogger(__name__)
UI_DIST = Path(__file__).resolve().parents[2] / "ui" / "dist"
CSV_FIELDS = [
    "contract_id",
    "filename",
    "clause",
    "label",
    "present",
    "normalized_value",
    "quote",
    "start_char",
    "end_char",
    "page",
    "confidence",
    "confidence_level",
    "status",
    "reviewer",
    "reviewed_at",
]


def _safe_filename(name: str | None) -> str:
    base = (name or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip() or "upload"
    return base[:255]


def _csv_cell(v: object) -> str:
    """Neutralize spreadsheet formulas (CSV injection) in exported text."""
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def get_session(c: Annotated[AppContext, Depends(get_ctx)]) -> Iterator[Session]:
    with c.sf() as s:
        yield s


# module level, so FastAPI can resolve the string annotations (from __future__ import)
Ctx = Annotated[AppContext, Depends(get_ctx)]
Db = Annotated[Session, Depends(get_session)]


def create_app(ctx: AppContext | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ctx = ctx or AppContext.create(settings or get_settings())
        embedded = None
        if app.state.ctx.settings.job_mode == "embedded":
            from app.worker import start_embedded

            embedded = start_embedded(app.state.ctx)
        yield
        if embedded is not None:
            thread, stop = embedded
            stop.set()
            thread.join(timeout=10)
        if ctx is None:
            app.state.ctx.close()

    app = FastAPI(title="Contract Review Agent", version="0.1.0", lifespan=lifespan)
    st = settings or (ctx.settings if ctx else get_settings())
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in st.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def summary(s: Session, c: Contract) -> dict[str, Any]:
        pending = s.scalar(
            select(func.count()).where(
                ReviewItem.contract_id == c.id, ReviewItem.status == "pending"
            )
        )
        return {
            "id": c.id,
            "filename": c.filename,
            "source_type": c.source_type,
            "status": c.status,
            "n_pages": c.n_pages,
            "created_at": c.created_at,
            "pending_reviews": pending or 0,
            "cost_usd": c.cost_usd,
            "latency_ms": c.latency_ms,
            "stop_reason": c.stop_reason,
            "error": c.error,
        }

    @app.get("/health", response_model=Health)
    def health(c: Ctx) -> JSONResponse:
        ok = ping(c.engine)
        body = Health(
            status="ok" if ok else "degraded", db="ok" if ok else "down", model_mode=c.models.mode
        )
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.post("/contracts", response_model=UploadOut, status_code=202)
    async def upload(
        c: Ctx,
        background: BackgroundTasks,
        file: Annotated[UploadFile, File()],
    ) -> JSONResponse:
        limit = int(c.settings.max_upload_mb * 1024 * 1024)
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File too large (limit {c.settings.max_upload_mb:g} MB).")
        if not data:
            raise HTTPException(422, "The file is empty.")
        filename = _safe_filename(file.filename)
        digest = hashlib.sha256(data).hexdigest()
        with c.sf() as s:
            existing = s.scalars(select(Contract).where(Contract.sha256 == digest)).first()
            if existing is not None:
                return JSONResponse(
                    UploadOut(**summary(s, existing), duplicate=True).model_dump(mode="json"), 200
                )
        try:
            doc = extract_document(data, filename)
        except IngestError as e:
            code = 415 if "Unsupported" in str(e) or "not a PDF" in str(e) else 422
            raise HTTPException(code, str(e)) from e
        if len(doc.text) > c.settings.max_text_chars:
            raise HTTPException(413, "The document has too much text for one contract.")
        with c.sf() as s:
            contract = Contract(
                sha256=digest,
                filename=filename,
                source_type=doc.source_type,
                size_bytes=len(data),
                text=doc.text,
                page_map=doc.page_map(),
                n_pages=len(doc.pages),
                status="queued",
            )
            s.add(contract)
            try:
                s.flush()
            except IntegrityError:  # same file uploaded concurrently
                s.rollback()
                existing = s.scalars(select(Contract).where(Contract.sha256 == digest)).one()
                return JSONResponse(
                    UploadOut(**summary(s, existing), duplicate=True).model_dump(mode="json"), 200
                )
            job = queue.enqueue(s, contract.id)
            s.commit()
            out = UploadOut(**summary(s, contract), duplicate=False)
            job_id = job.id
        if c.settings.job_mode == "inline":
            background.add_task(run_job_by_id, c, job_id)
        return JSONResponse(out.model_dump(mode="json"), status_code=202)

    @app.get("/contracts", response_model=list[ContractSummary])
    def list_contracts(
        db: Db, limit: Annotated[int, Query(ge=1, le=500)] = 100
    ) -> list[dict[str, Any]]:
        rows = db.scalars(select(Contract).order_by(Contract.created_at.desc()).limit(limit)).all()
        return [summary(db, r) for r in rows]

    def _clauses(db: Session, contract_id: str) -> list[ClauseOut]:
        items = {
            i.clause: i.id
            for i in db.scalars(
                select(ReviewItem).where(
                    ReviewItem.contract_id == contract_id, ReviewItem.status == "pending"
                )
            )
        }
        rows = db.scalars(
            select(ClauseResultRow).where(ClauseResultRow.contract_id == contract_id)
        ).all()
        from app.clauses import CLAUSE_KEYS

        order = {k: i for i, k in enumerate(CLAUSE_KEYS)}
        out = [ClauseOut(**row_to_answer(r), review_item_id=items.get(r.clause)) for r in rows]
        return sorted(out, key=lambda x: order.get(x.clause, 99))

    @app.get("/contracts/{contract_id}", response_model=ContractDetail)
    def get_contract(contract_id: str, db: Db) -> ContractDetail:
        c = db.get(Contract, contract_id)
        if c is None:
            raise HTTPException(404, "Contract not found.")
        job = queue.latest_job(db, contract_id)
        return ContractDetail(
            **summary(db, c),
            job_status=job.status if job else None,
            model_calls=c.model_calls,
            clauses=_clauses(db, contract_id),
        )

    @app.get("/contracts/{contract_id}/text", response_model=ContractText)
    def get_text(contract_id: str, db: Db) -> ContractText:
        c = db.get(Contract, contract_id)
        if c is None:
            raise HTTPException(404, "Contract not found.")
        return ContractText(id=c.id, text=c.text, page_map=c.page_map)

    @app.get("/review", response_model=list[ReviewItemOut])
    def review_queue(db: Db) -> list[ReviewItemOut]:
        items = db.scalars(
            select(ReviewItem).where(ReviewItem.status == "pending").order_by(ReviewItem.created_at)
        ).all()
        out: list[ReviewItemOut] = []
        for i in items:
            row = db.scalars(
                select(ClauseResultRow).where(
                    ClauseResultRow.contract_id == i.contract_id, ClauseResultRow.clause == i.clause
                )
            ).first()
            c = db.get(Contract, i.contract_id)
            if row is None or c is None:
                continue
            ctx_text = ctx_start = None
            if row.start_char is not None and row.end_char is not None:
                ctx_start = max(0, row.start_char - 400)
                ctx_text = c.text[ctx_start : row.end_char + 400]
            out.append(
                ReviewItemOut(
                    id=i.id,
                    contract_id=i.contract_id,
                    filename=c.filename,
                    clause=i.clause,
                    label=row.label,
                    reasons=i.reasons,
                    created_at=i.created_at,
                    answer=ClauseOut(**row_to_answer(row), review_item_id=i.id),
                    context=ctx_text,
                    context_start=ctx_start,
                )
            )
        return out

    @app.post("/review/{item_id}", response_model=ClauseOut)
    def post_review(item_id: int, body: ReviewDecisionIn, c: Ctx) -> ClauseOut:
        try:
            after = decide(c, item_id, body.model_dump())
        except ReviewError as e:
            raise HTTPException(e.status_code, str(e)) from e
        except EditError as e:
            raise HTTPException(422, str(e)) from e
        keys = ClauseOut.model_fields.keys()
        return ClauseOut.model_validate({k: after.get(k) for k in keys if k != "review_item_id"})

    @app.get("/export.csv")
    def export_csv(db: Db, contract_id: str | None = None) -> StreamingResponse:
        q = select(ClauseResultRow, Contract).join(
            Contract, Contract.id == ClauseResultRow.contract_id
        )
        if contract_id:
            q = q.where(ClauseResultRow.contract_id == contract_id)
        rows = db.execute(q.order_by(Contract.created_at, ClauseResultRow.id)).all()
        decided = {
            (i.contract_id, i.clause): i
            for i in db.scalars(select(ReviewItem).where(ReviewItem.status != "pending"))
        }
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r, c in rows:
            item = decided.get((r.contract_id, r.clause))
            cite = bool(r.present)  # no citation for "not present" (even with a candidate)
            w.writerow(
                {
                    "contract_id": r.contract_id,
                    "filename": _csv_cell(c.filename),
                    "clause": r.clause,
                    "label": r.label,
                    "present": "" if r.present is None else ("yes" if r.present else "no"),
                    "normalized_value": _csv_cell(r.normalized_value),
                    "quote": _csv_cell(r.quote) if cite else "",
                    "start_char": r.start_char if cite else None,
                    "end_char": r.end_char if cite else None,
                    "page": r.page if cite else None,
                    "confidence": None if r.confidence is None else round(r.confidence, 3),
                    "confidence_level": r.confidence_level,
                    "status": r.status,
                    "reviewer": _csv_cell(item.decided_by) if item else "",
                    "reviewed_at": item.decided_at.isoformat() if item and item.decided_at else "",
                }
            )
        name = f"contract-{contract_id}.csv" if contract_id else "contracts.csv"
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    if UI_DIST.is_dir():
        app.mount("/", StaticFiles(directory=UI_DIST, html=True), name="ui")
    return app


app = create_app()
