"""Run one contract job through the graph, and apply reviewer decisions."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from app.context import AppContext
from app.graph.answer import apply_decision
from app.graph.runner import continue_run, has_checkpoint, resume_with_decision, start_run
from app.jobs import queue
from app.store.models import ClauseResultRow, Contract, Correction, Job, ReviewItem, utcnow
from app.store.repo import row_to_answer, upsert_answers

log = logging.getLogger(__name__)

ACTION_STATUS = {"accept": "accepted", "edit": "edited", "reject": "rejected"}


def _set_contract(ctx: AppContext, contract_id: str, **fields: Any) -> None:
    with ctx.sf() as s:
        c = s.get(Contract, contract_id)
        if c is not None:
            for k, v in fields.items():
                setattr(c, k, v)
            s.commit()


def process_job(ctx: AppContext, job: Job) -> str:
    """Run (or continue after a restart) a contract's graph. Returns the job status."""
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(ctx.settings.job_lease_s / 3):
            queue.renew_lease(ctx.sf, job.id, ctx.settings.job_lease_s)

    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    cid = job.contract_id
    try:
        _set_contract(ctx, cid, status="processing", error=None)
        if has_checkpoint(ctx.graph, job.thread_id):
            log.info("continuing job %s from checkpoint", job.id)
            out = continue_run(ctx.graph, job.thread_id)
        else:
            out = start_run(ctx.graph, cid, job.run_id, job.thread_id)
        budget = ctx.deps.budget(job.run_id)
        chat_cost = sum(float(a.get("cost_usd") or 0) for a in out.answers)
        _set_contract(
            ctx,
            cid,
            cost_usd=round(chat_cost + ctx.source.embed_cost.get(cid, 0.0), 6),
            model_calls=budget.calls,
            latency_ms=round(out.latency_ms, 1),
        )
        status = "waiting_review" if out.waiting_review else "done"
        queue.finish(ctx.sf, job.id, status)
        return status
    except Exception as e:
        log.exception("job %s failed", job.id)
        _set_contract(ctx, cid, status="failed", error=f"Processing failed ({type(e).__name__}).")
        queue.finish(ctx.sf, job.id, "failed", error=f"{type(e).__name__}: {e}"[:500])
        return "failed"
    finally:
        stop.set()


def run_job_by_id(ctx: AppContext, job_id: int) -> str:
    """Inline mode (no worker): claim this job and run it in-process."""
    with ctx.sf() as s:
        job = s.get(Job, job_id)
        if job is None or job.status not in ("queued",):
            return job.status if job else "missing"
        job.status = "running"
        job.attempts += 1
        job.started_at = utcnow()
        s.commit()
        s.refresh(job)
        s.expunge(job)
    return process_job(ctx, job)


class ReviewError(ValueError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def decide(ctx: AppContext, item_id: int, decision_in: dict[str, Any]) -> dict[str, Any]:
    """Save a reviewer decision (with who and when), then resume the graph."""
    with ctx.sf() as s:
        item = s.get(ReviewItem, item_id)
        if item is None:
            raise ReviewError(404, "Review item not found.")
        cid, clause = item.contract_id, item.clause
    with ctx.contract_lock(cid):
        with ctx.sf() as s:
            item = s.get(ReviewItem, item_id)
            assert item is not None
            if item.status != "pending":
                raise ReviewError(409, f"This item was already {item.status}.")
            row = s.scalars(
                select(ClauseResultRow).where(
                    ClauseResultRow.contract_id == cid, ClauseResultRow.clause == clause
                )
            ).one()
            before = row_to_answer(row)
            if before["status"] == "missing" and decision_in["action"] == "accept":
                raise ReviewError(
                    422, "This clause was not processed. Edit it (add the quote) or reject it."
                )
            now = datetime.now(UTC)
            decision = {**decision_in, "clause": clause, "at": now.isoformat()}
            after = apply_decision(
                before, decision, ctx.deps.checker(cid), lambda o: ctx.source.page_at(cid, o)
            )
            upsert_answers(s, cid, row.run_id, [after])
            item.status = ACTION_STATUS[decision["action"]]
            item.decided_at = now
            item.decided_by = decision["reviewer"]
            s.add(
                Correction(
                    review_item_id=item.id,
                    contract_id=cid,
                    clause=clause,
                    reviewer=decision["reviewer"],
                    action=decision["action"],
                    before=before,
                    after={k: after.get(k) for k in before},
                )
            )
            job = queue.latest_job(s, cid)
            s.commit()
        if job is not None and job.status == "waiting_review":
            out = resume_with_decision(ctx.graph, job.thread_id, decision)
            if not out.waiting_review:
                queue.finish(ctx.sf, job.id, "done")
        elif job is not None:
            log.warning("job %s is %s; decision saved but graph not resumed", job.id, job.status)
    return after
