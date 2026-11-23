"""DB job table: enqueue, claim with a lease, finish.

Workers claim with `FOR UPDATE SKIP LOCKED`, so several can run. A job whose lease expired
(worker crashed) is claimed again and continues from its last LangGraph checkpoint.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, sessionmaker

from app.store.models import Job, utcnow


def _aware(d: datetime | None) -> datetime | None:
    if d is not None and d.tzinfo is None:  # SQLite returns naive datetimes
        return d.replace(tzinfo=UTC)
    return d


def enqueue(s: Session, contract_id: str) -> Job:
    job = Job(contract_id=contract_id, status="queued")
    s.add(job)
    s.flush()
    return job


def claim_next(sf: sessionmaker[Session], lease_s: float) -> Job | None:
    now = utcnow()
    with sf() as s, s.begin():
        q = (
            select(Job)
            .where(
                or_(
                    Job.status == "queued",
                    and_(Job.status == "running", Job.lease_until < now),
                )
            )
            .order_by(Job.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = s.scalars(q).first()
        if job is None:
            return None
        job.status = "running"
        job.attempts += 1
        job.lease_until = now + timedelta(seconds=lease_s)
        job.started_at = _aware(job.started_at) or now
        s.flush()
        s.expunge(job)
        return job


def renew_lease(sf: sessionmaker[Session], job_id: int, lease_s: float) -> None:
    with sf() as s, s.begin():
        job = s.get(Job, job_id)
        if job is not None and job.status == "running":
            job.lease_until = utcnow() + timedelta(seconds=lease_s)


def finish(sf: sessionmaker[Session], job_id: int, status: str, error: str | None = None) -> None:
    with sf() as s, s.begin():
        job = s.get(Job, job_id)
        if job is None:
            return
        job.status = status
        job.error = error
        job.lease_until = None
        if status in ("done", "failed"):
            job.finished_at = utcnow()


def latest_job(s: Session, contract_id: str) -> Job | None:
    return s.scalars(
        select(Job).where(Job.contract_id == contract_id).order_by(Job.id.desc()).limit(1)
    ).first()
