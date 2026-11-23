"""Background worker: `python -m app.worker`.

Claims queued jobs (and jobs whose lease expired after a crash) and runs them. A job that
was mid-run continues from its last LangGraph checkpoint in Postgres.
"""

from __future__ import annotations

import logging
import signal
import time
from types import FrameType

from app.config import get_settings
from app.context import AppContext
from app.jobs import queue
from app.jobs.runner import process_job

log = logging.getLogger("app.worker")
_stop = False


def _handle(sig: int, frame: FrameType | None) -> None:
    global _stop
    _stop = True


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    ctx = AppContext.create(settings)
    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    log.info("worker started (models=%s)", ctx.models.mode)
    try:
        while not _stop:
            job = queue.claim_next(ctx.sf, settings.job_lease_s)
            if job is None:
                time.sleep(settings.worker_poll_s)
                continue
            log.info("job %s: contract %s (attempt %s)", job.id, job.contract_id, job.attempts)
            status = process_job(ctx, job)
            log.info("job %s: %s", job.id, status)
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
