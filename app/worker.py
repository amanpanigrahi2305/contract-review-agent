"""Background worker: `python -m app.worker`.

Claims queued jobs (and jobs whose lease expired after a crash) and runs them. A job that
was mid-run continues from its last LangGraph checkpoint in Postgres.

With JOB_MODE=embedded the same loop runs in a thread inside the API process (for hosts
without a separate worker service, such as Render's free tier).
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from types import FrameType

from app.config import get_settings
from app.context import AppContext
from app.jobs import queue
from app.jobs.runner import process_job

log = logging.getLogger("app.worker")


def run_loop(ctx: AppContext, stop: threading.Event) -> None:
    log.info("worker loop started (models=%s)", ctx.models.mode)
    while not stop.is_set():
        try:
            job = queue.claim_next(ctx.sf, ctx.settings.job_lease_s)
        except Exception:
            log.exception("could not claim a job; retrying")
            stop.wait(5)
            continue
        if job is None:
            stop.wait(ctx.settings.worker_poll_s)
            continue
        log.info("job %s: contract %s (attempt %s)", job.id, job.contract_id, job.attempts)
        status = process_job(ctx, job)
        log.info("job %s: %s", job.id, status)


def start_embedded(ctx: AppContext) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    t = threading.Thread(target=run_loop, args=(ctx, stop), name="embedded-worker", daemon=True)
    t.start()
    return t, stop


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    ctx = AppContext.create(settings)
    stop = threading.Event()

    def handle(sig: int, frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)
    try:
        run_loop(ctx, stop)
    finally:
        time.sleep(0)  # let log lines flush
        ctx.close()


if __name__ == "__main__":
    main()
