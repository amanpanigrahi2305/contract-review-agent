"""Load test: concurrent uploads with the fake model (tests the system, not the model).

Each simulated user uploads a unique contract (a nonce defeats the idempotent-upload
shortcut), then polls until processing ends. Besides the HTTP requests, locust records a
synthetic "E2E upload -> processed" request with the full time.
"""

from __future__ import annotations

import time
import uuid

from locust import HttpUser, between, events, task

from tests.helpers import SAMPLE_CONTRACT

E2E_TIMEOUT_S = 180
DONE = {"done", "needs_review", "failed"}


class Uploader(HttpUser):
    wait_time = between(0.2, 1.0)

    @task
    def upload_and_wait(self) -> None:
        body = f"{SAMPLE_CONTRACT}\n\nLoad test reference {uuid.uuid4()}\n".encode()
        t0 = time.perf_counter()
        with self.client.post(
            "/contracts",
            files={"file": ("loadtest.txt", body, "text/plain")},
            name="POST /contracts",
            catch_response=True,
        ) as r:
            if r.status_code != 202:
                r.failure(f"upload returned {r.status_code}")
                return
            cid = r.json()["id"]
        status = "queued"
        error: Exception | None = None
        while status not in DONE:
            if time.perf_counter() - t0 > E2E_TIMEOUT_S:
                error = TimeoutError("not processed in time")
                break
            time.sleep(0.5)
            with self.client.get(
                f"/contracts/{cid}", name="GET /contracts/{id}", catch_response=True
            ) as g:
                if g.status_code != 200:
                    g.failure(f"status {g.status_code}")
                    continue
                status = g.json()["status"]
        if status == "failed":
            error = RuntimeError("processing failed")
        events.request.fire(
            request_type="E2E",
            name="upload -> processed",
            response_time=(time.perf_counter() - t0) * 1000,
            response_length=0,
            exception=error,
            context={},
        )
