"""Integration test: API -> RabbitMQ -> worker -> Redis, with real services.

Needs Redis on localhost:6379, RabbitMQ on localhost:5672 and the committed model.
Skipped unless RUN_INTEGRATION=1 is set, so the normal test run needs no services.
Written with help from Claude (Anthropic).
"""

import os
import subprocess
import sys
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from src import messaging
from src.api.main import app
from src.store import cache_key, get_redis

pytestmark = pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run")

PAYLOAD = {"constructor_id": 131, "grid": 1, "qualifying_position": 1}
CACHE_KEY = cache_key(131, 1, 1)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """The API plus a real worker process, both on a queue used only by this run."""
    queue = f"predictions-test-{uuid.uuid4().hex[:8]}"
    log_path = tmp_path_factory.mktemp("worker") / "worker.log"
    with pytest.MonkeyPatch.context() as patch, open(log_path, "w") as log:
        patch.setattr(messaging, "QUEUE_NAME", queue)
        worker = subprocess.Popen(
            [sys.executable, "-m", "src.worker.worker"],
            env={**os.environ, "QUEUE_NAME": queue},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with TestClient(app) as api:
                yield api
        finally:
            worker.terminate()
            worker.wait(timeout=10)
            print(log_path.read_text())  # shown by pytest when a test fails
            with messaging.pika.BlockingConnection(messaging.connection_params()) as connection:
                connection.channel().queue_delete(queue=queue)


@pytest.fixture(autouse=True)
def empty_cache():
    """Start every test without a cached prediction for the test input."""
    get_redis().delete(CACHE_KEY)


def wait_for_result(api, job_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = api.get(f"/jobs/{job_id}").json()
        if job["status"] != "queued":
            return job
        time.sleep(0.2)
    pytest.fail(f"job {job_id} was still queued after {timeout} seconds")


def test_job_goes_through_queue_and_worker(client):
    created = client.post("/jobs", json=PAYLOAD)
    assert created.status_code == 202

    job = wait_for_result(client, created.json()["job_id"])

    assert job["status"] == "done"
    assert job["cached"] is False
    # The worker must give the same answer as the direct endpoint.
    assert job["result"] == client.post("/predict-podium", json=PAYLOAD).json()


def test_identical_request_is_answered_from_cache(client):
    first = client.post("/jobs", json=PAYLOAD)
    first_job = wait_for_result(client, first.json()["job_id"])

    second = client.post("/jobs", json=PAYLOAD)

    assert second.status_code == 200
    assert second.json()["cached"] is True
    second_job = client.get(f"/jobs/{second.json()['job_id']}").json()
    assert second_job["result"] == first_job["result"]
