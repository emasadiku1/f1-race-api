import pika
import pytest
import redis
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app, state

PAYLOAD = {"constructor_id": 1, "grid": 3}
CACHED = {"podium_probability": 0.8, "podium_predicted": True, "constructor_form": 0.6}


@pytest.fixture
def client(artifact, monkeypatch):
    """API with an in-memory fake of Redis (store) and RabbitMQ (publish)."""
    state["artifact"] = artifact
    saved, published = {}, []
    monkeypatch.setattr(main, "get_redis", lambda: object())
    monkeypatch.setattr(main, "get_cached_prediction", lambda c, cid, g, q: None)
    monkeypatch.setattr(main, "save_job", lambda c, jid, rec: saved.__setitem__(jid, rec))
    monkeypatch.setattr(main, "load_job", lambda c, jid: saved.get(jid))
    monkeypatch.setattr(main, "publish_message", lambda m: published.append(m))
    c = TestClient(app)
    c.saved, c.published = saved, published
    yield c
    state["artifact"] = None


def test_create_job_queued(client):
    r = client.post("/jobs", json=PAYLOAD)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued" and body["cached"] is False
    # the message reached the queue, with qpos defaulting to grid
    assert client.published == [
        {"job_id": body["job_id"], "constructor_id": 1, "grid": 3, "qpos": 3}
    ]
    assert client.saved[body["job_id"]] == {"status": "queued"}


def test_create_job_cache_hit_skips_queue(client, monkeypatch):
    monkeypatch.setattr(main, "get_cached_prediction", lambda c, cid, g, q: CACHED)
    r = client.post("/jobs", json=PAYLOAD)
    assert r.status_code == 200
    assert r.json()["cached"] is True and r.json()["status"] == "done"
    assert client.published == []  # worker never involved


def test_create_job_unknown_constructor_404(client):
    r = client.post("/jobs", json={"constructor_id": 999, "grid": 3})
    assert r.status_code == 404
    assert client.published == []


def test_create_job_invalid_input_422(client):
    assert client.post("/jobs", json={"constructor_id": 1, "grid": 99}).status_code == 422


def test_create_job_model_not_loaded_503(client):
    state["artifact"] = None
    assert client.post("/jobs", json=PAYLOAD).status_code == 503


def test_create_job_redis_down_503(client, monkeypatch):
    def boom():
        raise redis.exceptions.ConnectionError("down")
    monkeypatch.setattr(main, "get_redis", boom)
    assert client.post("/jobs", json=PAYLOAD).status_code == 503


def test_create_job_queue_down_503(client, monkeypatch):
    def boom(_):
        raise pika.exceptions.AMQPConnectionError("down")
    monkeypatch.setattr(main, "publish_message", boom)
    assert client.post("/jobs", json=PAYLOAD).status_code == 503


def test_get_job_roundtrip(client):
    job_id = client.post("/jobs", json=PAYLOAD).json()["job_id"]
    r = client.get(f"/jobs/{job_id}")
    assert r.status_code == 200 and r.json()["status"] == "queued"


def test_get_job_done_returns_result(client):
    client.saved["a" * 32] = {"status": "done", "result": CACHED}
    r = client.get("/jobs/" + "a" * 32)
    assert r.json()["result"]["podium_predicted"] is True


def test_get_job_unknown_404(client):
    assert client.get("/jobs/" + "b" * 32).status_code == 404


def test_get_job_bad_id_422(client):
    assert client.get("/jobs/not-a-valid-id").status_code == 422