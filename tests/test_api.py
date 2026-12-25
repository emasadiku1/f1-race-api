import pytest
from fastapi.testclient import TestClient

from src.api.main import app, state


@pytest.fixture
def client(artifact):
    state["artifact"] = artifact  # no lifespan, no real model file
    yield TestClient(app)
    state["artifact"] = None


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict-podium", json={"constructor_id": 1, "grid": 3})
    assert r.status_code == 200
    assert r.json()["podium_predicted"] is True


def test_predict_unknown_constructor_404(client):
    r = client.post("/predict-podium", json={"constructor_id": 999, "grid": 3})
    assert r.status_code == 404


def test_predict_invalid_input_422(client):
    r = client.post("/predict-podium", json={"constructor_id": 1, "grid": 99})
    assert r.status_code == 422


def test_predict_model_not_loaded_503(client):
    state["artifact"] = None
    r = client.post("/predict-podium", json={"constructor_id": 1, "grid": 3})
    assert r.status_code == 503
