"""Monitoring tests: the /metrics endpoint and the JSON log format."""

import json
import logging

from fastapi.testclient import TestClient

from src.api.main import app
from src.observability import JsonFormatter

client = TestClient(app)


def test_metrics_counts_requests():
    client.get("/health")
    body = client.get("/metrics").text

    assert 'http_requests_total{method="GET",path="/health",status="200"}' in body
    assert 'http_request_duration_seconds_count{method="GET",path="/health"}' in body
    assert "model_loaded" in body


def test_metrics_uses_route_templates():
    client.get("/jobs/not-a-valid-id")
    client.get("/no-such-page")
    body = client.get("/metrics").text

    assert 'path="/jobs/{job_id}",status="422"' in body
    assert 'path="unmatched",status="404"' in body
    assert "not-a-valid-id" not in body and "no-such-page" not in body


def test_request_log_has_latency(caplog):
    with caplog.at_level(logging.INFO, logger="f1-api"):
        client.get("/health")

    record = next(r for r in caplog.records if r.getMessage() == "request")
    entry = json.loads(JsonFormatter().format(record))
    assert entry["path"] == "/health" and entry["status"] == 200
    assert entry["latency_ms"] >= 0
