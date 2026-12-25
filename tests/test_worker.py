"""Worker tests: job decoding, processing, ack/nack and startup. No RabbitMQ or Redis needed."""

import json
from unittest.mock import MagicMock

import joblib
import pika
import pytest

from src.store import cache_key, job_key
from src.worker import worker

JOB = {"job_id": "abc", "constructor_id": 1, "grid": 3, "qpos": 2}


class FakeRedis(dict):
    def set(self, key, value, ex=None):
        self[key] = value


def deliver(artifact, client, body):
    channel = MagicMock()
    worker.make_callback(artifact, client)(channel, MagicMock(delivery_tag=7), None, body)
    return channel


def test_handle_job_decodes_message():
    assert worker.handle_job(json.dumps(JOB).encode()) == JOB


@pytest.mark.parametrize("field", list(JOB))
def test_handle_job_rejects_missing_field(field):
    body = json.dumps({k: v for k, v in JOB.items() if k != field})
    with pytest.raises(ValueError, match=field):
        worker.handle_job(body.encode())


def test_success_stores_result_and_cache_then_acks(artifact):
    client = FakeRedis()
    channel = deliver(artifact, client, json.dumps(JOB).encode())

    record = json.loads(client[job_key("abc")])
    assert record["status"] == "done" and record["cached"] is False
    assert record["result"]["podium_probability"] == 0.8
    assert json.loads(client[cache_key(1, 3, 2)]) == record["result"]
    channel.basic_ack.assert_called_once_with(delivery_tag=7)
    channel.basic_nack.assert_not_called()


def test_unknown_constructor_is_recorded_as_failed_and_acked(artifact):
    client = FakeRedis()
    channel = deliver(artifact, client, json.dumps({**JOB, "constructor_id": 999}).encode())

    assert json.loads(client[job_key("abc")])["status"] == "failed"
    assert list(client) == [job_key("abc")]  # nothing cached
    channel.basic_ack.assert_called_once_with(delivery_tag=7)


@pytest.mark.parametrize("body", [b"not json", b'{"job_id": "abc"}'])
def test_invalid_message_is_dropped(artifact, body):
    client = FakeRedis()
    channel = deliver(artifact, client, body)

    assert client == {}
    channel.basic_nack.assert_called_once_with(delivery_tag=7, requeue=False)
    channel.basic_ack.assert_not_called()


def test_model_error_marks_job_failed_and_nacks(artifact):
    artifact["model"] = MagicMock(predict_proba=MagicMock(side_effect=RuntimeError("boom")))
    client = FakeRedis()
    channel = deliver(artifact, client, json.dumps(JOB).encode())

    assert json.loads(client[job_key("abc")]) == {"status": "failed", "error": "processing error"}
    channel.basic_nack.assert_called_once_with(delivery_tag=7, requeue=False)
    channel.basic_ack.assert_not_called()


def test_redis_down_still_nacks(artifact):
    client = MagicMock(set=MagicMock(side_effect=ConnectionError("down")))
    channel = deliver(artifact, client, json.dumps(JOB).encode())

    channel.basic_nack.assert_called_once_with(delivery_tag=7, requeue=False)
    channel.basic_ack.assert_not_called()


def test_connect_retries_until_rabbitmq_is_up(monkeypatch):
    connection = object()
    attempts = MagicMock(side_effect=[pika.exceptions.AMQPConnectionError(), connection])
    monkeypatch.setattr(worker.pika, "BlockingConnection", attempts)

    assert worker.connect(delay=0) is connection
    assert attempts.call_count == 2


def test_connect_gives_up(monkeypatch):
    attempts = MagicMock(side_effect=pika.exceptions.AMQPConnectionError())
    monkeypatch.setattr(worker.pika, "BlockingConnection", attempts)

    with pytest.raises(RuntimeError):
        worker.connect(attempts=3, delay=0)
    assert attempts.call_count == 3


def test_main_exits_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "MODEL_PATH", tmp_path / "missing.joblib")
    with pytest.raises(SystemExit):
        worker.main()


@pytest.mark.parametrize("stop", [None, KeyboardInterrupt])
def test_main_consumes_and_closes_connection(monkeypatch, tmp_path, artifact, stop):
    path = tmp_path / "model.joblib"
    joblib.dump({"features": artifact["features"]}, path)
    connection = MagicMock()
    channel = connection.channel.return_value
    channel.start_consuming.side_effect = stop
    monkeypatch.setattr(worker, "MODEL_PATH", path)
    monkeypatch.setattr(worker, "connect", lambda: connection)
    monkeypatch.setattr(worker, "get_redis", FakeRedis)

    worker.main()

    channel.queue_declare.assert_called_once_with(queue=worker.QUEUE_NAME, durable=True)
    channel.basic_qos.assert_called_once_with(prefetch_count=1)
    channel.basic_consume.assert_called_once()
    connection.close.assert_called_once()
