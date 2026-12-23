"""Worker: takes prediction jobs from RabbitMQ, runs the model and stores the result in Redis.

Run (from the project root):
    python -m src.worker.worker
"""

import json
import logging
import os
import time
from pathlib import Path

import joblib
import pika

from src.messaging import QUEUE_NAME, connection_params
from src.ml.predict import UnknownConstructorError, predict_podium
from src.observability import setup_logging
from src.store import get_redis, save_job, set_cached_prediction

logger = logging.getLogger("f1-worker")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/podium_model.joblib"))


def handle_job(body: bytes) -> dict:
    """Decode and check one job message."""
    job = json.loads(body)
    for key in ("job_id", "constructor_id", "grid", "qpos"):
        if key not in job:
            raise ValueError(f"missing field: {key}")
    return job


def process_job(job: dict, artifact: dict, client) -> None:
    """Run the model for one job. Store the result and cache it for identical requests."""
    try:
        result = predict_podium(artifact, job["constructor_id"], job["grid"], job["qpos"])
    except UnknownConstructorError as exc:
        save_job(client, job["job_id"], {"status": "failed", "error": str(exc)})
        logger.warning("Job %s failed: %s", job["job_id"], exc)
        return
    set_cached_prediction(client, job["constructor_id"], job["grid"], job["qpos"], result)
    save_job(client, job["job_id"], {"status": "done", "cached": False, "result": result})
    logger.info(
        "Job %s done: constructor=%s grid=%s qpos=%s -> p=%.3f",
        job["job_id"],
        job["constructor_id"],
        job["grid"],
        job["qpos"],
        result["podium_probability"],
    )


def make_callback(artifact: dict, client):
    def on_message(channel, method, properties, body) -> None:
        try:
            job = handle_job(body)
        except Exception:
            logger.exception("Invalid job message, dropping it")
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            return
        start = time.perf_counter()
        try:
            process_job(job, artifact, client)
        except Exception:
            logger.exception("Job %s could not be processed", job["job_id"])
            try:
                save_job(client, job["job_id"], {"status": "failed", "error": "processing error"})
            except Exception:
                logger.exception("Could not store the failure for job %s", job["job_id"])
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            return
        channel.basic_ack(delivery_tag=method.delivery_tag)  # confirm only after the result is stored
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("job processed", extra={"job_id": job["job_id"], "latency_ms": latency_ms})

    return on_message


def connect(attempts: int = 10, delay: float = 3.0) -> pika.BlockingConnection:
    """RabbitMQ can need a few seconds after startup, so retry before giving up."""
    for attempt in range(1, attempts + 1):
        try:
            return pika.BlockingConnection(connection_params())
        except pika.exceptions.AMQPConnectionError:
            logger.warning("RabbitMQ not reachable (attempt %d/%d), retrying", attempt, attempts)
            time.sleep(delay)
    raise RuntimeError("Could not connect to RabbitMQ")


def main() -> None:
    setup_logging()
    if not MODEL_PATH.exists():
        logger.error("Model file not found at %s (run: python -m src.ml.train)", MODEL_PATH)
        raise SystemExit(1)
    artifact = joblib.load(MODEL_PATH)
    logger.info("Model loaded from %s", MODEL_PATH)

    connection = connect()
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    channel.basic_qos(prefetch_count=1)  # one job at a time, so work is shared fairly
    channel.basic_consume(queue=QUEUE_NAME, on_message_callback=make_callback(artifact, get_redis()))
    logger.info("Waiting for jobs on queue '%s'", QUEUE_NAME)
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        channel.stop_consuming()
    finally:
        connection.close()


if __name__ == "__main__":
    main()
