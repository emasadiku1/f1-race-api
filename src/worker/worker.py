"""Worker: takes prediction jobs from RabbitMQ.

Run (from the project root):
    python -m src.worker.worker
"""
import json
import logging
import time

import pika

from src.messaging import QUEUE_NAME, connection_params

logger = logging.getLogger("f1-worker")


def handle_job(body: bytes) -> dict:
    """Decode one job message. (The next step runs the model here.)"""
    job = json.loads(body)
    for key in ("job_id", "constructor_id", "grid", "qpos"):
        if key not in job:
            raise ValueError(f"missing field: {key}")
    return job


def on_message(channel, method, properties, body) -> None:
    try:
        job = handle_job(body)
    except Exception:
        logger.exception("Invalid job message, dropping it")
        channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        return
    logger.info("Received job %s: constructor=%s grid=%s qpos=%s",
                job["job_id"], job["constructor_id"], job["grid"], job["qpos"])
    channel.basic_ack(delivery_tag=method.delivery_tag)  # confirm only after the job was handled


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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    connection = connect()
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    channel.basic_qos(prefetch_count=1)  # one job at a time, so work is shared fairly
    channel.basic_consume(queue=QUEUE_NAME, on_message_callback=on_message)
    logger.info("Waiting for jobs on queue '%s'", QUEUE_NAME)
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        channel.stop_consuming()
    finally:
        connection.close()


if __name__ == "__main__":
    main()