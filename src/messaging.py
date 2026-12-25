"""Shared RabbitMQ settings and helpers for the API and the worker."""

import json
import os

import pika

QUEUE_NAME = os.getenv("QUEUE_NAME", "predictions")


def connection_params() -> pika.ConnectionParameters:
    """Connection settings, read from the environment (set in docker-compose.yml)."""
    return pika.ConnectionParameters(
        host=os.getenv("RABBITMQ_HOST", "localhost"),
        port=int(os.getenv("RABBITMQ_PORT", "5672")),
        heartbeat=60,
        blocked_connection_timeout=30,
    )


def publish_message(message: dict) -> None:
    """Put one job on the queue. The queue and the message are durable (survive a broker restart)."""
    with pika.BlockingConnection(connection_params()) as connection:
        channel = connection.channel()
        channel.queue_declare(queue=QUEUE_NAME, durable=True)
        channel.basic_publish(
            exchange="",
            routing_key=QUEUE_NAME,
            body=json.dumps(message),
            properties=pika.BasicProperties(delivery_mode=2, content_type="application/json"),
        )
