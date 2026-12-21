"""Redis helpers: job records and the prediction cache.

Keys:
    job:<job_id>                      status and result of one job
    pred:<constructor>:<grid>:<qpos>  cached prediction for identical inputs
"""

import json
import os
from functools import lru_cache

import redis

JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "3600"))  # job records expire after 1 hour
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))  # cached predictions after 24 hours


@lru_cache(maxsize=1)
def get_redis() -> redis.Redis:
    """One shared client. Connection settings come from the environment (docker-compose.yml)."""
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )


def job_key(job_id: str) -> str:
    return f"job:{job_id}"


def cache_key(constructor_id: int, grid: int, qpos: int) -> str:
    return f"pred:{constructor_id}:{grid}:{qpos}"


def save_job(client: redis.Redis, job_id: str, record: dict) -> None:
    client.set(job_key(job_id), json.dumps(record), ex=JOB_TTL_SECONDS)


def load_job(client: redis.Redis, job_id: str) -> dict | None:
    raw = client.get(job_key(job_id))
    return json.loads(raw) if raw is not None else None


def get_cached_prediction(client: redis.Redis, constructor_id: int, grid: int, qpos: int) -> dict | None:
    raw = client.get(cache_key(constructor_id, grid, qpos))
    return json.loads(raw) if raw is not None else None


def set_cached_prediction(
    client: redis.Redis, constructor_id: int, grid: int, qpos: int, result: dict
) -> None:
    client.set(cache_key(constructor_id, grid, qpos), json.dumps(result), ex=CACHE_TTL_SECONDS)
