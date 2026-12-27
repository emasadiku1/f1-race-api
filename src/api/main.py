"""FastAPI service that serves the podium model.

Run (from the project root):
    python -m uvicorn src.api.main:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pika
import redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from src.messaging import publish_message
from src.ml.predict import UnknownConstructorError
from src.ml.predict import predict_podium as run_model
from src.observability import LATENCY, MODEL_LOADED, REQUESTS, setup_logging
from src.store import get_cached_prediction, get_redis, load_job, save_job

logger = logging.getLogger("f1-api")
setup_logging()

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/podium_model.joblib"))

state: dict = {"artifact": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    if MODEL_PATH.exists():
        state["artifact"] = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    else:
        logger.warning("Model file not found at %s (run: python -m src.ml.train)", MODEL_PATH)
    yield
    state["artifact"] = None


app = FastAPI(
    title="F1 Race-Day Prediction API",
    description=(
        "Predicts whether a driver finishes on the podium (top 3). "
        "podium_probability is an uncalibrated model score, not a true probability."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Time every request, then record it in the metrics and the log."""
    start = time.perf_counter()
    status = 500  # stays 500 if the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        seconds = time.perf_counter() - start
        route = request.scope.get("route")
        # The route template (/jobs/{job_id}) keeps the number of metric series small.
        path = route.path if route else "unmatched"
        if path != "/metrics":  # scrapes would drown out real traffic
            REQUESTS.labels(request.method, path, str(status)).inc()
            LATENCY.labels(request.method, path).observe(seconds)
            logger.info(
                "request",
                extra={
                    "method": request.method,
                    "path": path,
                    "status": status,
                    "latency_ms": round(seconds * 1000, 2),
                },
            )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    MODEL_LOADED.set(state["artifact"] is not None)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class PredictRequest(BaseModel):
    constructor_id: int = Field(ge=1, description="Constructor (team) id from constructors.csv")
    grid: int = Field(ge=1, le=30, description="Starting grid position")
    qualifying_position: int | None = Field(
        default=None, ge=1, le=30, description="Qualifying position (defaults to grid)"
    )


class PredictResponse(BaseModel):
    podium_probability: float
    podium_predicted: bool
    constructor_form: float


class JobResponse(BaseModel):
    job_id: str
    status: str
    cached: bool = False


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued, done or failed
    cached: bool = False
    result: PredictResponse | None = None
    error: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": state["artifact"] is not None}


@app.post("/predict-podium", response_model=PredictResponse)
def predict_podium(req: PredictRequest) -> PredictResponse:
    artifact = state["artifact"]
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    qpos = req.qualifying_position if req.qualifying_position is not None else req.grid
    try:
        result = run_model(artifact, req.constructor_id, req.grid, qpos)
    except UnknownConstructorError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    logger.info(
        "predict constructor=%s grid=%s qpos=%s -> p=%.3f",
        req.constructor_id,
        req.grid,
        qpos,
        result["podium_probability"],
    )
    return PredictResponse(**result)


@app.post("/jobs", response_model=JobResponse, status_code=202)
def create_job(req: PredictRequest, response: Response) -> JobResponse:
    """Queue a prediction job. Identical requests are answered from the Redis cache."""
    artifact = state["artifact"]
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if req.constructor_id not in artifact["constructor_form"]:
        raise HTTPException(status_code=404, detail=f"Unknown constructor_id {req.constructor_id}")

    qpos = req.qualifying_position if req.qualifying_position is not None else req.grid
    job_id = uuid.uuid4().hex
    try:
        client = get_redis()
        cached = get_cached_prediction(client, req.constructor_id, req.grid, qpos)
        if cached is not None:  # fast path: no queue, no worker
            save_job(client, job_id, {"status": "done", "cached": True, "result": cached})
            response.status_code = 200
            logger.info(
                "job answered from cache id=%s constructor=%s grid=%s qpos=%s",
                job_id,
                req.constructor_id,
                req.grid,
                qpos,
            )
            return JobResponse(job_id=job_id, status="done", cached=True)
        # Save "queued" BEFORE publishing, so the worker's result can never be overwritten
        save_job(client, job_id, {"status": "queued"})
    except redis.exceptions.RedisError:
        logger.exception("Redis unavailable while creating job %s", job_id)
        raise HTTPException(status_code=503, detail="Result store unavailable")

    message = {"job_id": job_id, "constructor_id": req.constructor_id, "grid": req.grid, "qpos": qpos}
    try:
        publish_message(message)
    except (pika.exceptions.AMQPError, OSError):
        logger.exception("Could not publish job %s", job_id)
        raise HTTPException(status_code=503, detail="Queue unavailable")

    logger.info("job queued id=%s constructor=%s grid=%s qpos=%s", job_id, req.constructor_id, req.grid, qpos)
    return JobResponse(job_id=job_id, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str = PathParam(pattern=r"^[0-9a-f]{32}$")) -> JobStatus:
    """Status and result of a job (queued, done or failed)."""
    try:
        record = load_job(get_redis(), job_id)
    except redis.exceptions.RedisError:
        logger.exception("Redis unavailable while reading job %s", job_id)
        raise HTTPException(status_code=503, detail="Result store unavailable")
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found (unknown or expired)")
    return JobStatus(job_id=job_id, **record)
