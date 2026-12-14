"""FastAPI service that serves the podium model.

Run (from the project root):
    python -m uvicorn src.api.main:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import pika
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.messaging import publish_message

logger = logging.getLogger("f1-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/podium_model.joblib"))
THRESHOLD = 0.5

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
    description="Predicts whether a driver finishes on the podium (top 3).",
    version="0.1.0",
    lifespan=lifespan,
)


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


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": state["artifact"] is not None}


@app.post("/predict-podium", response_model=PredictResponse)
def predict_podium(req: PredictRequest) -> PredictResponse:
    artifact = state["artifact"]
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    form = artifact["constructor_form"].get(req.constructor_id)
    if form is None:
        raise HTTPException(status_code=404, detail=f"Unknown constructor_id {req.constructor_id}")

    qpos = req.qualifying_position if req.qualifying_position is not None else req.grid
    row = pd.DataFrame([{"grid": req.grid, "qpos": qpos, "c_form": form}])[artifact["features"]]
    probability = float(artifact["model"].predict_proba(row)[0, 1])

    logger.info("predict constructor=%s grid=%s qpos=%s -> p=%.3f",
                req.constructor_id, req.grid, qpos, probability)
    return PredictResponse(
        podium_probability=round(probability, 4),
        podium_predicted=probability >= THRESHOLD,
        constructor_form=form,
    )


@app.post("/jobs", response_model=JobResponse, status_code=202)
def create_job(req: PredictRequest) -> JobResponse:
    """Queue a prediction job. The API answers immediately; a worker processes the job."""
    artifact = state["artifact"]
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if req.constructor_id not in artifact["constructor_form"]:
        raise HTTPException(status_code=404, detail=f"Unknown constructor_id {req.constructor_id}")

    qpos = req.qualifying_position if req.qualifying_position is not None else req.grid
    job_id = uuid.uuid4().hex
    message = {"job_id": job_id, "constructor_id": req.constructor_id, "grid": req.grid, "qpos": qpos}
    try:
        publish_message(message)
    except (pika.exceptions.AMQPError, OSError):
        logger.exception("Could not publish job %s", job_id)
        raise HTTPException(status_code=503, detail="Queue unavailable")

    logger.info("job queued id=%s constructor=%s grid=%s qpos=%s", job_id, req.constructor_id, req.grid, qpos)
    return JobResponse(job_id=job_id, status="queued")