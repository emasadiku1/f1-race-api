# F1 Race-Day Prediction API
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/podium_model.joblib

WORKDIR /app

# Install dependencies first (this layer is cached until requirements change)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy the application code and the serving model, so the published image runs on its own.
# Compose still mounts ./models over it, so a retrained model needs no rebuild.
COPY src/ ./src/
COPY models/podium_model.joblib ./models/

# Run as a non-root user
RUN useradd --uid 10001 --create-home appuser
USER 10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
