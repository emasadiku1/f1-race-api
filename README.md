[![CI](https://github.com/emasadiku1/f1-race-api/actions/workflows/ci.yml/badge.svg)](https://github.com/emasadiku1/f1-race-api/actions/workflows/ci.yml)

# F1 Race-Day Prediction API 🏎️

A mini production-grade ML system for the course *Software Engineering Practices in Machine Learning*.
It predicts Formula 1 podium finishes and serves the predictions through a containerized,
tested and monitored API.

## API

| Endpoint | What it does |
|---|---|
| `POST /predict-podium` | Podium probability, answered directly |
| `POST /jobs` | Queues a prediction (202), or answers from the Redis cache (200) |
| `GET /jobs/{job_id}` | Job status (`queued`, `done`, `failed`) and result |
| `GET /health` | Service status and whether the model is loaded |
| `GET /metrics` | Prometheus metrics |

Input: `constructor_id`, `grid` (1-30) and optional `qualifying_position` (defaults to `grid`).

```json
{"constructor_id": 131, "grid": 1}
```

## Architecture
- Direct: client → FastAPI (model) → response
- Queued: client → FastAPI → RabbitMQ → worker (model) → Redis; the client polls `GET /jobs/{job_id}`
- Monitoring: Prometheus scrapes the API

## Model
Random forest on grid position, qualifying position and the constructor's previous-season podium rate.
Trained on 2003-2020, tested on 2021 onward.

| Metric | Model | Top-3 grid rule | Grid ranking |
|---|---|---|---|
| ROC-AUC | 0.937 | 0.804 | 0.914 |
| Accuracy | 0.823 | 0.900 | n/a |
| Precision | 0.457 | 0.668 | n/a |
| Recall | 0.931 | 0.667 | n/a |
| F1 | 0.613 | 0.667 | n/a |

The model ranks drivers better and finds far more podiums, but the simple rule has higher accuracy
and F1. `podium_probability` is an uncalibrated score: class weighting inflates it.

A second model (lap-time regression) is the Slurm workload, see [slurm/README.md](slurm/README.md).
It does not beat the previous-median-lap reference and is not served by the API.

## Run with Docker Compose
The serving model is in the repo, so a fresh clone runs without the raw data.
```bash
git clone https://github.com/emasadiku1/f1-race-api.git
cd f1-race-api
docker compose up -d --build
docker compose ps
docker compose logs api worker
docker compose down
```
- API docs: http://localhost:8000/docs
- RabbitMQ UI: http://localhost:15672 (`guest` / `guest`, local use only)
- Prometheus: http://localhost:9090 (alert `ApiDown` fires when the API cannot be scraped for one minute)

## Run only the API with Docker
`POST /jobs` needs Redis and RabbitMQ, so it returns 503 here.
```bash
docker build -t f1-api:0.1 -f docker/Dockerfile .
docker run -d --name f1-api -p 8000:8000 -v "${PWD}/models:/app/models" f1-api:0.1
```
`${PWD}` works in PowerShell and in Linux/macOS shells.

## Published image (continuous delivery)
After a merge into `main`, and only when all checks pass, CI pushes the image to GitHub Container
Registry, tagged `latest` and with the commit SHA. The model is inside the image.
```bash
docker pull ghcr.io/emasadiku1/f1-race-api:latest
docker run -d --name f1-ghcr -p 8000:8000 ghcr.io/emasadiku1/f1-race-api:latest
```
This delivers the image; it does not deploy it to a server.

## Run locally
Python 3.12 or 3.13.
```bash
python -m venv .venv
.\.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-api.txt   # pinned runtime versions, needed to load the model
pip install -r requirements.txt       # adds test and lint tools
python -m uvicorn src.api.main:app --reload
```
For the queued endpoints, also start Redis and RabbitMQ, then the worker in a second terminal:
```bash
docker run -d --name f1-redis -p 6379:6379 redis:7-alpine
docker run -d --name f1-rabbit -p 5672:5672 rabbitmq:3-management
python -m src.worker.worker
```

## Tests and lint
```bash
pytest
pytest --cov=src --cov-report=term-missing
ruff check src tests
ruff format --check src tests
```
On a clean clone, 79 tests pass and 4 are skipped: 2 need `data/processed/` and 2 are integration tests.

The integration test runs API → RabbitMQ → worker → Redis with real services. Stop the Compose stack
first, then in PowerShell (CI runs the same test):
```powershell
docker run -d --name f1-redis -p 6379:6379 redis:7-alpine
docker run -d --name f1-rabbit -p 5672:5672 rabbitmq:3-management
$env:RUN_INTEGRATION = "1"
pytest tests/test_integration.py -v
Remove-Item Env:RUN_INTEGRATION
docker rm -f f1-redis f1-rabbit
```

## Retrain (optional)
Download the [Kaggle dataset](https://www.kaggle.com/datasets/jtrotman/formula-1-race-data)
(Ergast data, 1950-2026) into `data/raw/`, then:
```bash
python -m src.ml.data_prep
python -m src.ml.train
```
After retraining, clear cached predictions: `docker compose exec redis redis-cli flushall`
(this deletes job records too).

## Drift check
Compares the model inputs between the training years (2003-2020) and the newer years (2021 on)
with the Population Stability Index (PSI). Needs `data/processed/` (see Retrain).
```bash
python -m src.ml.drift
```
It logs a warning for a feature with PSI of 0.1 or more and writes `docs/drift_report.json`.
It is run by hand, not on a schedule.

## Course blocks

| Block | Topic | Where |
|---|---|---|
| 2 | Git workflow | branches, pull requests |
| 3-4 | REST, JSON, FastAPI | `src/api/` |
| 5 | Docker | `docker/`, `.dockerignore` |
| 6 | Docker Compose | `docker-compose.yml` |
| 7 | RabbitMQ, Redis | `src/worker/`, `src/messaging.py`, `src/store.py` |
| 9 | GitHub Actions | `.github/workflows/ci.yml` |
| 10 | Monitoring, logging, alerting, drift | `src/observability.py`, `monitoring/`, `src/ml/drift.py` |
| 11 | Testing | `tests/` |
| 13-14 | Slurm, performance | `slurm/`, `src/ml/lap_time_train.py` |

## Project structure
```
src/api/            FastAPI app
src/worker/         RabbitMQ consumer that runs the model
src/ml/             data prep, training, inference
tests/              pytest tests
data/raw/           Kaggle files (not in Git)
data/sample/        small committed sample
models/             serving model and metrics
docker/             Dockerfile
monitoring/         Prometheus config and alert rule
slurm/              job scripts and results
docs/screenshots/   evidence for the report
.github/workflows/  CI
```

## Git workflow
- `main`: stable, working version
- `dev`: integration branch
- `feature/*`: one branch per step, merged into `dev` through a pull request

## Limitations
- Features were chosen after comparing results on the test set, so test scores are probably optimistic.
- The score is not calibrated.
- CI checks `models/metrics.json`, not the committed model.
- A job whose processing raises an error (for example a Redis failure) is dropped, not retried.
- Demonstration model: no weather, tyre, driver-form or reliability data.
- CI publishes an image, but there is no automated deployment or retraining.
- The alert shows in Prometheus only (no Alertmanager, so no notifications).
- No authentication on the API.

## Author
Ema Sadiku
