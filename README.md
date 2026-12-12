# F1 Race-Day Prediction API 🏎️

A mini production-grade ML system for the course *Software Engineering Practices in Machine Learning*.
It predicts Formula 1 podium finishes and serves the predictions through a containerized,
tested and monitored API.

> Status: 🚧 work in progress

## What it does
- `POST /predict-podium`: podium probability for a driver in a race setup
- `POST /compare-drivers`: most similar drivers
- `GET /health`: service status

## Architecture
Client → FastAPI → RabbitMQ → Worker (model) → Redis (cache)

_(Add an architecture diagram screenshot to `docs/screenshots/` later.)_

## Project structure
```
f1-race-api/
├── src/
│   ├── api/        # FastAPI app
│   ├── worker/     # RabbitMQ consumer that runs the model
│   └── ml/         # data prep, training, inference
├── tests/          # pytest tests
├── data/
│   ├── raw/        # full Kaggle files (NOT in Git)
│   └── sample/     # small sample for tests and CI
├── models/         # trained models (NOT in Git)
├── docker/         # Dockerfiles
├── slurm/          # Slurm job scripts
├── scripts/        # helper scripts
├── docs/screenshots/  # evidence for the report
├── .github/workflows/ # CI/CD
└── requirements.txt
```

## Dataset
Formula 1 World Championship (Ergast data, Kaggle), 1950-2026.
Download it from Kaggle and place the CSV files in `data/raw/`.
_(https://www.kaggle.com/datasets/jtrotman/formula-1-race-data)_

## Getting started
```bash
python -m venv venv
# Windows: .\venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```
_(Docker and Compose instructions will be added as the project grows.)_

## Git workflow
- `main`: stable, working version
- `dev`: integration branch
- `feature/*`: one branch per step, merged into `dev`

  ## Run with Docker
```bash
python -m src.ml.data_prep
python -m src.ml.train
docker build -t f1-api:0.1 -f docker/Dockerfile .
docker run -d --name f1-api -p 8000:8000 -v "${PWD}/models:/app/models" f1-api:0.1
```
Then open http://localhost:8000/docs. (`${PWD}` is PowerShell syntax; on Linux/macOS use `$(pwd)`.)

## Run locally without Docker
```bash
python -m uvicorn src.api.main:app --reload
```

## Author
Ema Sadiku
