"""Quality gate on the recorded metrics (models/metrics.json).

The file is written by `python -m src.ml.train` and committed to Git, so this gate also runs in CI,
where the trained model and the full data are not available. Retraining and committing a worse
metrics file makes these tests fail.
"""

import json
from pathlib import Path

import pytest

METRICS_PATH = Path(__file__).resolve().parents[1] / "models" / "metrics.json"
MIN_ROC_AUC = 0.90
REQUIRED_KEYS = {"roc_auc", "baseline_grid_roc_auc", "precision", "recall", "accuracy"}


@pytest.fixture(scope="module")
def metrics() -> dict:
    if not METRICS_PATH.exists():
        pytest.fail("models/metrics.json is missing: run `python -m src.ml.train` and commit the file")
    return json.loads(METRICS_PATH.read_text())


def test_metrics_file_has_required_keys(metrics):
    assert REQUIRED_KEYS <= set(metrics)


def test_recorded_roc_auc_above_minimum(metrics):
    assert metrics["roc_auc"] >= MIN_ROC_AUC


def test_recorded_model_beats_grid_baseline(metrics):
    assert metrics["roc_auc"] > metrics["baseline_grid_roc_auc"]
