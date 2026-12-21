"""Quality gate: fails if the saved model gets worse. In CI this blocks the build."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.ml.data_prep import FEATURES
from src.ml.train import evaluate

MODEL_PATH = Path("models/podium_model.joblib")
TEST_CSV = Path("data/processed/test.csv")

MIN_ROC_AUC = 0.75  # adjust to your real result (see models/metrics.json)
TOLERANCE = 0.01  # allowed fluctuation, like the lecture's regression test

pytestmark = pytest.mark.skipif(
    not (MODEL_PATH.exists() and TEST_CSV.exists()),
    reason="trained model or processed test data not available",
)


@pytest.fixture(scope="module")
def metrics():
    artifact = joblib.load(MODEL_PATH)
    assert artifact["features"] == FEATURES
    return evaluate(artifact["model"], pd.read_csv(TEST_CSV))


def test_min_roc_auc(metrics):
    assert metrics["roc_auc"] >= MIN_ROC_AUC, f"ROC-AUC dropped to {metrics['roc_auc']:.3f}"


def test_beats_grid_baseline(metrics):
    """Regression guard: model must not be worse than 'podium if grid <= 3'."""
    assert metrics["roc_auc"] >= metrics["baseline_grid_roc_auc"] - TOLERANCE
