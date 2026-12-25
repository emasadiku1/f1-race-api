"""Model-level tests: training, evaluation, serialization/loading, form lookup."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml.data_prep import FEATURES, TARGET
from src.ml.predict import predict_podium
from src.ml.train import evaluate, latest_constructor_form, train_model


@pytest.fixture(scope="module")
def tiny_df():
    """Small synthetic dataset with both classes, so no CSV is needed."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.uniform(1, 20, 300) for c in FEATURES})
    if "grid" not in df:
        df["grid"] = rng.integers(1, 21, 300)
    df[TARGET] = (df[FEATURES[0]] < df[FEATURES[0]].median()).astype(int)
    return df


@pytest.fixture(scope="module")
def tiny_model(tiny_df):
    return train_model(tiny_df, n_estimators=10, n_jobs=1)


def test_train_returns_fitted_model(tiny_model, tiny_df):
    proba = tiny_model.predict_proba(tiny_df[FEATURES])
    assert proba.shape == (len(tiny_df), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_training_is_reproducible(tiny_df):
    a = train_model(tiny_df, n_estimators=10, n_jobs=1).predict_proba(tiny_df[FEATURES])
    b = train_model(tiny_df, n_estimators=10, n_jobs=1).predict_proba(tiny_df[FEATURES])
    assert np.array_equal(a, b)  # fixed random_state


def test_evaluate_returns_metrics_in_range(tiny_model, tiny_df):
    m = evaluate(tiny_model, tiny_df)
    for key in ("accuracy", "precision", "recall", "roc_auc", "baseline_grid_roc_auc"):
        assert 0.0 <= m[key] <= 1.0
    assert m["n_test_rows"] == len(tiny_df)


def test_save_and_load_roundtrip(tiny_model, tiny_df, tmp_path):
    """Model loading: a saved artifact loads and gives identical predictions."""
    artifact = {"model": tiny_model, "features": FEATURES, "constructor_form": {1: 0.5}}
    path = tmp_path / "podium_model.joblib"
    joblib.dump(artifact, path)

    loaded = joblib.load(path)
    assert set(loaded) == {"model", "features", "constructor_form"}
    assert loaded["features"] == FEATURES
    before = tiny_model.predict_proba(tiny_df[FEATURES])
    after = loaded["model"].predict_proba(tiny_df[FEATURES])
    assert np.array_equal(before, after)


def test_loaded_artifact_works_with_predict(tiny_model, tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump({"model": tiny_model, "features": FEATURES, "constructor_form": {1: 0.5}}, path)
    result = predict_podium(joblib.load(path), constructor_id=1, grid=3, qpos=3)
    assert 0.0 <= result["podium_probability"] <= 1.0


def test_loading_missing_file_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        joblib.load(tmp_path / "does_not_exist.joblib")


def test_latest_constructor_form_uses_most_recent_season():
    df = pd.DataFrame(
        {
            "constructorId": [1, 1, 1, 1, 2, 2],
            "year": [2020, 2020, 2021, 2021, 2021, 2021],
            TARGET: [1, 1, 0, 1, 0, 0],
        }
    )
    form = latest_constructor_form(df)
    assert form[1] == 0.5  # only 2021 counts (0 and 1)
    assert form[2] == 0.0
