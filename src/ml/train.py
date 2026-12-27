"""Train the podium classifier and save the model plus its metrics.

Usage (from the project root, after running data_prep):
    python -m src.ml.train
    python -m src.ml.train --train-csv data/sample/sample.csv --test-csv data/sample/sample.csv
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src.ml.data_prep import FEATURES, TARGET

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Random forests: L. Breiman, Machine Learning 45 (2001). https://doi.org/10.1023/A:1010933404324


def train_model(train_df: pd.DataFrame, n_estimators: int = 200, n_jobs: int = -1) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=5,  # shallow: small model file, less overfitting
        min_samples_leaf=20,
        class_weight="balanced",  # podiums are only ~14% of rows
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )
    return model.fit(train_df[FEATURES], train_df[TARGET])


def latest_constructor_form(df: pd.DataFrame) -> dict[int, float]:
    """Podium rate of each constructor in its most recent season in the data.

    The API uses this as `c_form` for a new race (form of the last completed season).
    """
    latest_year = df.groupby("constructorId")["year"].transform("max")
    latest = df[df["year"] == latest_year]
    return {int(k): round(float(v), 4) for k, v in latest.groupby("constructorId")[TARGET].mean().items()}


def evaluate(model, test_df: pd.DataFrame) -> dict:
    """Metrics for an imbalanced problem: precision, recall, ROC-AUC (not just accuracy)."""
    X, y = test_df[FEATURES], test_df[TARGET]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    # Naive baseline: "podium if you start in the top 3"
    baseline_pred = (test_df["grid"] <= 3).astype(int)
    baseline_auc = roc_auc_score(y, -test_df["grid"])  # lower grid = more likely podium

    return {
        "n_train_features": len(FEATURES),
        "n_test_rows": int(len(test_df)),
        "podium_rate_test": round(float(y.mean()), 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "baseline_grid_top3_precision": round(float(precision_score(y, baseline_pred, zero_division=0)), 4),
        "baseline_grid_top3_recall": round(float(recall_score(y, baseline_pred, zero_division=0)), 4),
        "baseline_grid_roc_auc": round(float(baseline_auc), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    train_df, test_df = pd.read_csv(args.train_csv), pd.read_csv(args.test_csv)
    logger.info("Training on %d rows, testing on %d rows", len(train_df), len(test_df))

    model = train_model(train_df, n_estimators=args.n_estimators)
    metrics = evaluate(model, test_df)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "features": FEATURES,
        "constructor_form": latest_constructor_form(pd.concat([train_df, test_df])),
    }
    joblib.dump(artifact, args.model_dir / "podium_model.joblib")
    (args.model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for key, value in metrics.items():
        logger.info("%s: %s", key, value)
    logger.info("Saved model and metrics to %s", args.model_dir)


if __name__ == "__main__":
    main()
