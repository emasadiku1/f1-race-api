"""Data drift check: compare the model's input features between training and newer data.
Uses the Population Stability Index (PSI). Common rule of thumb:
below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 significant shift.
    python -m src.ml.drift
"""

# Reference for the PSI thresholds:
# https://www.risk.net/journal-of-risk-model-validation/7725371/statistical-properties-of-the-population-stability-index
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.data_prep import FEATURES

logger = logging.getLogger(__name__)

MODERATE = 0.1
SIGNIFICANT = 0.25
EPSILON = 1e-4  # stands in for an empty bin, so the logarithm stays defined


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI of `current` against `reference`, with bins taken from the reference quantiles."""
    reference, current = reference.dropna(), current.dropna()
    if reference.empty or current.empty:
        raise ValueError("PSI needs at least one value on both sides")
    if reference.nunique() < bins:
        # Too few distinct values for quantile bins (a constant column would always give 0),
        # so compare the share of each value instead.
        values = np.union1d(reference, current)
        expected = np.array([(reference == v).mean() for v in values])
        actual = np.array([(current == v).mean() for v in values])
    else:
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1])
        edges = np.concatenate(([-np.inf], inner, [np.inf]))
        expected = np.histogram(reference, edges)[0] / len(reference)
        actual = np.histogram(current, edges)[0] / len(current)
    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(value: float) -> str:
    if value >= SIGNIFICANT:
        return "significant"
    return "moderate" if value >= MODERATE else "stable"


def check_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """PSI, status and means for every model feature."""
    report = {}
    for feature in FEATURES:
        value = psi(reference[feature], current[feature])
        report[feature] = {
            "psi": round(value, 4),
            "status": status(value),
            "reference_mean": round(float(reference[feature].mean()), 3),
            "current_mean": round(float(current[feature].mean()), 3),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--current", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs/drift_report.json"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for path in (args.reference, args.current):
        if not path.exists():
            logger.error("Missing %s (run: python -m src.ml.data_prep)", path)
            return 1

    try:
        report = check_drift(pd.read_csv(args.reference), pd.read_csv(args.current))
    except (ValueError, KeyError) as exc:  # empty file, empty or missing column
        logger.error("Cannot check drift: %s", exc)
        return 1
    for feature, row in report.items():
        level = logging.INFO if row["status"] == "stable" else logging.WARNING
        logger.log(
            level,
            "%s: PSI=%.4f (%s), mean %.3f -> %.3f",
            feature,
            row["psi"],
            row["status"],
            row["reference_mean"],
            row["current_mean"],
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    logger.info("Report written to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
