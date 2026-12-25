"""Lap-time regression: the heavier workload that runs as a Slurm job.

Usage (from the project root):
    python -m src.ml.lap_time_train --n-jobs 1
    python -m src.ml.lap_time_train --n-jobs 4 --compact
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

FEATURES = ["circuitId", "lap", "grid"]
TARGET = "milliseconds"
REFERENCE = "ref_ms"  # median lap at this circuit the last time it was raced
TEST_FROM_YEAR = 2021  # same time-based split as the podium model
MAX_SLOWDOWN = 1.15  # drop laps >15% slower than the race median (pit stops, safety car)

COLUMNS = {
    "lap_times": ["raceId", "driverId", "lap", "milliseconds"],
    "races": ["raceId", "year", "circuitId"],
    "results": ["raceId", "driverId", "constructorId", "grid"],
}


def read_table(raw_dir: Path, name: str, compact: bool) -> pd.DataFrame:
    """compact=True reads only the needed columns, as 32-bit integers."""
    path = raw_dir / f"{name}.csv"
    if compact:
        dtypes = dict.fromkeys(COLUMNS[name], "int32")
        if "grid" in dtypes:
            dtypes["grid"] = "float32"  # a few grid values are missing
        return pd.read_csv(path, usecols=COLUMNS[name], dtype=dtypes, na_values=["\\N"])
    return pd.read_csv(path, na_values=["\\N"])


def build_table(laps: pd.DataFrame, races: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """One row per racing lap, without the first lap and unusually slow laps."""
    df = laps.merge(races[COLUMNS["races"]], on="raceId")
    df = df.merge(results[COLUMNS["results"]], on=["raceId", "driverId"])
    median = df.groupby("raceId")[TARGET].transform("median")
    keep = (df["lap"] > 1) & (df[TARGET] <= MAX_SLOWDOWN * median)
    df = df.loc[keep]

    seasons = df.groupby(["circuitId", "year"], as_index=False)[TARGET].median()
    seasons[REFERENCE] = seasons.groupby("circuitId")[TARGET].shift(1)  # earlier seasons only
    df = df.merge(seasons[["circuitId", "year", REFERENCE]], on=["circuitId", "year"])
    df = df.dropna(subset=[REFERENCE])  # first visit to a circuit has no reference
    return df[[*FEATURES, "year", REFERENCE, TARGET]].reset_index(drop=True)


def train_and_evaluate(df: pd.DataFrame, n_jobs: int, n_estimators: int) -> dict:
    """Train on past seasons, test on later ones.

    The model predicts each lap as a ratio of the reference lap time. The baseline
    is the reference lap time itself.
    """
    train, test = df[df["year"] < TEST_FROM_YEAR], df[df["year"] >= TEST_FROM_YEAR]
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=14, min_samples_leaf=200, random_state=42, n_jobs=n_jobs
    )

    start = time.perf_counter()
    model.fit(train[FEATURES], train[TARGET] / train[REFERENCE])
    fit_seconds = time.perf_counter() - start
    pred = model.predict(test[FEATURES]) * test[REFERENCE]

    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "fit_seconds": round(fit_seconds, 1),
        "mae_seconds": round(float(mean_absolute_error(test[TARGET], pred)) / 1000, 3),
        "baseline_mae_seconds": round(float(mean_absolute_error(test[TARGET], test[REFERENCE])) / 1000, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--compact", action="store_true", help="load less data into memory")
    args = parser.parse_args()

    start = time.perf_counter()
    tables = {name: read_table(args.raw_dir, name, args.compact) for name in COLUMNS}
    raw_mb = sum(t.memory_usage(deep=True).sum() for t in tables.values()) / 1e6
    df = build_table(tables["lap_times"], tables["races"], tables["results"])
    del tables
    load_seconds = time.perf_counter() - start

    report = {
        "n_jobs": args.n_jobs,
        "compact": args.compact,
        "raw_tables_mb": round(float(raw_mb), 1),
        "load_seconds": round(load_seconds, 1),
        **train_and_evaluate(df, args.n_jobs, args.n_estimators),
        "total_seconds": round(time.perf_counter() - start, 1),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
