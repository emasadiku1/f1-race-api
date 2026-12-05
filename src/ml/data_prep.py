"""Build the podium-prediction training table from the raw F1 CSV files.

Usage (from the project root):
    python -m src.ml.data_prep
    python -m src.ml.data_prep --raw-dir data/raw --out-dir data/processed
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MIN_YEAR = 2003        # qualifying data is complete from here on
TEST_FROM_YEAR = 2021  # time-based split: train < 2021, test >= 2021
FEATURES = ["grid", "qpos", "c_form"]  # model inputs
ID_COLUMNS = ["constructorId", "driverId", "circuitId"]  # kept for lookups, not model inputs
TARGET = "podium"
SAMPLE_SIZE = 600      # small file committed to Git for tests and CI


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the CSV files we need. The raw data marks missing values as \\N."""
    tables = {}
    for name in ["results", "races", "qualifying"]:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Put the Kaggle CSVs in {raw_dir}.")
        tables[name] = pd.read_csv(path, na_values=["\\N"])
    return tables


def constructor_form(results: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Podium rate of each constructor in the PREVIOUS season (no future leakage).

    Computed on the full history, so 2003 rows can still use 2002 form.
    """
    full = results[["raceId", "constructorId", "positionOrder"]].merge(
        races[["raceId", "year"]], on="raceId"
    )
    full["podium"] = (full["positionOrder"] <= 3).astype(float)
    form = full.groupby(["year", "constructorId"], as_index=False)["podium"].mean()
    form = form.rename(columns={"podium": "c_form"})
    form["year"] += 1  # form of season Y is available from season Y+1
    return form


def build_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join results, races and qualifying into one row per driver per race."""
    results, races, qualifying = tables["results"], tables["races"], tables["qualifying"]

    df = results[["raceId", "driverId", "constructorId", "grid", "positionOrder"]].merge(
        races[["raceId", "year", "round", "circuitId"]], on="raceId"
    )
    qpos = qualifying[["raceId", "driverId", "position"]].rename(columns={"position": "qpos"})
    df = df.merge(qpos, on=["raceId", "driverId"], how="left")
    df = df.merge(constructor_form(results, races), on=["year", "constructorId"], how="left")

    df = df[df["year"] >= MIN_YEAR]
    df = df[df["grid"] > 0]                 # drop pit-lane starts (grid = 0)
    df["qpos"] = df["qpos"].fillna(df["grid"])
    df["c_form"] = df["c_form"].fillna(0.0)  # constructor with no previous season
    df[TARGET] = (df["positionOrder"] <= 3).astype(int)

    cols = ["raceId", "year", "round", *ID_COLUMNS, *FEATURES, TARGET]
    int_cols = ["raceId", "year", "round", "grid", "qpos", *ID_COLUMNS]
    return df[cols].astype({c: "int64" for c in int_cols}).reset_index(drop=True)


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future (no leakage)."""
    return df[df["year"] < TEST_FROM_YEAR].copy(), df[df["year"] >= TEST_FROM_YEAR].copy()


def make_sample(df: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = 42) -> pd.DataFrame:
    """Small sample that keeps the podium ratio, for tests and CI."""
    frac = n / len(df)
    parts = [
        df[df[TARGET] == label].sample(frac=frac, random_state=seed)
        for label in sorted(df[TARGET].unique())
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = build_table(load_raw(args.raw_dir))
    train, test = split_by_time(df)
    sample = make_sample(df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.sample_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out_dir / "train.csv", index=False)
    test.to_csv(args.out_dir / "test.csv", index=False)
    sample.to_csv(args.sample_dir / "sample.csv", index=False)

    logger.info("Total rows: %d (podium rate %.3f)", len(df), df[TARGET].mean())
    logger.info("Train: %d rows (<%d) | Test: %d rows (>=%d)",
                len(train), TEST_FROM_YEAR, len(test), TEST_FROM_YEAR)
    logger.info("Sample: %d rows -> %s", len(sample), args.sample_dir / "sample.csv")


if __name__ == "__main__":
    main()
