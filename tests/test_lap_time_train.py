import pandas as pd

from src.ml.lap_time_train import FEATURES, REFERENCE, TARGET, build_table, read_table, train_and_evaluate


def make_tables():
    races = pd.DataFrame({"raceId": [1, 2], "year": [2020, 2021], "circuitId": [7, 7]})
    results = pd.DataFrame({"raceId": [1, 2], "driverId": [5, 5], "constructorId": [3, 3], "grid": [1, 2]})
    laps = pd.DataFrame(
        [(race, 5, lap, 90_000) for race in (1, 2) for lap in range(1, 31)],
        columns=["raceId", "driverId", "lap", "milliseconds"],
    )
    return laps, races, results


def test_build_table_drops_first_and_slow_laps():
    laps, races, results = make_tables()
    laps.loc[laps["lap"] == 10, "milliseconds"] = 150_000  # pit stop

    df = build_table(laps, races, results)

    assert list(df.columns) == [*FEATURES, "year", REFERENCE, TARGET]
    assert len(df) == 28  # only 2021 has an earlier season to refer to
    assert not df["lap"].isin([1, 10]).any()


def test_train_and_evaluate_splits_by_year():
    laps = pd.DataFrame({"circuitId": 7, "lap": range(2, 32), "grid": 1, "year": 2020})
    laps[REFERENCE] = laps[TARGET] = 90_000
    df = pd.concat([laps, laps.assign(year=2021)])

    report = train_and_evaluate(df, n_jobs=1, n_estimators=3)

    assert report["train_rows"] == report["test_rows"] == 30
    assert report["mae_seconds"] == 0.0


def test_compact_read_keeps_only_needed_columns(tmp_path):
    (tmp_path / "races.csv").write_text("raceId,year,circuitId,name\n1,2020,7,A\n")

    df = read_table(tmp_path, "races", compact=True)

    assert list(df.columns) == ["raceId", "year", "circuitId"]
    assert set(df.dtypes.astype(str)) == {"int32"}
