"""Data preparation tests on a tiny hand-made dataset, so no Kaggle files are needed."""

import pandas as pd
import pytest

from src.ml import data_prep
from src.ml.data_prep import TARGET, build_table, load_raw, make_sample, split_by_time


@pytest.fixture
def tables():
    races = pd.DataFrame(
        {"raceId": [1, 2, 3], "year": [2002, 2003, 2021], "round": [1, 1, 1], "circuitId": [5, 5, 6]}
    )
    results = pd.DataFrame(
        {
            "raceId": [1, 1, 2, 2, 2, 3],
            "driverId": [10, 11, 10, 11, 12, 10],
            "constructorId": [1, 1, 1, 1, 2, 1],
            "grid": [1, 2, 4, 0, 8, 2],
            "positionOrder": [1, 9, 3, 4, 10, 5],
        }
    )
    qualifying = pd.DataFrame({"raceId": [2, 3], "driverId": [10, 10], "position": [5, 1]})
    return {"races": races, "results": results, "qualifying": qualifying}


def row(df, race_id, driver_id):
    return df[(df["raceId"] == race_id) & (df["driverId"] == driver_id)].iloc[0]


def test_build_table_filters_old_seasons_and_pit_lane_starts(tables):
    df = build_table(tables)
    assert list(zip(df["raceId"], df["driverId"])) == [(2, 10), (2, 12), (3, 10)]


def test_qpos_falls_back_to_grid(tables):
    df = build_table(tables)
    assert row(df, 2, 10)["qpos"] == 5
    assert row(df, 2, 12)["qpos"] == 8  # no qualifying row


def test_form_uses_previous_season_only(tables):
    df = build_table(tables)
    assert row(df, 2, 10)["c_form"] == 0.5  # 2002: one podium in two starts
    assert row(df, 2, 12)["c_form"] == 0.0  # no previous season
    assert row(df, 3, 10)["c_form"] == 0.0  # no 2020 data


def test_target_marks_top_three(tables):
    df = build_table(tables)
    assert row(df, 2, 10)[TARGET] == 1
    assert row(df, 3, 10)[TARGET] == 0


def test_split_is_by_time(tables):
    train, test = split_by_time(build_table(tables))
    assert set(train["year"]) == {2003}
    assert set(test["year"]) == {2021}


def test_sample_keeps_podium_ratio_and_is_reproducible():
    df = pd.DataFrame({"id": range(100), TARGET: [1] * 20 + [0] * 80})
    sample = make_sample(df, n=50)
    assert len(sample) == 50 and sample[TARGET].sum() == 10
    pd.testing.assert_frame_equal(sample, make_sample(df, n=50))


def test_load_raw_reads_missing_value_marker(tmp_path):
    for name in ["results", "races", "qualifying"]:
        (tmp_path / f"{name}.csv").write_text("a,b\n1,\\N\n")
    assert load_raw(tmp_path)["results"]["b"].isna().all()


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path)


def test_main_writes_outputs(tables, tmp_path, monkeypatch):
    raw, out, sample = tmp_path / "raw", tmp_path / "out", tmp_path / "sample"
    raw.mkdir()
    for name, table in tables.items():
        table.to_csv(raw / f"{name}.csv", index=False)
    monkeypatch.setattr(data_prep, "make_sample", lambda df: make_sample(df, n=len(df)))
    argv = ["data_prep", "--raw-dir", str(raw), "--out-dir", str(out), "--sample-dir", str(sample)]
    monkeypatch.setattr("sys.argv", argv)

    data_prep.main()

    assert len(pd.read_csv(out / "train.csv")) == 2
    assert len(pd.read_csv(out / "test.csv")) == 1
    assert (sample / "sample.csv").exists()
