import json

import pandas as pd
import pytest

from src.ml.drift import check_drift, main, psi, status


def table(shift=0):
    values = [v + shift for v in range(1, 21)] * 10
    return pd.DataFrame({"grid": values, "qpos": values, "c_form": [v / 40 for v in values]})


def test_same_data_has_no_drift():
    report = check_drift(table(), table())
    assert all(row["psi"] == 0 and row["status"] == "stable" for row in report.values())


def test_shifted_data_is_flagged():
    report = check_drift(table(), table(shift=8))
    assert all(row["status"] == "significant" for row in report.values())


@pytest.mark.parametrize(
    "value, expected",
    [(0.05, "stable"), (0.1, "moderate"), (0.2, "moderate"), (0.25, "significant")],
)
def test_status_thresholds(value, expected):
    assert status(value) == expected


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        psi(pd.Series(dtype=float), pd.Series([1.0]))


def test_shift_from_a_constant_column_is_flagged():
    assert psi(pd.Series([0.0] * 20), pd.Series([0.5] * 20)) > 0.25


def test_main_reports_empty_data(tmp_path):
    table().to_csv(tmp_path / "data.csv", index=False)
    table().head(0).to_csv(tmp_path / "empty.csv", index=False)
    args = ["--reference", str(tmp_path / "data.csv"), "--current", str(tmp_path / "empty.csv")]

    assert main(args) == 1


def test_main_writes_report(tmp_path):
    table().to_csv(tmp_path / "data.csv", index=False)
    out = tmp_path / "out" / "report.json"
    data = str(tmp_path / "data.csv")

    assert main(["--reference", data, "--current", data, "--out", str(out)]) == 0
    assert set(json.loads(out.read_text())) == {"grid", "qpos", "c_form"}


def test_main_reports_missing_file(tmp_path):
    assert main(["--reference", str(tmp_path / "none.csv")]) == 1
