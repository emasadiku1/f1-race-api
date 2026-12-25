import pytest

from src.ml.predict import UnknownConstructorError, predict_podium


def test_predict_returns_expected_keys(artifact):
    result = predict_podium(artifact, constructor_id=1, grid=3, qpos=2)
    assert set(result) == {"podium_probability", "podium_predicted", "constructor_form"}


def test_podium_predicted_above_threshold(artifact):
    result = predict_podium(artifact, 1, 3, 2)
    assert result["podium_probability"] == 0.8
    assert result["podium_predicted"] is True
    assert result["constructor_form"] == 0.6


def test_no_podium_below_threshold(artifact):
    artifact["model"].p = 0.2
    assert predict_podium(artifact, 9, 15, 15)["podium_predicted"] is False


def test_unknown_constructor_raises(artifact):
    with pytest.raises(UnknownConstructorError):
        predict_podium(artifact, constructor_id=999, grid=3, qpos=3)
