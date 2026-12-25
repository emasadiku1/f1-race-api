import pytest
from pydantic import ValidationError

from src.api.main import PredictRequest


def test_valid_request():
    req = PredictRequest(constructor_id=1, grid=3)
    assert req.qualifying_position is None


@pytest.mark.parametrize(
    "payload",
    [
        {"constructor_id": 0, "grid": 3},  # id must be >= 1
        {"constructor_id": 1, "grid": 0},  # grid must be >= 1
        {"constructor_id": 1, "grid": 31},  # grid must be <= 30
        {"constructor_id": 1, "grid": "a"},  # not a number
        {"grid": 3},  # missing constructor_id
        {"constructor_id": 1, "grid": 3, "qualifying_position": 99},
    ],
)
def test_invalid_request_raises(payload):
    with pytest.raises(ValidationError):
        PredictRequest(**payload)
