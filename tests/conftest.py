import numpy as np
import pytest


class FakeModel:
    """Stands in for the trained model: always returns a fixed probability."""

    def __init__(self, p=0.8):
        self.p = p

    def predict_proba(self, X):
        return np.array([[1 - self.p, self.p]] * len(X))


@pytest.fixture
def artifact():
    return {
        "model": FakeModel(0.8),
        "features": ["grid", "qpos", "c_form"],
        "constructor_form": {1: 0.6, 9: 0.2},
    }
