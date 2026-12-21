"""Model inference, shared by the API and the worker."""

import pandas as pd

THRESHOLD = 0.5


class UnknownConstructorError(ValueError):
    """The constructor id is not in the lookup saved with the model."""


def predict_podium(artifact: dict, constructor_id: int, grid: int, qpos: int) -> dict:
    """Return the podium probability for one driver and race setup."""
    form = artifact["constructor_form"].get(constructor_id)
    if form is None:
        raise UnknownConstructorError(f"Unknown constructor_id {constructor_id}")
    row = pd.DataFrame([{"grid": grid, "qpos": qpos, "c_form": form}])[artifact["features"]]
    probability = float(artifact["model"].predict_proba(row)[0, 1])
    return {
        "podium_probability": round(probability, 4),
        "podium_predicted": probability >= THRESHOLD,
        "constructor_form": form,
    }
