"""Validation-only temperature scaling for class probabilities (T6.2)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudcast.utils.calibration import apply_temperature, fit_temperature


def test_apply_temperature_preserves_normalisation_and_rows() -> None:
    probs = np.array([[0.6, 0.4], [0.1, 0.9]])
    scaled = apply_temperature(probs, 1.0)
    np.testing.assert_allclose(scaled, probs)
    cooled = apply_temperature(probs, 0.5)
    assert np.allclose(cooled.sum(axis=1), 1.0)
    assert cooled[0, 0] > probs[0, 0]
    heated = apply_temperature(probs, 2.0)
    assert np.allclose(heated.sum(axis=1), 1.0)
    assert heated[0, 0] < probs[0, 0]


def test_apply_temperature_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="temperature"):
        apply_temperature(np.array([[0.5, 0.5]]), 0.0)
    with pytest.raises(ValueError, match="probabilities"):
        apply_temperature(np.array([0.5, 0.5]), 1.0)
    with pytest.raises(ValueError, match="finite"):
        apply_temperature(np.array([[np.nan, 1.0]]), 1.0)


def test_fit_temperature_softens_overconfident_probabilities_and_is_deterministic() -> None:
    probs = np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05]])
    labels = np.array([0, 1, 0, 1])
    fitted = fit_temperature(probs, labels)
    assert fitted["temperature"] > 1.0
    assert fitted["log_loss_after"] < fitted["log_loss_before"]
    again = fit_temperature(probs, labels)
    assert again["temperature"] == fitted["temperature"]

    both = np.array([[0.6, 0.4], [0.6, 0.4]])
    soft = fit_temperature(both, np.array([0, 1]))
    assert soft["temperature"] > 1.0
    assert soft["log_loss_after"] <= soft["log_loss_before"]


def test_fit_temperature_validates_inputs() -> None:
    with pytest.raises(ValueError, match="grid_min"):
        fit_temperature(np.array([[0.5, 0.5]]), np.array([0]), grid_min=2.0, grid_max=1.0)
    with pytest.raises(ValueError, match="n_grid"):
        fit_temperature(np.array([[0.5, 0.5]]), np.array([0]), n_grid=0)
    with pytest.raises(ValueError, match="aligned"):
        fit_temperature(np.array([[0.5, 0.5]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="no valid"):
        fit_temperature(np.array([[0.5, 0.5]]), np.array([-1]))
