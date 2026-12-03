"""Validated, self-contained JSON checkpoints for streaming EKF sessions.

A checkpoint stores the model, any online capacity/resistance corrections and the
complete recursion state, not historical measurements. Version 2 added the
corrections; version 1 files are still read, with both corrections equal to 1.
Validation never clips the mean or repairs the covariance; accepted values are restored
unchanged so splitting a stream does not change its numerical result.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celltwin.core.persistence import (
    _finite_numbers,
    _number,
    _numeric_tree,
    _object,
    _ocv_document,
    _parameter_document,
    _parameters,
    _read_json,
    _restore_ocv,
    _text,
    _write_json,
)
from celltwin.estimation.state_estimation import EKFNoise, ExtendedKalmanFilter
from celltwin.exceptions import ModelFormatError, ParameterError
from celltwin.models.temperature import TemperatureDependentParameters

CHECKPOINT_SCHEMA_VERSION = 2


def _document(estimator: ExtendedKalmanFilter) -> dict[str, Any]:
    from celltwin import __version__

    if estimator._mean is None or estimator._cov is None:
        raise ParameterError("Call reset() before saving an EKF checkpoint.")
    return {
        "format": "celltwin.ekf",
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "celltwin_version": __version__,
        "current_sign_convention": "discharge_positive",
        "model": {
            "parameters": _parameter_document(estimator.parameters),
            "ocv": _ocv_document(estimator.ocv_curve),
            "current_interpolation": estimator.current_interpolation,
        },
        "noise": asdict(estimator.noise),
        "corrections": {
            "capacity_scale": estimator.capacity_scale,
            "resistance_scale": estimator.resistance_scale,
        },
        "state": {
            "names": list(estimator.state_names),
            "mean": estimator._mean.tolist(),
            "covariance": estimator._cov.tolist(),
            "time_s": estimator._time,
            "current_a": estimator._current,
            "temperature_c": estimator._temperature,
            "capacity_ah": estimator._capacity,
            "last_voltage_update_s": estimator._last_update,
        },
    }


def _array(value: Any, shape: tuple[int, ...]) -> NDArray[np.float64]:
    if not isinstance(value, list):
        raise ModelFormatError("State arrays must be JSON lists.")
    _numeric_tree(value)
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ModelFormatError(f"State array shape {array.shape}; expected {shape}.")
    return array


def _restore(document: Any) -> ExtendedKalmanFilter:
    _finite_numbers(document)
    version = document.get("schema_version") if isinstance(document, dict) else None
    # Version 1 predates parameter corrections.
    extra = set() if type(version) is int and version == 1 else {"corrections"}
    doc = _object(
        document,
        extra
        | {
            "format",
            "schema_version",
            "celltwin_version",
            "current_sign_convention",
            "model",
            "noise",
            "state",
        },
    )
    if doc["format"] != "celltwin.ekf":
        raise ModelFormatError("Not a CellTwin EKF checkpoint.")
    if type(doc["schema_version"]) is not int or doc["schema_version"] not in (
        1,
        CHECKPOINT_SCHEMA_VERSION,
    ):
        raise ModelFormatError(f"Unsupported EKF schema_version: {doc['schema_version']!r}.")
    if doc["current_sign_convention"] != "discharge_positive":
        raise ModelFormatError("EKF checkpoints must use discharge_positive current.")
    _text(doc["celltwin_version"], nullable=False)
    model = _object(doc["model"], {"parameters", "ocv", "current_interpolation"})
    noise = _object(doc["noise"], {f.name for f in fields(EKFNoise)})
    for value in noise.values():
        _number(value)
    state = _object(
        doc["state"],
        {
            "names",
            "mean",
            "covariance",
            "time_s",
            "current_a",
            "temperature_c",
            "capacity_ah",
            "last_voltage_update_s",
        },
    )
    names = state["names"]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ModelFormatError("State names must be a list of strings.")
    estimator = ExtendedKalmanFilter(
        _parameters(model["parameters"]),
        _restore_ocv(model["ocv"]),
        EKFNoise(**noise),
        current_interpolation=model["current_interpolation"],
        current_bias="i_bias" in names,
    )
    if "corrections" in doc:
        corrections = _object(doc["corrections"], {"capacity_scale", "resistance_scale"})
        estimator.set_parameter_corrections(
            capacity_scale=_number(corrections["capacity_scale"]),
            resistance_scale=_number(corrections["resistance_scale"]),
        )
    if tuple(names) != estimator.state_names:
        raise ModelFormatError("State names/order do not match the model structure.")
    n = estimator.n_states
    mean = _array(state["mean"], (n,))
    covariance = _array(state["covariance"], (n, n))
    # Relative roundoff allowance only; never symmetrize/project the saved matrix.
    scale = max(float(np.max(np.abs(covariance))), np.finfo(float).tiny)
    tolerance = 100 * n * np.finfo(float).eps * scale
    if float(np.max(np.abs(covariance - covariance.T))) > tolerance:
        raise ModelFormatError("Covariance must be symmetric.")
    eigenvalues = np.linalg.eigvalsh(0.5 * covariance + 0.5 * covariance.T)
    if np.min(eigenvalues) < -tolerance or np.min(np.diag(covariance)) < 0:
        raise ModelFormatError("Covariance must be positive semidefinite.")
    if estimator._ih is not None and abs(mean[estimator._ih]) > 1.0:
        raise ModelFormatError("Hysteresis state must lie in [-1, 1].")

    time = state["time_s"]
    current = state["current_a"]
    temperature = state["temperature_c"]
    capacity = state["capacity_ah"]
    last_update = state["last_voltage_update_s"]
    if time is None:
        if any(value is not None for value in (current, temperature, capacity, last_update)):
            raise ModelFormatError(
                "A pre-sample prior must have null input/timing/capacity fields."
            )
        if not 0 <= mean[0] <= 1:
            raise ModelFormatError("Prior SOC must lie in [0, 1].")
        if estimator._ix is not None and abs(mean[estimator._ix]) >= 1:
            raise ModelFormatError("Prior diffusion state must lie in (-1, 1).")
    else:
        time, current, capacity = _number(time), _number(current), _number(capacity)
        if estimator.needs_temperature:
            temperature = _number(temperature)
        elif temperature is not None:
            raise ModelFormatError("This model does not store a previous temperature.")
        if last_update is not None:
            last_update = _number(last_update)
            if last_update > time:
                raise ModelFormatError(
                    "Last voltage update cannot be later than the current time."
                )
        p = estimator.parameters
        capacities = (
            p.capacities_ah if isinstance(p, TemperatureDependentParameters) else [p.capacity_ah]
        )
        if not (capacity > 0 and np.min(capacities) <= capacity <= np.max(capacities)):
            raise ModelFormatError("Saved capacity is inconsistent with the model.")
    estimator._mean, estimator._cov = mean, covariance
    estimator._time, estimator._current, estimator._temperature = time, current, temperature
    estimator._capacity, estimator._last_update = capacity, last_update
    return estimator


def load_checkpoint(path: str | Path) -> ExtendedKalmanFilter:
    """Load a validated EKF checkpoint; filesystem errors propagate unchanged."""
    try:
        return _restore(_read_json(path))
    except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Invalid EKF checkpoint: {error}") from error


def save_checkpoint(
    estimator: ExtendedKalmanFilter, path: str | Path, *, overwrite: bool = False
) -> Path:
    """Validate and atomically save a checkpoint after reset or a successful step."""
    document = _document(estimator)
    try:
        _restore(document)
        payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Cannot save invalid EKF checkpoint: {error}") from error
    return _write_json(payload, Path(path), overwrite=overwrite)
