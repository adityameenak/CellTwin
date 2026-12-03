r"""Prediction ahead from the filter's present state, with uncertainty.

Given the future current (and temperature) profile, an ensemble of the calibrated model
is propagated from the filter's estimate. Each member draws

* a state from the filter's Gaussian posterior (SOC, RC voltages, hysteresis, diffusion
  state, current offset), clipped to physical ranges;
* a capacity factor and a resistance factor around the filter's present corrections;
* a model-error voltage series with standard deviation :math:`\sigma_V` and correlation
  time :math:`\tau_c` (a first-order autoregression), added to the predicted voltage.

The returned quantiles are those of the ensemble. They describe **only** these sources:
the future load is taken as known, the circuit parameters other than the two factors as
exact, and the model error as Gaussian with the same size at every operating point.
Whether the bands are calibrated for a given cell has to be checked on data.

With every uncertainty zero a member reproduces
:meth:`~celltwin.models.TheveninModel.simulate`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.estimation.state_estimation import ExtendedKalmanFilter, _values
from celltwin.exceptions import ParameterError
from celltwin.models.electrical import (
    charge_transfer_overpotential,
    concentration_overpotential,
    validate_time_current,
)
from celltwin.utils.units import SECONDS_PER_HOUR


@dataclass
class PredictionResult:
    """Ensemble prediction; quantile arrays have shape ``(n_quantiles, n_times)``.

    ``cutoff_time_s`` holds, per ensemble member, the first time the discharge ends: the
    predicted voltage is at or below the cut-off, or the model can no longer supply the
    load (SOC below the OCV curve, or the discharge limiting current reached). It is NaN
    if neither happens within the profile, and None when no cut-off was given.
    ``n_undefined`` counts member-samples whose voltage is undefined (SOC outside the OCV
    curve, or the limiting current sustained).
    """

    time_s: NDArray[np.float64]
    quantiles: tuple[float, ...]
    voltage_v: NDArray[np.float64]
    soc: NDArray[np.float64]
    cutoff_voltage_v: float | None
    cutoff_time_s: NDArray[np.float64] | None
    n_undefined: int

    def to_frame(self) -> pd.DataFrame:
        """Voltage and SOC quantiles over time."""
        columns: dict[str, NDArray[np.float64]] = {"time_s": self.time_s}
        for k, q in enumerate(self.quantiles):
            columns[f"voltage_v_q{100 * q:g}"] = self.voltage_v[k]
            columns[f"soc_q{100 * q:g}"] = self.soc[k]
        return pd.DataFrame(columns)

    def fraction_reaching_cutoff(self) -> float:
        """Share of members that reach the cut-off within the profile."""
        if self.cutoff_time_s is None:
            raise ParameterError("No cutoff_voltage_v was given.")
        return float(np.mean(np.isfinite(self.cutoff_time_s)))

    def cutoff_time_quantiles(self) -> NDArray[np.float64]:
        """Quantiles of the cut-off time; infinite where the quantile is not reached."""
        if self.cutoff_time_s is None:
            raise ParameterError("No cutoff_voltage_v was given.")
        times = np.where(np.isfinite(self.cutoff_time_s), self.cutoff_time_s, np.inf)
        return np.quantile(times, self.quantiles, method="inverted_cdf")


def predict_ahead(
    estimator: ExtendedKalmanFilter,
    time_s: ArrayLike,
    current_a: ArrayLike,
    *,
    temperature_c: ArrayLike | None = None,
    n_samples: int = 500,
    seed: int = 0,
    capacity_scale_std: float = 0.0,
    resistance_scale_std: float = 0.0,
    voltage_error_std_v: float | None = None,
    error_correlation_time_s: float | None = None,
    cutoff_voltage_v: float | None = None,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
) -> PredictionResult:
    """Predict voltage and SOC over a future load, starting from the filter's estimate.

    Parameters
    ----------
    estimator
        A filter that has processed at least one sample. It is not modified.
    time_s, current_a
        Future profile. ``time_s[0]`` must be the filter's present time. If the filter
        estimates a current-sensor offset, ``current_a`` is read as that sensor would
        report it and the estimated offset is subtracted.
    temperature_c
        Cell temperature along the profile (a value per sample or a scalar), required
        if the model needs temperature.
    n_samples, seed
        Ensemble size and random seed. Memory grows as ``n_samples`` times the number
        of profile samples (about 16 bytes per product).
    capacity_scale_std, resistance_scale_std
        Standard deviations of the two correction factors.
    voltage_error_std_v, error_correlation_time_s
        Model-error voltage; default to the filter's noise model. Zero disables it.
    cutoff_voltage_v
        If given, record when each member first reaches this voltage.
    quantiles
        Quantile levels in (0, 1).
    """
    state = estimator.state
    if not np.isfinite(state.time_s):
        raise ParameterError("The filter must have processed at least one sample.")
    time, current = validate_time_current(time_s, current_a, min_samples=1)
    if abs(float(time[0]) - state.time_s) > 1e-6:
        raise ParameterError("time_s[0] must equal the filter's present time.")
    noise = estimator.noise
    sigma = noise.voltage_std_v if voltage_error_std_v is None else voltage_error_std_v
    tau = (
        noise.voltage_correlation_time_s
        if error_correlation_time_s is None
        else error_correlation_time_s
    )
    for name, value in (
        ("capacity_scale_std", capacity_scale_std),
        ("resistance_scale_std", resistance_scale_std),
        ("voltage_error_std_v", sigma),
        ("error_correlation_time_s", tau),
    ):
        if not (np.isfinite(value) and value >= 0.0):
            raise ParameterError(f"{name} must be non-negative and finite.")
    if n_samples < 1:
        raise ParameterError("n_samples must be at least 1.")
    levels = tuple(float(q) for q in quantiles)
    if not levels or any(not 0.0 < q < 1.0 for q in levels):
        raise ParameterError("quantiles must lie in (0, 1).")
    temperature: NDArray[np.float64] | None = None
    if estimator.needs_temperature:
        if temperature_c is None:
            raise ParameterError("temperature_c is required for these parameters.")
        temperature = np.array(np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape))
        if not np.all(np.isfinite(temperature)):
            raise ParameterError("temperature_c contains non-finite values.")

    parameters = estimator.parameters
    curve = estimator.ocv_curve
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    linear = estimator.current_interpolation == "linear"
    names = estimator.state_names
    # eigendecomposition tolerates the semidefinite covariances a filter produces
    eigenvalues, vectors = np.linalg.eigh(state.covariance)
    root = vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    members = state.mean + rng.standard_normal((n, len(names))) @ root.T
    soc = np.clip(members[:, 0], 0.0, 1.0)
    rc = [members[:, 1 + k].copy() for k in range(parameters.n_rc)]
    hysteresis = np.clip(members[:, names.index("h")], -1.0, 1.0) if "h" in names else None
    diffusion = members[:, names.index("x_d")].copy() if "x_d" in names else None
    bias = members[:, names.index("i_bias")] if "i_bias" in names else np.zeros(n)

    def factor(value: float, std: float) -> NDArray[np.float64]:
        if std == 0.0:
            return np.full(n, value)
        return np.clip(rng.normal(value, std, n), 0.05, None)

    capacity_scale = factor(estimator.capacity_scale, capacity_scale_std)
    resistance_scale = factor(estimator.resistance_scale, resistance_scale_std)
    assert estimator._capacity is not None
    capacity = estimator._capacity * capacity_scale
    error = sigma * rng.standard_normal(n)

    steps = time.size
    voltage = np.empty((steps, n))
    soc_path = np.empty((steps, n))
    exhausted = np.zeros((steps, n), dtype=bool)

    def terminal(k: int) -> NDArray[np.float64]:
        t = None if temperature is None else float(temperature[k])
        point = np.clip(soc, curve.soc_min, curve.soc_max)
        values = _values(parameters, point, t)
        i = current[k] - bias
        drop = values.r0 * i
        if values.exchange_current is not None:
            assert t is not None
            drop = drop + charge_transfer_overpotential(i, values.exchange_current, t)
        v = curve.evaluate_or_nan(soc) - resistance_scale * drop
        for branch in rc:
            v = v - branch
        if hysteresis is not None:
            assert values.hysteresis_v is not None
            v = v + values.hysteresis_v * hysteresis
        if diffusion is not None:
            valid = np.abs(diffusion) < 1.0
            eta = np.full(n, np.nan)
            eta[valid] = concentration_overpotential(diffusion[valid], t)  # type: ignore[arg-type]
            v = v - eta
        return v

    for k in range(steps):
        if k:
            dt = float(time[k] - time[k - 1])
            i0 = current[k - 1] - bias
            i1 = current[k] - bias
            mean_current = 0.5 * (i0 + i1) if linear else i0
            d_soc = -mean_current * dt / (SECONDS_PER_HOUR * capacity)
            mid_t = (
                None if temperature is None else float(0.5 * (temperature[k] + temperature[k - 1]))
            )
            mid = np.clip(soc + 0.5 * d_soc, curve.soc_min, curve.soc_max)
            values = _values(parameters, mid, mid_t)

            def advance(
                previous: NDArray[np.float64],
                resistance: NDArray[np.float64],
                tau_s: NDArray[np.float64],
                i0: NDArray[np.float64] = i0,
                i1: NDArray[np.float64] = i1,
                dt: float = dt,
            ) -> NDArray[np.float64]:
                x = dt / tau_s
                gain = -np.expm1(-x)
                forcing = resistance * gain * i0
                if linear:
                    ramp = np.where(
                        x > 1e-4,
                        1.0 - gain / np.maximum(x, 1e-4),
                        x / 2.0 - x**2 / 6.0 + x**3 / 24.0,
                    )
                    forcing = forcing + resistance * ramp * (i1 - i0)
                return np.exp(-x) * previous + forcing

            for j, (resistance, capacitance) in enumerate(values.branches):
                rc[j] = advance(rc[j], resistance, resistance * capacitance)
            if hysteresis is not None:
                assert values.hysteresis_rate is not None
                x = (
                    values.hysteresis_rate
                    * np.abs(mean_current)
                    * dt
                    / (SECONDS_PER_HOUR * capacity)
                )
                hysteresis = np.exp(-x) * hysteresis + np.expm1(-x) * np.sign(mean_current)
            if diffusion is not None:
                assert values.limiting_current is not None
                assert values.diffusion_time is not None
                diffusion = advance(
                    diffusion, 1.0 / values.limiting_current, values.diffusion_time
                )
            soc = soc + d_soc
            rho = float(np.exp(-dt / tau)) if tau > 0.0 else 0.0
            error = rho * error + sigma * np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
        voltage[k] = terminal(k) + error
        soc_path[k] = soc
        exhausted[k] = soc < curve.soc_min - 1e-9
        if diffusion is not None:
            exhausted[k] |= diffusion >= 1.0

    cutoff_times = None
    if cutoff_voltage_v is not None:
        with np.errstate(invalid="ignore"):
            below = (voltage <= cutoff_voltage_v) | exhausted
        first = np.argmax(below, axis=0)
        cutoff_times = np.where(below.any(axis=0), time[first], np.nan)

    undefined = int(np.sum(~np.isfinite(voltage)))
    voltage_q = np.full((len(levels), steps), np.nan)
    # a time with any undefined member has no quantile: report NaN, not a biased subset
    complete = np.isfinite(voltage).all(axis=1)
    if complete.any():
        voltage_q[:, complete] = np.quantile(voltage[complete], levels, axis=1)
    return PredictionResult(
        time_s=time,
        quantiles=levels,
        voltage_v=voltage_q,
        soc=np.quantile(soc_path, levels, axis=1),
        cutoff_voltage_v=cutoff_voltage_v,
        cutoff_time_s=cutoff_times,
        n_undefined=undefined,
    )
