"""Estimate lumped thermal parameters from a measured temperature record."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from celltwin.estimation.parameter_fitting import (
    IdentifiabilityDiagnostics,
    ParameterEstimate,
    _diagnose,
)
from celltwin.exceptions import IdentifiabilityWarning, ParameterError
from celltwin.models.electrical import CurrentInterpolation, integrate_soc_change
from celltwin.models.ocv import OCVCurve
from celltwin.models.thermal import ThermalParameters, heat_generation_w, simulate_temperature
from celltwin.utils.arrays import validate_time_current

THERMAL_UNITS = {"CTH": "J/K", "RTH": "K/W"}
DEFAULT_THERMAL_BOUNDS = {"CTH": (1.0, 1e6), "RTH": (1e-2, 1e3)}
_DEFAULT_GUESS = {"CTH": 50.0, "RTH": 10.0}


def measured_heat_w(
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    ocv_curve: OCVCurve,
    *,
    capacity_ah: float,
    initial_soc: float,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """Irreversible heat [W] of a measured record, with SOC from coulomb counting.

    Raises ``ParameterError`` if SOC leaves the OCV curve or voltage is missing, since
    the heat would be undefined there.
    """
    time, current = validate_time_current(time_s, current_a, min_samples=2)
    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.shape != time.shape:
        raise ParameterError("voltage_v must have the same length as time_s.")
    if not (np.isfinite(capacity_ah) and capacity_ah > 0.0):
        raise ParameterError("capacity_ah must be positive and finite.")
    soc = initial_soc + integrate_soc_change(time, current, capacity_ah, interpolation)
    heat = heat_generation_w(current, voltage, ocv_curve.evaluate_or_nan(soc))
    if not np.all(np.isfinite(heat)):
        raise ParameterError(
            "Heat is undefined at some samples (missing voltage, or SOC outside the OCV curve)."
        )
    return heat


@dataclass
class ThermalFitResult:
    """Outcome of :func:`fit_thermal`.

    ``temperature_c`` is the simulated temperature on the calibration record, so
    ``rmse_k`` is goodness of fit, not predictive accuracy. Standard errors assume
    independent residuals; temperature residuals are not, so they are too small.
    """

    parameters: ThermalParameters
    estimates: dict[str, ParameterEstimate]
    diagnostics: IdentifiabilityDiagnostics
    temperature_c: NDArray[np.float64]
    rmse_k: float
    success: bool
    message: str


def fit_thermal(
    time_s: ArrayLike,
    heat_w: ArrayLike,
    temperature_c: ArrayLike,
    *,
    ambient_c: ArrayLike,
    initial_temperature_c: float | None = None,
    initial_guess: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    interpolation: CurrentInterpolation = "zoh",
) -> ThermalFitResult:
    """Fit heat capacity and thermal resistance to a measured temperature.

    Parameters
    ----------
    time_s, heat_w
        Sample times and heat generation, e.g. from :func:`measured_heat_w`.
    temperature_c
        Measured cell temperature [degC]. NaN samples are left out of the fit.
    ambient_c
        Surrounding temperature [degC]. It must be supplied; it is not estimated.
    initial_temperature_c
        Defaults to the first measured temperature.
    initial_guess, bounds
        By symbol, ``"CTH"`` [J/K] and ``"RTH"`` [K/W].

    Notes
    -----
    :math:`R_{th}` is set by how far the temperature rises under sustained heating and
    :math:`C_{th}` by how fast it moves. A record with little heating, or much shorter
    than the thermal time constant, cannot separate them; the diagnostics say so.
    """
    time, heat = validate_time_current(time_s, heat_w, min_samples=10)
    measured = np.asarray(temperature_c, dtype=float)
    if measured.shape != time.shape:
        raise ParameterError("temperature_c must have the same length as time_s.")
    used = np.isfinite(measured)
    if used.sum() < 10:
        raise ParameterError("At least ten finite temperatures are required.")
    if initial_temperature_c is None:
        if not used[0]:
            raise ParameterError("The first temperature is missing; pass initial_temperature_c.")
        initial_temperature_c = float(measured[0])
    names = ("CTH", "RTH")
    limits = {**DEFAULT_THERMAL_BOUNDS, **dict(bounds or {})}
    given = dict(initial_guess or {})
    if set(limits) - set(names) or set(given) - set(names):
        raise ParameterError("Thermal symbols are CTH and RTH.")
    guess: dict[str, float] = {}
    for name in names:
        low, high = limits[name]
        if not 0.0 < low < high:
            raise ParameterError(f"Bounds of {name} must satisfy 0 < low < high.")
        # only a guess the caller gave can be wrong; the default one moves inside
        guess[name] = given.get(name, float(np.clip(_DEFAULT_GUESS[name], low, high)))
        if not low <= guess[name] <= high:
            raise ParameterError(f"Initial {name} lies outside its bounds.")

    def simulate(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return simulate_temperature(
            time,
            heat,
            ThermalParameters(float(np.exp(x[0])), float(np.exp(x[1]))),
            ambient_c=ambient_c,
            initial_temperature_c=initial_temperature_c,
            interpolation=interpolation,
        )

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (simulate(x) - measured)[used]

    lower = np.log([limits[n][0] for n in names])
    upper = np.log([limits[n][1] for n in names])
    solution = least_squares(
        residuals, np.log([guess[n] for n in names]), bounds=(lower, upper), x_scale=1.0
    )
    values = {name: float(np.exp(v)) for name, v in zip(names, solution.x, strict=True)}
    estimates, diagnostics = _diagnose(
        names=names,
        x=solution.x,
        jacobian=solution.jac,
        residual=solution.fun,
        lower=lower,
        upper=upper,
        values=values,
        initial=guess,
        bounds=limits,
        time=time,
        log_names=frozenset(names),
        tau_s=None,
        units=THERMAL_UNITS,
        response=("temperature", 1e3, "mK"),
    )
    parameters = ThermalParameters(values["CTH"], values["RTH"])
    if parameters.time_constant_s > 0.5 * (time[-1] - time[0]):
        diagnostics.warnings.append(
            f"The thermal time constant ({parameters.time_constant_s:.3g} s) exceeds half "
            "the record length; the temperature response is not fully observed."
        )
    for message in diagnostics.warnings:
        warnings.warn(message, IdentifiabilityWarning, stacklevel=2)
    simulated = simulate(solution.x)
    return ThermalFitResult(
        parameters=parameters,
        estimates=estimates,
        diagnostics=diagnostics,
        temperature_c=simulated,
        rmse_k=float(np.sqrt(np.mean((simulated - measured)[used] ** 2))),
        success=bool(solution.success),
        message=str(solution.message),
    )
