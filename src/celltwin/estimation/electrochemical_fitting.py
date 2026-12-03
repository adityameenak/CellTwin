"""Fitting an adapted electrochemical model: OCV balancing, then dynamic factors.

Two steps, because they use different data:

1. :func:`fit_stoichiometry_window` matches the open-circuit voltage of the parameter
   set's electrode potentials to a measured OCV curve.
2. :func:`fit_electrochemical` then adjusts a series resistance and factors on kinetic
   and transport properties to a dynamic record.

Neither identifies material properties. Different windows or factors can give nearly
the same terminal voltage, and a factor will absorb whatever else is wrong. Read the
diagnostics.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping, Sequence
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
from celltwin.models.electrochemical import (
    ElectrochemicalModel,
    ElectrochemicalParameters,
    StoichiometryWindow,
)
from celltwin.models.ocv import OCVCurve

WINDOW_NAMES = ("X0", "X100", "Y0", "Y100")

#: Fitting symbol -> field of ElectrochemicalParameters
ELECTROCHEMICAL_SYMBOLS = {
    "R_CONTACT": "contact_resistance_ohm",
    "DS_N": "negative_diffusivity_scale",
    "DS_P": "positive_diffusivity_scale",
    "J0_N": "negative_exchange_current_scale",
    "J0_P": "positive_exchange_current_scale",
    "DE": "electrolyte_diffusivity_scale",
}
ELECTROCHEMICAL_UNITS = dict.fromkeys(ELECTROCHEMICAL_SYMBOLS, "-") | {"R_CONTACT": "ohm"}
DEFAULT_ELECTROCHEMICAL_BOUNDS = {
    "R_CONTACT": (1e-5, 0.2),
    "DS_N": (1e-2, 1e2),
    "DS_P": (1e-2, 1e2),
    "J0_N": (1e-2, 1e2),
    "J0_P": (1e-2, 1e2),
    "DE": (1e-1, 1e1),
}
#: residual [V] for samples the solver did not reach, so that stopping early is penalised
UNREACHED_RESIDUAL_V = 1.0


@dataclass
class WindowFitResult:
    """Fitted stoichiometry window and how well its OCV matches."""

    window: StoichiometryWindow
    estimates: dict[str, ParameterEstimate]
    diagnostics: IdentifiabilityDiagnostics
    soc: NDArray[np.float64]
    ocv_v: NDArray[np.float64]
    rmse_v: float
    success: bool


@dataclass
class ElectrochemicalFitResult:
    """Fitted adjustments; ``completed`` is False if the fitted model stops early."""

    parameters: ElectrochemicalParameters
    estimates: dict[str, ParameterEstimate]
    diagnostics: IdentifiabilityDiagnostics
    predicted_voltage_v: NDArray[np.float64]
    rmse_v: float
    completed: bool
    success: bool
    message: str

    def summary(self) -> str:
        """Table of estimates and warnings."""
        lines = [f"  {'parameter':<12}{'estimate':>12}{'std. error':>13}  unit"]
        for e in self.estimates.values():
            flag = "  AT BOUND" if e.at_bound else ""
            lines.append(
                f"  {e.name:<12}{e.value:>12.4g}{e.standard_error:>13.3g}  {e.unit}{flag}"
            )
        lines.append(f"  RMSE on the fitted data: {1e3 * self.rmse_v:.1f} mV")
        lines.extend(f"  warning: {text}" for text in self.diagnostics.warnings)
        return "\n".join(lines)


def _warn(diagnostics: IdentifiabilityDiagnostics) -> None:
    for message in diagnostics.warnings:
        warnings.warn(message, IdentifiabilityWarning, stacklevel=3)


def fit_stoichiometry_window(
    model: ElectrochemicalModel,
    ocv_curve: OCVCurve,
    *,
    soc: ArrayLike | None = None,
    initial: StoichiometryWindow | None = None,
) -> WindowFitResult:
    """Fit the window so the model's OCV matches a measured curve.

    Parameters
    ----------
    model
        Supplies the electrode potentials (and the starting window).
    ocv_curve
        Measured OCV against SOC.
    soc
        SOC values to match; 101 points over the curve's range by default.
    initial
        Starting window; the model's by default.
    """
    if soc is None:
        low, high = float(ocv_curve.soc[0]), float(ocv_curve.soc[-1])
        soc = np.linspace(max(low, 0.0), min(high, 1.0), 101)
    z = np.asarray(soc, dtype=float)
    target = np.asarray(ocv_curve(z), dtype=float)
    if z.ndim != 1 or z.size <= 4 or not np.all(np.isfinite(target)):
        raise ParameterError("At least five SOC values inside the OCV curve are required.")
    start = initial or model.window
    guess = np.array([start.x0, start.x100, start.y0, start.y100])
    lower, upper = np.zeros(4), np.ones(4)
    trial = copy.copy(model)

    def residuals(v: NDArray[np.float64]) -> NDArray[np.float64]:
        x0, x100, y0, y100 = (float(a) for a in v)
        if not (x0 < x100 and y100 < y0):
            return np.full(z.shape, 10.0)
        trial.window = StoichiometryWindow(x0, x100, y0, y100)
        return np.asarray(trial.ocv(z) - target)

    solution = least_squares(residuals, guess, bounds=(lower, upper), diff_step=1e-6)
    values = dict(zip(WINDOW_NAMES, (float(v) for v in solution.x), strict=True))
    estimates, diagnostics = _diagnose(
        names=WINDOW_NAMES,
        x=solution.x,
        jacobian=solution.jac,
        residual=solution.fun,
        lower=lower,
        upper=upper,
        values=values,
        initial=dict(zip(WINDOW_NAMES, (float(v) for v in guess), strict=True)),
        bounds=dict.fromkeys(WINDOW_NAMES, (0.0, 1.0)),
        time=np.zeros(1),
        log_names=frozenset(),
        tau_s=None,
        units=dict.fromkeys(WINDOW_NAMES, "-"),
        response=("OCV", 1e3, "mV"),
    )
    _warn(diagnostics)
    window = StoichiometryWindow(*(values[n] for n in WINDOW_NAMES))
    trial.window = window
    return WindowFitResult(
        window=window,
        estimates=estimates,
        diagnostics=diagnostics,
        soc=z,
        ocv_v=trial.ocv(z),
        rmse_v=float(np.sqrt(np.mean(solution.fun**2))),
        success=bool(solution.success),
    )


def fit_electrochemical(
    model: ElectrochemicalModel,
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    *,
    initial_soc: float,
    temperature_c: float = 25.0,
    current_step_s: float | None = None,
    estimate: Sequence[str] = ("R_CONTACT", "DS_N", "DS_P", "J0_N"),
    initial_guess: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    max_evaluations: int = 100,
) -> ElectrochemicalFitResult:
    """Fit a series resistance and property factors to a record's voltage.

    The record must start relaxed. ``estimate`` names symbols from
    :data:`ELECTROCHEMICAL_SYMBOLS`; the others keep the model's values. All are fitted
    on a logarithmic scale. Each trial is a full solve, so expect minutes for a long
    record. Samples with NaN voltage are ignored.
    """
    names = tuple(estimate)
    if not names or len(set(names)) != len(names) or set(names) - set(ELECTROCHEMICAL_SYMBOLS):
        raise ParameterError(
            f"estimate must name distinct symbols from {list(ELECTROCHEMICAL_SYMBOLS)}."
        )
    if model.model == "SPM" and "DE" in names:
        raise ParameterError("The SPM has no electrolyte dynamics; DE cannot be estimated.")
    limits = {n: DEFAULT_ELECTROCHEMICAL_BOUNDS[n] for n in names}
    for name, pair in (bounds or {}).items():
        if name not in limits:
            raise ParameterError(f"Bounds given for {name}, which is not estimated.")
        limits[name] = pair
    guess: dict[str, float] = {}
    for name in names:
        low, high = limits[name]
        if not 0.0 < low < high:
            raise ParameterError(f"Invalid bounds for {name}.")
        given = (initial_guess or {}).get(name)
        value = getattr(model.parameters, ELECTROCHEMICAL_SYMBOLS[name])
        if given is not None:
            value = given
        elif name == "R_CONTACT" and value == 0.0:
            value = float(np.clip(0.01, low, high))
        if not low <= value <= high:
            raise ParameterError(f"Initial {name} = {value:g} lies outside its bounds.")
        guess[name] = float(value)

    measured = np.asarray(voltage_v, dtype=float)
    run = model.prepare(
        time_s,
        current_a,
        initial_soc,
        temperature_c=temperature_c,
        current_step_s=current_step_s,
    )
    if measured.shape != np.shape(time_s):
        raise ParameterError("voltage_v must have the same length as time_s.")
    mask = np.isfinite(measured)
    if mask.sum() <= len(names):
        raise ParameterError("Too few voltage samples.")

    def parameters(x: NDArray[np.float64]) -> ElectrochemicalParameters:
        changes = {
            ELECTROCHEMICAL_SYMBOLS[n]: float(np.exp(v)) for n, v in zip(names, x, strict=True)
        }
        return model.parameters.with_values(**changes)

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        error = run(parameters(x)).terminal_voltage_v[mask] - measured[mask]
        return np.where(np.isfinite(error), error, UNREACHED_RESIDUAL_V)

    lower = np.log([limits[n][0] for n in names])
    upper = np.log([limits[n][1] for n in names])
    start = np.log([guess[n] for n in names])
    solution = least_squares(
        residuals,
        start,
        bounds=(lower, upper),
        diff_step=1e-3,
        max_nfev=max_evaluations,
    )
    fitted = parameters(solution.x)
    final = run(fitted)
    values = {n: float(getattr(fitted, ELECTROCHEMICAL_SYMBOLS[n])) for n in names}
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
        time=np.zeros(1),
        log_names=frozenset(names),
        tau_s=None,
        units=ELECTROCHEMICAL_UNITS,
    )
    if not final.completed:
        diagnostics.warnings.insert(
            0,
            f"The fitted model stops before the end of the record ({final.termination}); the "
            "estimates are distorted by the penalty for the unreached samples.",
        )
    _warn(diagnostics)
    reached = mask & np.isfinite(final.terminal_voltage_v)
    error = final.terminal_voltage_v[reached] - measured[reached]
    return ElectrochemicalFitResult(
        parameters=fitted,
        estimates=estimates,
        diagnostics=diagnostics,
        predicted_voltage_v=final.terminal_voltage_v,
        rmse_v=float(np.sqrt(np.mean(error**2))) if error.size else np.nan,
        completed=final.completed,
        success=bool(solution.success),
        message=str(solution.message),
    )
