r"""Estimation of SOC-dependent Thevenin parameters (look-up tables over SOC).

Method
------
R0, R1 and C1 are represented by their values at user-chosen SOC breakpoints and
interpolated linearly in between (:class:`~celltwin.models.SOCDependentParameters`).
The breakpoint values are estimated jointly by bounded nonlinear least squares on
terminal voltage, in log space, exactly as for the constant-parameter fit
(:mod:`celltwin.estimation.parameter_fitting`). Capacity, OCV curve and initial SOC are
known inputs.

* **Identifiability depends on excitation at each SOC.** A breakpoint is informed only
  by data whose SOC lies in the neighbouring intervals, and its R1/C1 only by current
  steps and relaxations there. Pulse tests at several SOC levels (HPPC) are the
  natural calibration data. Place breakpoints so that every interval contains excited
  data; rank-deficiency and sensitivity warnings flag those that do not.
* **Optional smoothness penalty.** ``smoothing_v > 0`` penalizes curvature of each
  estimated table over the breakpoints: the objective becomes

  .. math::

      \frac{1}{n}\sum_k r_k^2 + s^2 \sum_{\text{tables}} \sum_j
      \big(\ln p_{j-1} - 2\ln p_j + \ln p_{j+1}\big)^2

  with :math:`s` = ``smoothing_v`` [V] and :math:`n` the number of voltage samples.
  :math:`s` is therefore an RMS voltage error: a unit second difference of
  ln(parameter) costs as much as :math:`s` of RMS residual, independent of record
  length. This discourages oscillation between breakpoints where the data are weak.
  The default is 0 (no regularization). Choose :math:`s` on calibration or separate
  tuning data, never on the data used to report predictive accuracy.
* **Initialization.** By default a constant-parameter fit on the same data provides
  the starting table, so the SOC-dependent fit can only refine it.

Uncertainty and identifiability diagnostics are computed from the Jacobian of the
*data* residuals only (penalty rows excluded). They carry the same caveats as for the
constant fit: they assume i.i.d. residuals and a correct model.

Interpretation caution: with a single RC branch and no hysteresis, SOC-dependent
parameters can partly absorb errors in the OCV curve or unmodelled slow dynamics,
especially at low SOC. Treat the tables as effective model parameters and judge them
by prediction on independent data.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from celltwin.estimation.metrics import compute_error_metrics
from celltwin.estimation.parameter_fitting import (
    DEFAULT_BOUNDS,
    FitResult,
    _diagnose,
    fit_thevenin,
)
from celltwin.exceptions import (
    CellTwinWarning,
    DataQualityWarning,
    IdentifiabilityWarning,
    ParameterError,
)
from celltwin.models.electrical import (
    CircuitParameters,
    CurrentInterpolation,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
    integrate_polarization,
    integrate_soc_change,
)
from celltwin.models.ocv import OCVCurve
from celltwin.utils.arrays import validate_time_current

SOC_DEPENDENT_SYMBOLS: tuple[str, ...] = ("R0", "R1", "C1")


def breakpoint_name(symbol: str, soc: float) -> str:
    """Name of a breakpoint parameter, e.g. ``"R1@0.5"``."""
    return f"{symbol}@{soc:g}"


def _interpolation_weights(
    soc: NDArray[np.float64], breakpoints: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Left breakpoint index and weight reproducing ``np.interp`` (end values held)."""
    clipped = np.clip(soc, breakpoints[0], breakpoints[-1])
    index = np.clip(
        np.searchsorted(breakpoints, clipped, side="right") - 1, 0, breakpoints.size - 2
    )
    weight = (clipped - breakpoints[index]) / (breakpoints[index + 1] - breakpoints[index])
    return index, weight


def _second_difference_matrix(n: int) -> NDArray[np.float64]:
    matrix = np.zeros((max(n - 2, 0), n))
    for row in range(n - 2):
        matrix[row, row : row + 3] = (1.0, -2.0, 1.0)
    return matrix


def fit_thevenin_soc_dependent(
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    ocv_curve: OCVCurve,
    capacity_ah: float,
    soc_breakpoints: ArrayLike,
    *,
    initial_soc: float,
    initial_soc_source: str = "user",
    parameters: Sequence[str] = SOC_DEPENDENT_SYMBOLS,
    initial_guess: CircuitParameters | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    smoothing_v: float = 0.0,
    current_interpolation: CurrentInterpolation = "zoh",
    max_nfev: int | None = None,
    tolerance: float = 1e-8,
    rest_threshold_a: float = 1e-3,
) -> FitResult:
    """Estimate R0, R1 and/or C1 as functions of SOC.

    Parameters
    ----------
    time_s, current_a, voltage_v
        Calibration record (current positive = discharge). NaN voltage samples are
        excluded from the fit.
    ocv_curve, capacity_ah
        Known OCV-SOC curve and capacity [Ah].
    soc_breakpoints
        Strictly increasing SOC values in [0, 1] at which the tables are defined.
    initial_soc
        SOC at the first sample (required; not estimated here).
    initial_soc_source
        Provenance label stored in the result.
    parameters
        Symbols tabulated and estimated: any subset of ``("R0", "R1", "C1")``. The
        others are held fixed at the initial-guess table.
    initial_guess
        Starting values. ``None`` runs a constant-parameter fit first;
        :class:`TheveninParameters` is broadcast to all breakpoints;
        :class:`SOCDependentParameters` is resampled onto ``soc_breakpoints``.
    bounds
        ``{symbol: (lower, upper)}`` applied to every breakpoint; defaults to
        :data:`~celltwin.estimation.DEFAULT_BOUNDS`.
    smoothing_v
        RMS-voltage-equivalent weight [V] of the second-difference penalty on
        ln(parameter), independent of record length (0 = none); see module docs.
    current_interpolation
        ``"zoh"`` or ``"linear"``.
    max_nfev, tolerance
        Optimizer settings (:func:`scipy.optimize.least_squares`).
    rest_threshold_a
        Passed to the initializing constant-parameter fit.

    Returns
    -------
    FitResult
        ``parameters`` is a :class:`SOCDependentParameters`; ``estimates`` are keyed by
        breakpoint name (e.g. ``"R1@0.5"``).
    """
    time, current = validate_time_current(time_s, current_a)
    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.shape != time.shape:
        raise ParameterError("voltage_v must have the same length as time_s.")
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        raise ParameterError("capacity_ah must be positive and finite.")
    symbols = tuple(parameters)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ParameterError("parameters must be a non-empty set of unique symbols.")
    unknown = [s for s in symbols if s not in SOC_DEPENDENT_SYMBOLS]
    if unknown:
        raise ParameterError(
            f"Unknown parameter(s) {unknown}; SOC-dependent fitting supports "
            f"{list(SOC_DEPENDENT_SYMBOLS)} (initial SOC must be supplied)."
        )
    if not np.isfinite(smoothing_v) or smoothing_v < 0:
        raise ParameterError("smoothing_v must be non-negative.")
    if not np.isfinite(initial_soc) or not 0.0 <= initial_soc <= 1.0:
        raise ParameterError("initial_soc must lie in [0, 1].")
    breakpoints = np.asarray(soc_breakpoints, dtype=float)
    n_breakpoints = breakpoints.size

    all_bounds = {s: DEFAULT_BOUNDS[s] for s in SOC_DEPENDENT_SYMBOLS}
    for key, pair in (bounds or {}).items():
        if key not in SOC_DEPENDENT_SYMBOLS:
            raise ParameterError(f"Unknown parameter {key!r} in bounds.")
        all_bounds[key] = (float(pair[0]), float(pair[1]))
    for symbol in symbols:
        low, high = all_bounds[symbol]
        if not 0 < low < high:
            raise ParameterError(f"Bounds of {symbol} must satisfy 0 < lower < upper.")

    valid = np.isfinite(voltage)
    n_data = int(valid.sum())
    n_params = len(symbols) * n_breakpoints
    if n_data <= n_params:
        raise ParameterError(f"Only {n_data} finite voltage samples for {n_params} parameters.")
    if not valid.all():
        warnings.warn(
            f"{int((~valid).sum())} sample(s) with missing voltage are excluded from the fit.",
            DataQualityWarning,
            stacklevel=2,
        )

    soc = initial_soc + integrate_soc_change(time, current, capacity_ah, current_interpolation)
    if not np.all(ocv_curve.contains(soc)):
        raise ParameterError(
            f"With initial SOC {initial_soc:.4f} and capacity {capacity_ah} Ah the SOC "
            f"trajectory spans {soc.min():.4f} to {soc.max():.4f}, outside the OCV domain "
            f"[{ocv_curve.soc_min:g}, {ocv_curve.soc_max:g}]."
        )
    ocv = ocv_curve(soc)

    notes: list[str] = []
    if initial_guess is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CellTwinWarning)
            base = fit_thevenin(
                time,
                current,
                voltage,
                ocv_curve,
                capacity_ah,
                initial_soc=initial_soc,
                current_interpolation=current_interpolation,
                rest_threshold_a=rest_threshold_a,
            ).parameters
        start = SOCDependentParameters.from_constant(base, breakpoints)
        notes.append("initial tables from a constant-parameter fit on the same data")
        user_guess = False
    elif isinstance(initial_guess, TheveninParameters):
        start = SOCDependentParameters.from_constant(initial_guess, breakpoints)
        user_guess = True
    elif isinstance(initial_guess, SOCDependentParameters):
        start = initial_guess.resampled(breakpoints)
        user_guess = True
    else:
        raise ParameterError(
            "initial_guess must be TheveninParameters, SOCDependentParameters or None."
        )
    start = start.with_values(capacity_ah=capacity_ah)

    tables = {s: start.get(s) for s in SOC_DEPENDENT_SYMBOLS}
    for symbol in symbols:
        low, high = all_bounds[symbol]
        if user_guess and (np.any(tables[symbol] < low) or np.any(tables[symbol] > high)):
            raise ParameterError(
                f"Initial guess for {symbol} lies outside its bounds [{low:g}, {high:g}]."
            )
        tables[symbol] = np.clip(tables[symbol], low, high)

    names = tuple(breakpoint_name(s, b) for s in symbols for b in breakpoints)
    x0 = np.concatenate([np.log(tables[s]) for s in symbols])
    lower = np.concatenate([np.full(n_breakpoints, np.log(all_bounds[s][0])) for s in symbols])
    upper = np.concatenate([np.full(n_breakpoints, np.log(all_bounds[s][1])) for s in symbols])

    sample_index, sample_weight = _interpolation_weights(soc, breakpoints)
    interval_index, interval_weight = _interpolation_weights(
        0.5 * (soc[:-1] + soc[1:]), breakpoints
    )
    second_difference = _second_difference_matrix(n_breakpoints)
    penalty_weight = smoothing_v * np.sqrt(n_data)  # makes smoothing_v an RMS-voltage scale
    measured = voltage[valid]

    def tables_of(x: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        result = dict(tables)
        for k, symbol in enumerate(symbols):
            result[symbol] = np.exp(x[k * n_breakpoints : (k + 1) * n_breakpoints])
        return result

    def lerp(table, index, weight):  # type: ignore[no-untyped-def]
        return table[index] * (1.0 - weight) + table[index + 1] * weight

    def predict(t: Mapping[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        r0 = lerp(t["R0"], sample_index, sample_weight)
        r1 = lerp(t["R1"], interval_index, interval_weight)
        c1 = lerp(t["C1"], interval_index, interval_weight)
        polarization = integrate_polarization(time, current, r1, c1, 0.0, current_interpolation)
        return ocv - current * r0 - polarization

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        data = predict(tables_of(x))[valid] - measured
        if smoothing_v > 0 and second_difference.size:
            penalty = [
                penalty_weight
                * (second_difference @ x[k * n_breakpoints : (k + 1) * n_breakpoints])
                for k in range(len(symbols))
            ]
            return np.concatenate([data, *penalty])
        return data

    solution = least_squares(
        residuals,
        x0,
        bounds=(lower, upper),
        method="trf",
        jac="2-point",
        ftol=tolerance,
        xtol=tolerance,
        gtol=tolerance,
        max_nfev=max_nfev,
    )
    if not solution.success:
        warnings.warn(
            f"Optimizer did not converge: {solution.message}", CellTwinWarning, stacklevel=2
        )
    if smoothing_v > 0:
        notes.append(f"smoothness penalty {smoothing_v:g} V on second differences of ln(p)")

    final = tables_of(solution.x)
    fitted = SOCDependentParameters(
        breakpoints, final["R0"], final["R1"], final["C1"], capacity_ah=capacity_ah
    )
    values = {
        breakpoint_name(s, b): float(v)
        for s in symbols
        for b, v in zip(breakpoints, final[s], strict=True)
    }
    initial = {
        breakpoint_name(s, b): float(v)
        for s in symbols
        for b, v in zip(breakpoints, tables[s], strict=True)
    }
    bounds_by_name = {breakpoint_name(s, b): all_bounds[s] for s in symbols for b in breakpoints}
    estimates, diagnostics = _diagnose(
        names=names,
        x=solution.x,
        jacobian=np.atleast_2d(solution.jac)[:n_data],
        residual=np.asarray(solution.fun)[:n_data],
        lower=lower,
        upper=upper,
        values=values,
        initial=initial,
        bounds=bounds_by_name,
        time=time,
        log_names=frozenset(names),
        tau_s=fitted.tau1_s if ("R1" in symbols or "C1" in symbols) else None,
    )
    for text in diagnostics.warnings:
        warnings.warn(text, IdentifiabilityWarning, stacklevel=2)

    simulation = TheveninModel(
        fitted, ocv_curve, current_interpolation=current_interpolation
    ).simulate(time, current, initial_soc, on_limit="ignore")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        metrics = compute_error_metrics(voltage, simulation.terminal_voltage_v)

    return FitResult(
        parameters=fitted,
        initial_soc=float(initial_soc),
        initial_soc_source=initial_soc_source,
        estimates=estimates,
        fixed_parameters={
            breakpoint_name(s, b): float(v)
            for s in SOC_DEPENDENT_SYMBOLS
            if s not in symbols
            for b, v in zip(breakpoints, final[s], strict=True)
        },
        metrics=metrics,
        diagnostics=diagnostics,
        simulation=simulation,
        measured_voltage_v=voltage,
        success=bool(solution.success),
        status=int(solution.status),
        message=str(solution.message),
        n_function_evaluations=int(solution.nfev),
        optimality=float(solution.optimality),
        current_interpolation=current_interpolation,
        notes=notes,
    )
