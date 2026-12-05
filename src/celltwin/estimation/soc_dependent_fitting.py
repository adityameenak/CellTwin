r"""Estimation of SOC-dependent Thevenin parameters (look-up tables over SOC).

Method
------
Circuit elements (R0, R1, C1 and, with a second branch, R2, C2) are represented by their
values at user-chosen SOC breakpoints and interpolated linearly in between
(:class:`~celltwin.models.SOCDependentParameters`).
The breakpoint values are estimated jointly by bounded nonlinear least squares on
terminal voltage, in log space, exactly as for the constant-parameter fit
(:mod:`celltwin.estimation.parameter_fitting`). Hysteresis parameters (M, GAMMA), if
present, are estimated as scalars together with the tables. Capacity, OCV curve, initial
SOC and initial hysteresis state are known inputs.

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
  Curvature does not penalize a steady slope, so a table can still run away towards
  the ends of the SOC range, where data are often thin. ``smoothing_order=1``
  penalizes the differences :math:`\ln p_{j+1} - \ln p_j` instead: a breakpoint the
  data do not inform then takes its neighbours' value, at the price of flattening real
  variation. Neither penalty accounts for uneven breakpoint spacing.
  The default is 0 (no regularization). Choose :math:`s` on calibration or separate
  tuning data, never on the data used to report predictive accuracy.
* **Initialization.** By default a constant-parameter fit on the same data provides
  the starting table, so the SOC-dependent fit can only refine it.

Uncertainty and identifiability diagnostics are computed from the Jacobian of the
*data* residuals only (penalty rows excluded). They carry the same caveats as for the
constant fit: they assume i.i.d. residuals and a correct model.

Interpretation caution: if the model structure lacks a mechanism (e.g. a single RC
branch without hysteresis), SOC-dependent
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
    _check_branch_order,
    _diagnose,
    fit_thevenin,
    limiting_current_floor,
)
from celltwin.exceptions import (
    CellTwinWarning,
    DataQualityWarning,
    IdentifiabilityWarning,
    ParameterError,
)
from celltwin.models.electrical import (
    CIRCUIT_SYMBOLS,
    SCALAR_PARAMETER_SYMBOLS,
    CircuitParameters,
    CurrentInterpolation,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
    charge_transfer_overpotential,
    concentration_overpotential,
    integrate_diffusion_state,
    integrate_hysteresis,
    integrate_polarization,
    integrate_soc_change,
)
from celltwin.models.ocv import OCVCurve
from celltwin.utils.arrays import validate_time_current

SOC_DEPENDENT_SYMBOLS: tuple[str, ...] = CIRCUIT_SYMBOLS
"""Circuit elements that can be tabulated over SOC (R0, R1, C1, R2, C2)."""

SCALAR_SYMBOLS: tuple[str, ...] = SCALAR_PARAMETER_SYMBOLS
"""Parameters always estimated as scalars (M, GAMMA, I0, ILIM, TAUD)."""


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


def _difference_matrix(n: int, order: int) -> NDArray[np.float64]:
    """Rows taking the ``order``-th (1 or 2) differences of ``n`` values."""
    stencil = (-1.0, 1.0) if order == 1 else (1.0, -2.0, 1.0)
    matrix = np.zeros((max(n - order, 0), n))
    for row in range(n - order):
        matrix[row, row : row + order + 1] = stencil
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
    parameters: Sequence[str] = ("R0", "R1", "C1"),
    initial_guess: CircuitParameters | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    smoothing_v: float = 0.0,
    smoothing_order: int = 2,
    current_interpolation: CurrentInterpolation = "zoh",
    max_nfev: int | None = None,
    tolerance: float = 1e-8,
    rest_threshold_a: float = 1e-3,
    initial_hysteresis: float = 0.0,
    temperature_c: ArrayLike | float | None = None,
) -> FitResult:
    """Estimate circuit elements as functions of SOC (hysteresis and I0 as scalars).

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
        Symbols to estimate. Circuit elements (``"R0"``, ``"R1"``, ``"C1"``, ``"R2"``,
        ``"C2"``) are tabulated over SOC; hysteresis parameters (``"M"``, ``"GAMMA"``)
        are estimated as scalars. Everything else is held at the initial guess.
    initial_guess
        Starting values and model structure. ``None`` runs a constant-parameter fit of
        the structure implied by ``parameters`` (a second RC branch if R2/C2 are
        listed, hysteresis if M/GAMMA are listed). :class:`TheveninParameters` is
        broadcast to all breakpoints; :class:`SOCDependentParameters` is resampled.
    bounds
        ``{symbol: (lower, upper)}`` applied to every breakpoint (or the scalar);
        defaults to :data:`~celltwin.estimation.DEFAULT_BOUNDS`.
    smoothing_v
        RMS-voltage-equivalent weight [V] of the difference penalty on ln(parameter)
        for each table, independent of record length (0 = none).
    smoothing_order
        2 (default) penalizes curvature over the breakpoints; 1 penalizes the
        differences between neighbouring breakpoints.
    current_interpolation
        ``"zoh"`` or ``"linear"``.
    max_nfev, tolerance
        Optimizer settings (:func:`scipy.optimize.least_squares`).
    rest_threshold_a
        Passed to the initializing constant-parameter fit.
    initial_hysteresis
        Hysteresis state at the first sample in [-1, 1] (used only with hysteresis).
    temperature_c
        Cell temperature [degC]; required when the model includes ``I0``.

    Returns
    -------
    FitResult
        ``parameters`` is a :class:`SOCDependentParameters`; table estimates are keyed
        by breakpoint name (e.g. ``"R1@0.5"``), scalar estimates by symbol.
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
    allowed = SOC_DEPENDENT_SYMBOLS + SCALAR_SYMBOLS
    unknown = [s for s in symbols if s not in allowed]
    if unknown:
        raise ParameterError(
            f"Unknown parameter(s) {unknown}; SOC-dependent fitting supports {list(allowed)} "
            "(initial SOC must be supplied)."
        )
    if not np.isfinite(smoothing_v) or smoothing_v < 0:
        raise ParameterError("smoothing_v must be non-negative.")
    if smoothing_order not in (1, 2):
        raise ParameterError("smoothing_order must be 1 or 2.")
    if not np.isfinite(initial_soc) or not 0.0 <= initial_soc <= 1.0:
        raise ParameterError("initial_soc must lie in [0, 1].")
    if not np.isfinite(initial_hysteresis) or not -1.0 <= initial_hysteresis <= 1.0:
        raise ParameterError("initial_hysteresis must lie in [-1, 1].")
    breakpoints = np.asarray(soc_breakpoints, dtype=float)
    n_breakpoints = breakpoints.size

    all_bounds = {s: DEFAULT_BOUNDS[s] for s in allowed}
    all_bounds["ILIM"] = (
        max(DEFAULT_BOUNDS["ILIM"][0], limiting_current_floor(current)),
        DEFAULT_BOUNDS["ILIM"][1],
    )
    for key, pair in (bounds or {}).items():
        if key not in allowed:
            raise ParameterError(f"Unknown parameter {key!r} in bounds.")
        all_bounds[key] = (float(pair[0]), float(pair[1]))
    for symbol in symbols:
        low, high = all_bounds[symbol]
        if not 0 < low < high:
            raise ParameterError(f"Bounds of {symbol} must satisfy 0 < lower < upper.")

    table_symbols = tuple(s for s in symbols if s in SOC_DEPENDENT_SYMBOLS)
    scalar_symbols = tuple(s for s in symbols if s in SCALAR_SYMBOLS)
    valid = np.isfinite(voltage)
    n_data = int(valid.sum())
    n_params = len(table_symbols) * n_breakpoints + len(scalar_symbols)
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
            f"trajectory spans {np.min(soc):.4f} to {np.max(soc):.4f}, outside the OCV domain "
            f"[{ocv_curve.soc_min:g}, {ocv_curve.soc_max:g}]."
        )
    ocv = ocv_curve(soc)

    notes: list[str] = []
    if initial_guess is None:
        structure = ["R0", "R1", "C1"]
        if set(symbols) & {"R2", "C2"}:
            structure += ["R2", "C2"]
        if set(symbols) & {"M", "GAMMA"}:
            structure += ["M", "GAMMA"]
        if "I0" in symbols:
            structure += ["I0"]
        if set(symbols) & {"ILIM", "TAUD"}:
            structure += ["ILIM", "TAUD"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CellTwinWarning)
            base = fit_thevenin(
                time,
                current,
                voltage,
                ocv_curve,
                capacity_ah,
                parameters=structure,
                initial_soc=initial_soc,
                current_interpolation=current_interpolation,
                rest_threshold_a=rest_threshold_a,
                initial_hysteresis=initial_hysteresis,
                temperature_c=temperature_c,
            ).parameters
        assert isinstance(base, TheveninParameters)
        start = SOCDependentParameters.from_constant(base, breakpoints)
        notes.append("initial values from a constant-parameter fit on the same data")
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
    missing = [s for s in symbols if s not in start.symbols]
    if missing:
        raise ParameterError(
            f"initial_guess has no value for {missing}; include the element in the guess "
            "(or pass initial_guess=None)."
        )
    has_rc2 = start.n_rc == 2
    has_hysteresis = start.has_hysteresis
    has_charge_transfer = start.has_charge_transfer
    has_concentration = start.has_concentration
    cell_temperature = None
    if has_charge_transfer or has_concentration:
        if temperature_c is None:
            raise ParameterError(
                "temperature_c is required when the model includes the Butler-Volmer term "
                "(I0) or the concentration overpotential (ILIM, TAUD)."
            )
        cell_temperature = np.array(
            np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape)
        )

    tables = {s: np.asarray(start.get(s)) for s in SOC_DEPENDENT_SYMBOLS if s in start.symbols}
    scalars = {s: float(start.get(s)) for s in SCALAR_SYMBOLS if s in start.symbols}  # type: ignore[arg-type]
    for symbol in symbols:
        low, high = all_bounds[symbol]
        values_now = tables[symbol] if symbol in tables else np.array([scalars[symbol]])
        if user_guess and (np.any(values_now < low) or np.any(values_now > high)):
            raise ParameterError(
                f"Initial guess for {symbol} lies outside its bounds [{low:g}, {high:g}]."
            )
        if symbol in tables:
            tables[symbol] = np.clip(tables[symbol], low, high)
        else:
            scalars[symbol] = float(np.clip(scalars[symbol], low, high))

    names = (
        tuple(breakpoint_name(s, b) for s in table_symbols for b in breakpoints) + scalar_symbols
    )
    x0 = np.concatenate(
        [np.log(tables[s]) for s in table_symbols] + [np.log([scalars[s]]) for s in scalar_symbols]
    )
    lower = np.concatenate(
        [np.full(n_breakpoints, np.log(all_bounds[s][0])) for s in table_symbols]
        + [np.log([all_bounds[s][0]]) for s in scalar_symbols]
    )
    upper = np.concatenate(
        [np.full(n_breakpoints, np.log(all_bounds[s][1])) for s in table_symbols]
        + [np.log([all_bounds[s][1]]) for s in scalar_symbols]
    )
    n_table_values = len(table_symbols) * n_breakpoints

    sample_index, sample_weight = _interpolation_weights(soc, breakpoints)
    interval_index, interval_weight = _interpolation_weights(
        0.5 * (soc[:-1] + soc[1:]), breakpoints
    )
    differences = _difference_matrix(n_breakpoints, smoothing_order)
    penalty_weight = smoothing_v * np.sqrt(n_data)  # makes smoothing_v an RMS-voltage scale
    measured = voltage[valid]
    fixed_state = (
        integrate_hysteresis(
            time,
            current,
            capacity_ah,
            scalars["GAMMA"],
            initial_hysteresis,
            current_interpolation,
        )
        if has_hysteresis and "GAMMA" not in scalar_symbols
        else None
    )

    def unpack(
        x: NDArray[np.float64],
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, float]]:
        t, sc = dict(tables), dict(scalars)
        for k, symbol in enumerate(table_symbols):
            t[symbol] = np.exp(x[k * n_breakpoints : (k + 1) * n_breakpoints])
        for k, symbol in enumerate(scalar_symbols):
            sc[symbol] = float(np.exp(x[n_table_values + k]))
        return t, sc

    def lerp(table, index, weight):  # type: ignore[no-untyped-def]
        return table[index] * (1.0 - weight) + table[index + 1] * weight

    def predict(
        t: Mapping[str, NDArray[np.float64]], sc: Mapping[str, float]
    ) -> NDArray[np.float64]:
        r0 = lerp(t["R0"], sample_index, sample_weight)
        polarization = integrate_polarization(
            time,
            current,
            lerp(t["R1"], interval_index, interval_weight),
            lerp(t["C1"], interval_index, interval_weight),
            0.0,
            current_interpolation,
        )
        if has_rc2:
            polarization = polarization + integrate_polarization(
                time,
                current,
                lerp(t["R2"], interval_index, interval_weight),
                lerp(t["C2"], interval_index, interval_weight),
                0.0,
                current_interpolation,
            )
        model_voltage = ocv - current * r0 - polarization
        if has_hysteresis:
            state = (
                fixed_state
                if fixed_state is not None
                else integrate_hysteresis(
                    time,
                    current,
                    capacity_ah,
                    sc["GAMMA"],
                    initial_hysteresis,
                    current_interpolation,
                )
            )
            model_voltage = model_voltage + sc["M"] * state
        if has_charge_transfer:
            assert cell_temperature is not None
            model_voltage = model_voltage - charge_transfer_overpotential(
                current, sc["I0"], cell_temperature
            )
        if has_concentration:
            assert cell_temperature is not None
            diffusion = integrate_diffusion_state(
                time, current, sc["ILIM"], sc["TAUD"], 0.0, current_interpolation
            )
            model_voltage = model_voltage - concentration_overpotential(
                diffusion, cell_temperature
            )  # type: ignore[arg-type]
        return model_voltage

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        data = predict(*unpack(x))[valid] - measured
        if smoothing_v > 0 and differences.size and table_symbols:
            penalty = [
                penalty_weight * (differences @ x[k * n_breakpoints : (k + 1) * n_breakpoints])
                for k in range(len(table_symbols))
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
        which = "first" if smoothing_order == 1 else "second"
        notes.append(f"smoothness penalty {smoothing_v:g} V on {which} differences of ln(p)")

    final_tables, final_scalars = unpack(solution.x)
    fitted = SOCDependentParameters(
        breakpoints,
        final_tables["R0"],
        final_tables["R1"],
        final_tables["C1"],
        capacity_ah=capacity_ah,
        r2_ohm=final_tables.get("R2"),
        c2_farad=final_tables.get("C2"),
        hysteresis_v=final_scalars.get("M"),
        hysteresis_rate=final_scalars.get("GAMMA"),
        exchange_current_a=final_scalars.get("I0"),
        limiting_current_a=final_scalars.get("ILIM"),
        diffusion_time_s=final_scalars.get("TAUD"),
    )

    def by_name(t: Mapping[str, NDArray[np.float64]], sc: Mapping[str, float]) -> dict[str, float]:
        out = {
            breakpoint_name(s, b): float(v)
            for s in table_symbols
            for b, v in zip(breakpoints, t[s], strict=True)
        }
        out.update({s: float(sc[s]) for s in scalar_symbols})
        return out

    bounds_by_name = {
        breakpoint_name(s, b): all_bounds[s] for s in table_symbols for b in breakpoints
    }
    bounds_by_name.update({s: all_bounds[s] for s in scalar_symbols})
    taus: list[NDArray[np.float64]] = [fitted.tau1_s]
    if fitted.tau2_s is not None:
        taus.append(fitted.tau2_s)
    estimates, diagnostics = _diagnose(
        names=names,
        x=solution.x,
        jacobian=np.atleast_2d(solution.jac)[:n_data],
        residual=np.asarray(solution.fun)[:n_data],
        lower=lower,
        upper=upper,
        values=by_name(final_tables, final_scalars),
        initial=by_name(tables, scalars),
        bounds=bounds_by_name,
        time=time,
        log_names=frozenset(names),
        tau_s=np.concatenate(taus) if set(table_symbols) & {"R1", "C1", "R2", "C2"} else None,
    )
    if has_rc2:
        _check_branch_order(fitted.tau1_s, fitted.tau2_s, diagnostics)
    for text in diagnostics.warnings:
        warnings.warn(text, IdentifiabilityWarning, stacklevel=2)

    simulation = TheveninModel(
        fitted, ocv_curve, current_interpolation=current_interpolation
    ).simulate(
        time,
        current,
        initial_soc,
        on_limit="ignore",
        initial_hysteresis=initial_hysteresis,
        temperature_c=cell_temperature,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        metrics = compute_error_metrics(voltage, simulation.terminal_voltage_v)

    fixed: dict[str, float] = {
        breakpoint_name(s, b): float(v)
        for s in SOC_DEPENDENT_SYMBOLS
        if s in final_tables and s not in table_symbols
        for b, v in zip(breakpoints, final_tables[s], strict=True)
    }
    fixed.update({s: v for s, v in final_scalars.items() if s not in scalar_symbols})
    return FitResult(
        parameters=fitted,
        initial_soc=float(initial_soc),
        initial_soc_source=initial_soc_source,
        estimates=estimates,
        fixed_parameters=fixed,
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
        initial_hysteresis=float(initial_hysteresis),
    )
