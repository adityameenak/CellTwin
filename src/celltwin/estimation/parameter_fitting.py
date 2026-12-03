r"""Estimation of Thevenin-model parameters from measured voltage.

Method
------
Parameters :math:`\theta` are found by bounded nonlinear least squares
(:func:`scipy.optimize.least_squares`, trust-region reflective algorithm):

.. math::

    \hat\theta = \arg\min_\theta \sum_k \big(V_\mathrm{model}(t_k;\theta) - V_k\big)^2

* Resistances and capacitance are optimized as natural logarithms, so they stay
  positive and parameters differing by orders of magnitude (mOhm vs kF) are scaled
  comparably. The initial SOC is optimized directly.
* The capacity and the OCV curve are treated as **known inputs**. Fitting them together
  with the dynamic parameters from ordinary cycling data is generally ill-posed.
* The record is assumed to start from a relaxed state (:math:`V_p(t_0) = 0`). Start
  the calibration data after a sufficiently long rest, or the error will be absorbed
  into the other parameters.
* Samples with missing voltage are excluded from the residuals (and reported); they
  are never interpolated.

Uncertainty and identifiability
-------------------------------
From the Jacobian :math:`J` of the residuals at the optimum, the asymptotic covariance
is :math:`\mathrm{Cov}(\hat\theta) \approx s^2 (J^\top J)^{-1}` with
:math:`s^2 = \mathrm{SSR}/(n - p)`. CellTwin reports standard errors (first-order
delta method for log-transformed parameters), the correlation matrix, the condition
number of the column-normalized Jacobian, its numerical rank, and RMS voltage
sensitivities. Warnings (:class:`~celltwin.exceptions.IdentifiabilityWarning`) are
issued for rank deficiency, strong correlation, large relative standard errors,
estimates on a bound, negligible sensitivity, and RC time constants that the sampling
or record length cannot resolve.

These statistics assume independent, identically distributed Gaussian residuals and a
correct model structure. With real cells the residuals are dominated by model error
and are autocorrelated, so the reported standard errors are optimistic. Always judge
predictive accuracy on a separate validation dataset.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from celltwin.estimation.metrics import ErrorMetrics, compute_error_metrics
from celltwin.exceptions import (
    CellTwinWarning,
    DataQualityWarning,
    IdentifiabilityWarning,
    ParameterError,
)
from celltwin.models.electrical import (
    PARAMETER_UNITS,
    CircuitParameters,
    CurrentInterpolation,
    SimulationResult,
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

FITTABLE_PARAMETERS: tuple[str, ...] = (
    "R0",
    "R1",
    "C1",
    "R2",
    "C2",
    "M",
    "GAMMA",
    "I0",
    "ILIM",
    "TAUD",
    "SOC0",
)
"""Symbols of parameters that can be estimated (R2/C2: second RC branch; M/GAMMA:
hysteresis magnitude [V] and rate [-]; I0: Butler-Volmer exchange current [A];
ILIM/TAUD: limiting current [A] and diffusion time constant [s] of the concentration
overpotential; SOC0: initial SOC)."""

DEFAULT_BOUNDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "R0": (1e-5, 1.0),  # Ohm; covers large-format to small coin cells
        "R1": (1e-5, 1.0),  # Ohm
        "C1": (1.0, 1e6),  # F
        "R2": (1e-5, 1.0),  # Ohm
        "C2": (1.0, 1e8),  # F
        "M": (1e-5, 0.3),  # V
        "GAMMA": (0.1, 1e4),  # per unit SOC throughput
        "I0": (1e-3, 1e4),  # A
        "ILIM": (1e-3, 1e5),  # A; the lower bound is raised to the largest |I| in the data
        "TAUD": (0.1, 1e5),  # s
        "SOC0": (0.0, 1.0),
    }
)
"""Default physically motivated bounds; override per cell with ``bounds=``. Unless
``ILIM`` bounds are given, its lower bound is raised to just above the largest current
magnitude in the calibration data (see :func:`limiting_current_floor`)."""

LIMITING_CURRENT_MARGIN = 1.001
"""Default ``ILIM`` lower bound as a multiple of the largest calibration current."""


def limiting_current_floor(current_a: ArrayLike) -> float:
    """Default lower bound of the limiting current for a calibration record [A].

    The diffusion state is an exact first-order filter of ``I / ILIM``, so with
    ``ILIM`` above every current magnitude in the record it stays strictly inside
    (-1, 1) and the concentration overpotential is defined at every sample. The cell
    delivered those currents without the voltage collapse that a sustained limiting
    current implies.
    """
    return LIMITING_CURRENT_MARGIN * float(np.max(np.abs(np.asarray(current_a, dtype=float))))


DEFAULT_TAU1_GUESS_S = 30.0
"""Default initial guess for tau1 in a single-RC model [s]."""
DEFAULT_TAU1_GUESS_2RC_S = 10.0
"""Default initial guess for tau1 when a second RC branch is present [s]."""
DEFAULT_TAU2_GUESS_S = 600.0
"""Default initial guess for tau2 [s]."""
DEFAULT_HYSTERESIS_GUESS_V = 0.01
DEFAULT_HYSTERESIS_RATE_GUESS = 30.0

_FALLBACK_R0_GUESS_OHM = 0.01
_LOG_PARAMETERS = frozenset({"R0", "R1", "C1", "R2", "C2", "M", "GAMMA", "I0", "ILIM", "TAUD"})
DEFAULT_DIFFUSION_TIME_GUESS_S = 10.0

CORRELATION_WARNING_THRESHOLD = 0.95
MAX_CORRELATION_MESSAGES = 10
RELATIVE_ERROR_WARNING_THRESHOLD = 0.5
CONDITION_WARNING_THRESHOLD = 1e4


@dataclass(frozen=True)
class ParameterEstimate:
    """Estimate and uncertainty of one fitted parameter."""

    name: str
    value: float
    unit: str
    standard_error: float
    initial_value: float
    lower_bound: float
    upper_bound: float
    at_bound: bool

    @property
    def relative_standard_error(self) -> float:
        """Standard error divided by the absolute estimate."""
        return self.standard_error / abs(self.value) if self.value != 0 else np.inf


@dataclass
class IdentifiabilityDiagnostics:
    """Local identifiability information at the optimum.

    Attributes
    ----------
    parameter_names
        Fitted parameters, in Jacobian column order.
    correlation
        Estimated parameter correlation matrix.
    condition_number
        Condition number of the column-normalized Jacobian (1 = orthogonal
        sensitivities; large = nearly collinear).
    jacobian_rank
        Numerical rank of the Jacobian.
    rms_sensitivity
        RMS change in predicted voltage per unit change of the optimization variable:
        [V per unit ln(p)] for R0, R1, C1 (i.e. per e-fold change) and [V per unit SOC]
        for SOC0.
    warnings
        Human-readable identifiability warnings.
    """

    parameter_names: tuple[str, ...]
    correlation: NDArray[np.float64]
    condition_number: float
    jacobian_rank: int
    rms_sensitivity: dict[str, float]
    warnings: list[str]

    def correlation_frame(self) -> pd.DataFrame:
        """Correlation matrix as a labelled DataFrame."""
        return pd.DataFrame(
            self.correlation, index=self.parameter_names, columns=self.parameter_names
        )


@dataclass
class FitResult:
    """Outcome of :func:`fit_thevenin` or :func:`fit_thevenin_soc_dependent`.

    Attributes
    ----------
    parameters
        Calibrated model parameters (fitted and fixed).
    initial_soc
        Initial SOC used (fitted or supplied).
    initial_soc_source
        ``"fitted"`` or the provenance supplied by the caller (e.g. ``"user"``).
    estimates
        Per-parameter estimates for the fitted parameters. SOC-dependent fits name
        breakpoint values ``"R0@0.50"`` (symbol at SOC 0.50).
    fixed_parameters
        Values held fixed during the fit.
    metrics
        Voltage error metrics **on the calibration data** (goodness of fit, not
        predictive accuracy).
    diagnostics
        Identifiability diagnostics.
    simulation
        Model response with the fitted parameters on the calibration profile.
    measured_voltage_v
        Measured voltage of the calibration data.
    success, status, message, n_function_evaluations, optimality
        Optimizer convergence information from :func:`scipy.optimize.least_squares`.
    current_interpolation
        Discretization used.
    notes
        Additional information about how the fit was set up (initialization,
        regularization).
    """

    parameters: CircuitParameters
    initial_soc: float
    initial_soc_source: str
    estimates: dict[str, ParameterEstimate]
    fixed_parameters: dict[str, float]
    metrics: ErrorMetrics
    diagnostics: IdentifiabilityDiagnostics
    simulation: SimulationResult
    measured_voltage_v: NDArray[np.float64]
    success: bool
    status: int
    message: str
    n_function_evaluations: int
    optimality: float
    current_interpolation: str
    notes: list[str] = field(default_factory=list)
    initial_hysteresis: float = 0.0

    @property
    def fitted_parameters(self) -> tuple[str, ...]:
        """Symbols of the parameters that were estimated."""
        return tuple(self.estimates)

    @property
    def residuals_v(self) -> NDArray[np.float64]:
        """Simulated minus measured voltage on the calibration data [V]."""
        return self.simulation.terminal_voltage_v - self.measured_voltage_v

    def summary(self) -> str:
        """Formatted report of estimates, uncertainty and diagnostics."""
        tabulated = np.ndim(self.parameters.tau1_s) > 0
        kind = (
            f"with SOC-dependent parameters ({np.size(self.parameters.tau1_s)} breakpoints)"
            if tabulated
            else "with constant parameters"
        )
        structure = (
            f"{self.parameters.n_rc}RC"
            + (" + hysteresis" if self.parameters.has_hysteresis else "")
            + (" + Butler-Volmer" if self.parameters.has_charge_transfer else "")
            + (" + concentration" if getattr(self.parameters, "has_concentration", False) else "")
        )
        lines = [
            f"Thevenin ({structure}) fit {kind}, '{self.current_interpolation}' current "
            "interpolation",
            f"  converged: {self.success} (status {self.status}: {self.message})",
            f"  function evaluations: {self.n_function_evaluations}, "
            f"first-order optimality: {self.optimality:.3g}",
            "",
            f"  {'parameter':<16}{'estimate':>14}{'std. error':>13}{'rel. SE':>10}  bounds",
        ]
        for est in self.estimates.values():
            label = f"{est.name} [{est.unit}]"
            flag = "  AT BOUND" if est.at_bound else ""
            lines.append(
                f"  {label:<16}{est.value:>14.6g}{est.standard_error:>13.3g}"
                f"{est.relative_standard_error:>10.2%}  [{est.lower_bound:.3g}, "
                f"{est.upper_bound:.3g}]{flag}"
            )
        grouped: dict[str, list[tuple[str, float]]] = {}
        for name, value in self.fixed_parameters.items():
            grouped.setdefault(parameter_symbol(name), []).append((name, value))
        for symbol, entries in grouped.items():
            unit = PARAMETER_UNITS[symbol]
            values = [value for _, value in entries]
            if len(entries) > 1 and np.allclose(values, values[0], rtol=1e-12, atol=0.0):
                label = f"{symbol} [{unit}]"
                lines.append(
                    f"  {label:<16}{values[0]:>14.6g}{'(fixed)':>13}  at all "
                    f"{len(entries)} breakpoints"
                )
                continue
            for name, value in entries:
                label = f"{name} [{unit}]"
                lines.append(f"  {label:<16}{value:>14.6g}{'(fixed)':>13}")

        def tau_text(label: str, values: object) -> str:
            tau = np.asarray(values)
            if tau.ndim == 0 or np.ptp(tau) == 0:
                return f"{label} = {float(np.ravel(tau)[0]):.4g} s"
            return f"{label} ranges {np.min(tau):.4g}-{np.max(tau):.4g} s over the SOC breakpoints"

        taus = [tau_text("tau1 = R1*C1", self.parameters.tau1_s)]
        if self.parameters.tau2_s is not None:
            taus.append(tau_text("tau2 = R2*C2", self.parameters.tau2_s))
        lines += ["", *(f"  {text}" for text in taus)]
        if self.parameters.has_hysteresis:
            lines.append(f"  initial hysteresis state h0 = {self.initial_hysteresis:+.2f}")
        lines += [
            f"  initial SOC = {self.initial_soc:.4f} ({self.initial_soc_source})",
            f"  calibration residuals: {self.metrics}",
            f"  Jacobian rank {self.diagnostics.jacobian_rank}/"
            f"{len(self.diagnostics.parameter_names)}, condition number "
            f"{self.diagnostics.condition_number:.3g}",
        ]
        lines += [f"  note: {text}" for text in self.notes]
        if self.diagnostics.warnings:
            lines.append("  identifiability warnings:")
            lines += [f"    - {text}" for text in self.diagnostics.warnings]
        lines.append(
            "  note: standard errors assume i.i.d. Gaussian residuals and a correct model; "
            "assess prediction on separate validation data."
        )
        return "\n".join(lines)


def parameter_symbol(name: str) -> str:
    """Base symbol of a parameter name (``"R0@0.50"`` -> ``"R0"``)."""
    return name.split("@", 1)[0]


def soc_from_rest_voltage(
    voltage_v: ArrayLike,
    current_a: ArrayLike,
    ocv_curve: OCVCurve,
    rest_threshold_a: float = 1e-3,
) -> float | None:
    """Estimate the initial SOC from the voltage of the leading rest period.

    The voltage is averaged over all leading samples with ``|I| <= rest_threshold_a``
    and mapped through the inverse OCV curve. Averaging matters: near the ends of the
    SOC range the OCV slope is steep, and a single noisy sample can bias the initial
    SOC enough to distort the fitted dynamic parameters.

    Assumes the cell is fully relaxed during that rest (polarization decayed), so that
    terminal voltage equals OCV. Returns None if the record does not start at rest, no
    finite voltage is available, the mean voltage lies outside the OCV range, or the
    OCV curve is not invertible.
    """
    voltage = np.asarray(voltage_v, dtype=float)
    current = np.asarray(current_a, dtype=float)
    if voltage.size == 0 or not ocv_curve.is_monotonic:
        return None
    at_rest = np.abs(current) <= rest_threshold_a
    if not at_rest[0]:
        return None
    n_rest = int(np.argmin(at_rest)) if not at_rest.all() else at_rest.size
    rest_voltage = voltage[:n_rest]
    rest_voltage = rest_voltage[np.isfinite(rest_voltage)]
    if rest_voltage.size == 0:
        return None
    try:
        return float(ocv_curve.inverse(float(np.mean(rest_voltage))))
    except ValueError:
        return None


def _estimate_r0_from_steps(
    current: NDArray[np.float64], voltage: NDArray[np.float64]
) -> float | None:
    """Rough R0 from instantaneous voltage jumps at current steps: R0 ~ -dV/dI."""
    scale = float(np.max(np.abs(current)))
    if scale == 0.0:
        return None
    d_current = np.diff(current)
    d_voltage = np.diff(voltage)
    steps = np.isfinite(d_voltage) & (np.abs(d_current) > 0.05 * scale)
    if not steps.any():
        return None
    estimates = -d_voltage[steps] / d_current[steps]
    estimates = estimates[np.isfinite(estimates) & (estimates > 0.0)]
    return float(np.median(estimates)) if estimates.size else None


def _validate_parameter_names(parameters: Sequence[str]) -> tuple[str, ...]:
    names = tuple(parameters)
    if not names:
        raise ParameterError("At least one parameter must be fitted.")
    unknown = [name for name in names if name not in FITTABLE_PARAMETERS]
    if unknown:
        raise ParameterError(
            f"Unknown parameter(s) {unknown}; fittable parameters are {list(FITTABLE_PARAMETERS)}."
        )
    if len(set(names)) != len(names):
        raise ParameterError("Parameter names must be unique.")
    return names


def fit_thevenin(
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    ocv_curve: OCVCurve,
    capacity_ah: float,
    *,
    parameters: Sequence[str] = ("R0", "R1", "C1"),
    initial_soc: float | None = None,
    initial_soc_source: str = "user",
    initial_guess: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    current_interpolation: CurrentInterpolation = "zoh",
    max_nfev: int | None = None,
    tolerance: float = 1e-10,
    rest_threshold_a: float = 1e-3,
    initial_hysteresis: float = 0.0,
    temperature_c: ArrayLike | float | None = None,
) -> FitResult:
    """Estimate Thevenin-model parameters by nonlinear least squares.

    The model structure follows from the symbols that are estimated or supplied: a
    second RC branch is used if ``R2``/``C2`` appear, hysteresis if ``M``/``GAMMA``
    appear, a Butler-Volmer charge-transfer term if ``I0`` appears, and a concentration
    overpotential if ``ILIM``/``TAUD`` appear. Every symbol of an active element must be
    either estimated or given in ``initial_guess``.

    Parameters
    ----------
    time_s
        Strictly increasing sample times [s] (irregular spacing allowed).
    current_a
        Current [A], positive = discharge. Must be finite.
    voltage_v
        Measured terminal voltage [V]. NaN samples are excluded from the fit.
    ocv_curve
        Known OCV-SOC relation.
    capacity_ah
        Known cell capacity [Ah].
    parameters
        Symbols to estimate, any subset of :data:`FITTABLE_PARAMETERS`. Parameters of
        active elements that are not estimated must be supplied in ``initial_guess``.
    initial_soc
        SOC at the first sample. Required unless ``"SOC0"`` is estimated, in which
        case it is used as the starting guess (default: OCV lookup if the record starts
        at rest, otherwise the middle of the feasible range).
    initial_soc_source
        Provenance label stored in the result when ``initial_soc`` is supplied.
    initial_guess
        Starting values (and values of fixed parameters), keyed by symbol. Defaults:
        R0 from the voltage jumps at current steps; ``R1 = R0`` and ``C1 = 30 s / R1``
        (single RC) or ``R1 = R2 = R0``, ``C1 = 10 s / R1``, ``C2 = 600 s / R2`` (two
        RC branches); ``M = 0.01 V``, ``GAMMA = 30``; ``I0`` such that ``RT/(F I0)``
        is half of R0; ``ILIM`` three times the largest current magnitude and
        ``TAUD = 10 s``.
    bounds
        ``{symbol: (lower, upper)}`` overriding :data:`DEFAULT_BOUNDS`.
    current_interpolation
        ``"zoh"`` or ``"linear"`` (see :mod:`celltwin.models.electrical`).
    max_nfev
        Maximum number of residual evaluations (None = SciPy default).
    tolerance
        ``ftol``, ``xtol`` and ``gtol`` passed to :func:`scipy.optimize.least_squares`.
    rest_threshold_a
        Current magnitude regarded as rest when guessing the initial SOC.
    initial_hysteresis
        Hysteresis state at the first sample in [-1, 1] (used only with hysteresis):
        +1 after a full charge, -1 after a long discharge, 0 if unknown.
    temperature_c
        Cell temperature [degC] per sample or as a scalar; required when ``I0`` or
        ``ILIM`` is part of the model (it sets their voltage scale ``RT/F``).

    Returns
    -------
    FitResult

    Raises
    ------
    ParameterError
        For invalid parameter names, bounds or guesses, or if the charge throughput is
        inconsistent with the capacity and OCV domain.
    """
    time, current = validate_time_current(time_s, current_a)
    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.shape != time.shape:
        raise ParameterError("voltage_v must have the same length as time_s.")
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        raise ParameterError("capacity_ah must be positive and finite.")
    names = _validate_parameter_names(parameters)

    valid = np.isfinite(voltage)
    if valid.sum() <= len(names):
        raise ParameterError(
            f"Only {int(valid.sum())} finite voltage sample(s) for {len(names)} parameter(s)."
        )
    if not valid.all():
        warnings.warn(
            f"{int((~valid).sum())} sample(s) with missing voltage are excluded from the fit.",
            DataQualityWarning,
            stacklevel=2,
        )

    guess: dict[str, float] = {}
    for key, value in (initial_guess or {}).items():
        if key not in FITTABLE_PARAMETERS:
            raise ParameterError(f"Unknown parameter {key!r} in initial_guess.")
        guess[key] = float(value)
    user_guessed = set(guess)

    all_bounds = dict(DEFAULT_BOUNDS)
    all_bounds["ILIM"] = (
        max(DEFAULT_BOUNDS["ILIM"][0], limiting_current_floor(current)),
        DEFAULT_BOUNDS["ILIM"][1],
    )
    for key, pair in (bounds or {}).items():
        if key not in FITTABLE_PARAMETERS:
            raise ParameterError(f"Unknown parameter {key!r} in bounds.")
        all_bounds[key] = (float(pair[0]), float(pair[1]))
    for name in names:
        low, high = all_bounds[name]
        if not low < high:
            raise ParameterError(f"Lower bound of {name} must be below its upper bound.")
        if name in _LOG_PARAMETERS and low <= 0:
            raise ParameterError(f"Bounds of {name} must be positive.")

    if not np.isfinite(initial_hysteresis) or not -1.0 <= initial_hysteresis <= 1.0:
        raise ParameterError("initial_hysteresis must lie in [-1, 1].")
    present = set(names) | set(guess)
    has_rc2 = bool(present & {"R2", "C2"})
    has_hysteresis = bool(present & {"M", "GAMMA"})
    has_charge_transfer = "I0" in present
    has_concentration = bool(present & {"ILIM", "TAUD"})
    required = ["R0", "R1", "C1"]
    if has_rc2:
        required += ["R2", "C2"]
    if has_hysteresis:
        required += ["M", "GAMMA"]
    if has_charge_transfer:
        required += ["I0"]
    if has_concentration:
        required += ["ILIM", "TAUD"]
    if has_charge_transfer or has_concentration:
        if temperature_c is None:
            raise ParameterError(
                "temperature_c is required when the model includes the Butler-Volmer term "
                "(I0) or the concentration overpotential (ILIM, TAUD)."
            )
        cell_temperature = np.array(
            np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape)
        )
        if not np.all(np.isfinite(cell_temperature)):
            raise ParameterError("temperature_c contains non-finite values.")
    else:
        cell_temperature = None
    for symbol in required:
        if symbol not in names and symbol not in guess:
            raise ParameterError(
                f"{symbol} is not being fitted, so its value must be given in initial_guess."
            )

    # ---- SOC trajectory: depends only on current, capacity and SOC0
    soc_change = integrate_soc_change(time, current, capacity_ah, current_interpolation)
    fixed_ocv: NDArray[np.float64] | None = None
    if "SOC0" in names:
        feasible_low = max(all_bounds["SOC0"][0], ocv_curve.soc_min - float(np.min(soc_change)))
        feasible_high = min(all_bounds["SOC0"][1], ocv_curve.soc_max - float(np.max(soc_change)))
        if not feasible_low < feasible_high:
            raise ParameterError(
                f"No initial SOC keeps the trajectory inside the OCV domain: the record "
                f"spans {float(np.ptp(soc_change)):.4f} in SOC with capacity {capacity_ah} Ah, "
                f"but the OCV curve covers [{ocv_curve.soc_min:g}, {ocv_curve.soc_max:g}]. "
                "Check the capacity and the current sign convention."
            )
        margin = 1e-9
        all_bounds["SOC0"] = (feasible_low + margin, feasible_high - margin)
        start = initial_soc if initial_soc is not None else guess.get("SOC0")
        if start is None:
            start = soc_from_rest_voltage(voltage, current, ocv_curve, rest_threshold_a)
        if start is None:
            start = 0.5 * (feasible_low + feasible_high)
        guess["SOC0"] = float(np.clip(start, *all_bounds["SOC0"]))
        user_guessed.discard("SOC0")  # clipped to the feasible range, never rejected
        soc_source = "fitted"
    else:
        if initial_soc is None:
            raise ParameterError(
                "initial_soc is required when SOC0 is not fitted (or add 'SOC0' to parameters)."
            )
        if not 0.0 <= initial_soc <= 1.0:
            raise ParameterError("initial_soc must lie in [0, 1].")
        soc = initial_soc + soc_change
        if not np.all(ocv_curve.contains(soc)):
            raise ParameterError(
                f"With initial SOC {initial_soc:.4f} and capacity {capacity_ah} Ah the SOC "
                f"trajectory spans {np.min(soc):.4f} to {np.max(soc):.4f}, outside the OCV domain "
                f"[{ocv_curve.soc_min:g}, {ocv_curve.soc_max:g}]. Check initial_soc, capacity "
                "and the current sign convention."
            )
        fixed_ocv = ocv_curve(soc)
        soc_source = initial_soc_source

    # ---- default starting values for the circuit parameters
    if "R0" not in guess:
        guess["R0"] = _estimate_r0_from_steps(current, voltage) or _FALLBACK_R0_GUESS_OHM
    if "R1" not in guess:
        guess["R1"] = guess["R0"]
    if "C1" not in guess:
        tau1 = DEFAULT_TAU1_GUESS_2RC_S if has_rc2 else DEFAULT_TAU1_GUESS_S
        guess["C1"] = tau1 / guess["R1"]
    if has_rc2:
        guess.setdefault("R2", guess["R0"])
        guess.setdefault("C2", DEFAULT_TAU2_GUESS_S / guess["R2"])
    if has_hysteresis:
        guess.setdefault("M", DEFAULT_HYSTERESIS_GUESS_V)
        guess.setdefault("GAMMA", DEFAULT_HYSTERESIS_RATE_GUESS)
    if has_charge_transfer:
        assert cell_temperature is not None
        # start with a small-signal charge-transfer resistance RT/(F I0) of half R0
        thermal = 8.314462618 * (float(np.mean(cell_temperature)) + 273.15) / 96485.33212
        guess.setdefault("I0", thermal / (0.5 * guess["R0"]))
    if has_concentration:
        guess.setdefault("ILIM", 3.0 * float(np.max(np.abs(current))))
        guess.setdefault("TAUD", DEFAULT_DIFFUSION_TIME_GUESS_S)
    for name in names:
        low, high = all_bounds[name]
        if name in user_guessed and not low <= guess[name] <= high:
            raise ParameterError(
                f"Initial guess {name} = {guess[name]:g} lies outside its bounds "
                f"[{low:g}, {high:g}]."
            )
        guess[name] = float(np.clip(guess[name], low, high))
    for symbol in required:
        if guess[symbol] <= 0:
            raise ParameterError(f"{symbol} must be positive.")

    def to_x(name: str, value: float) -> float:
        return float(np.log(value)) if name in _LOG_PARAMETERS else value

    def from_x(name: str, value: float) -> float:
        return float(np.exp(value)) if name in _LOG_PARAMETERS else float(value)

    x0 = np.array([to_x(name, guess[name]) for name in names])
    lower = np.array([to_x(name, all_bounds[name][0]) for name in names])
    upper = np.array([to_x(name, all_bounds[name][1]) for name in names])

    def values_of(x: NDArray[np.float64]) -> dict[str, float]:
        values = dict(guess)
        values.update({name: from_x(name, xi) for name, xi in zip(names, x, strict=True)})
        return values

    def predict(values: Mapping[str, float]) -> NDArray[np.float64]:
        ocv = fixed_ocv if fixed_ocv is not None else ocv_curve(values["SOC0"] + soc_change)
        polarization = integrate_polarization(
            time, current, values["R1"], values["C1"], 0.0, current_interpolation
        )
        if has_rc2:
            polarization = polarization + integrate_polarization(
                time, current, values["R2"], values["C2"], 0.0, current_interpolation
            )
        voltage_model: NDArray[np.float64] = ocv - current * values["R0"] - polarization
        if has_hysteresis:
            state = integrate_hysteresis(
                time,
                current,
                capacity_ah,
                values["GAMMA"],
                initial_hysteresis,
                current_interpolation,
            )
            voltage_model = voltage_model + values["M"] * state
        if has_charge_transfer:
            assert cell_temperature is not None
            voltage_model = voltage_model - charge_transfer_overpotential(
                current, values["I0"], cell_temperature
            )
        if has_concentration:
            assert cell_temperature is not None
            state = integrate_diffusion_state(
                time, current, values["ILIM"], values["TAUD"], 0.0, current_interpolation
            )
            voltage_model = voltage_model - concentration_overpotential(state, cell_temperature)  # type: ignore[arg-type]
        return voltage_model

    measured = voltage[valid]

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return predict(values_of(x))[valid] - measured

    solution = least_squares(
        residuals,
        x0,
        bounds=(lower, upper),
        method="trf",
        jac="3-point",
        ftol=tolerance,
        xtol=tolerance,
        gtol=tolerance,
        max_nfev=max_nfev,
    )
    if not solution.success:
        warnings.warn(
            f"Optimizer did not converge: {solution.message}", CellTwinWarning, stacklevel=2
        )

    final = values_of(solution.x)
    fitted_parameters = TheveninParameters(
        r0_ohm=final["R0"],
        r1_ohm=final["R1"],
        c1_farad=final["C1"],
        capacity_ah=capacity_ah,
        r2_ohm=final["R2"] if has_rc2 else None,
        c2_farad=final["C2"] if has_rc2 else None,
        hysteresis_v=final["M"] if has_hysteresis else None,
        hysteresis_rate=final["GAMMA"] if has_hysteresis else None,
        exchange_current_a=final["I0"] if has_charge_transfer else None,
        limiting_current_a=final["ILIM"] if has_concentration else None,
        diffusion_time_s=final["TAUD"] if has_concentration else None,
    )
    soc0 = final["SOC0"] if "SOC0" in names else float(initial_soc)  # type: ignore[arg-type]

    estimates, diagnostics = _diagnose(
        names=names,
        x=solution.x,
        jacobian=np.atleast_2d(solution.jac),
        residual=np.asarray(solution.fun),
        lower=lower,
        upper=upper,
        values=final,
        initial=guess,
        bounds=all_bounds,
        time=time,
        log_names=frozenset(n for n in names if n in _LOG_PARAMETERS),
        tau_s=_time_constants(final, has_rc2) if set(names) & {"R1", "C1", "R2", "C2"} else None,
    )
    if has_rc2:
        _check_branch_order(fitted_parameters.tau1_s, fitted_parameters.tau2_s, diagnostics)
    for text in diagnostics.warnings:
        warnings.warn(text, IdentifiabilityWarning, stacklevel=2)

    simulation = TheveninModel(
        fitted_parameters, ocv_curve, current_interpolation=current_interpolation
    ).simulate(
        time,
        current,
        soc0,
        on_limit="ignore",
        initial_hysteresis=initial_hysteresis,
        temperature_c=cell_temperature,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)  # already reported above
        metrics = compute_error_metrics(voltage, simulation.terminal_voltage_v)

    return FitResult(
        parameters=fitted_parameters,
        initial_soc=soc0,
        initial_soc_source=soc_source,
        estimates=estimates,
        fixed_parameters={s: guess[s] for s in required if s not in names},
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
        initial_hysteresis=float(initial_hysteresis),
    )


def _time_constants(values: Mapping[str, float], has_rc2: bool) -> NDArray[np.float64]:
    taus = [values["R1"] * values["C1"]]
    if has_rc2:
        taus.append(values["R2"] * values["C2"])
    return np.array(taus)


def _check_branch_order(
    tau1: object, tau2: object, diagnostics: IdentifiabilityDiagnostics
) -> None:
    """Note when the 'first' RC branch ended up slower than the second."""
    t1, t2 = np.asarray(tau1, dtype=float), np.asarray(tau2, dtype=float)
    if np.any(t1 > t2):
        diagnostics.warnings.append(
            f"RC branch 1 (tau1 {np.min(t1):.3g}-{np.max(t1):.3g} s) is slower than branch 2 "
            f"(tau2 {np.min(t2):.3g}-{np.max(t2):.3g} s) at least once. The branches are "
            "interchangeable, so this is a labelling issue, but crossing time constants in "
            "SOC tables indicate that the two branches are not separately identifiable."
        )


def _diagnose(
    *,
    names: tuple[str, ...],
    x: NDArray[np.float64],
    jacobian: NDArray[np.float64],
    residual: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    values: Mapping[str, float],
    initial: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    time: NDArray[np.float64],
    log_names: frozenset[str],
    tau_s: float | NDArray[np.float64] | None,
    units: Mapping[str, str] = PARAMETER_UNITS,
    response: tuple[str, float, str] = ("voltage", 1e3, "mV"),
) -> tuple[dict[str, ParameterEstimate], IdentifiabilityDiagnostics]:
    """Uncertainty and identifiability from the data-residual Jacobian.

    ``values``, ``initial`` and ``bounds`` are keyed by parameter name; ``log_names``
    lists names optimized as logarithms; ``tau_s`` is the RC time constant(s) to check
    against the sampling interval and record length (None to skip). ``units`` maps symbols
    to units, and ``response`` describes the fitted quantity for messages: its name, the
    factor to a display unit and that unit.
    """
    n_samples, n_params = jacobian.shape
    dof = n_samples - n_params
    sigma2 = float(residual @ residual) / dof
    column_norms = np.linalg.norm(jacobian, axis=0)
    rms_sensitivity = column_norms / np.sqrt(n_samples)

    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    rank_tol = (
        (np.max(singular) if singular.size else 0.0) * max(jacobian.shape) * np.finfo(float).eps
    )
    rank = int(np.sum(singular > rank_tol))
    inverse_sq = np.zeros_like(singular)
    np.divide(1.0, singular**2, out=inverse_sq, where=singular > rank_tol)
    covariance = sigma2 * (vt.T * inverse_sq) @ vt
    std_x = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    unidentifiable = np.zeros(n_params, dtype=bool)
    if rank < n_params:
        unidentifiable = np.any(np.abs(vt[rank:]) > 1e-6, axis=0)
        std_x[unidentifiable] = np.inf

    scaled = jacobian / np.where(column_norms > 0, column_norms, 1.0)
    scaled_singular = np.linalg.svd(scaled, compute_uv=False)
    condition = (
        float(scaled_singular[0] / scaled_singular[-1]) if scaled_singular[-1] > 0 else np.inf
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / np.outer(std_x, std_x)
    correlation[~np.isfinite(correlation)] = np.nan
    np.fill_diagonal(correlation, 1.0)

    rmse = float(np.sqrt(np.mean(residual**2)))
    messages: list[str] = []
    if rank < n_params:
        affected = [name for name, flag in zip(names, unidentifiable, strict=True) if flag]
        messages.append(
            f"Jacobian is rank deficient (rank {rank} of {n_params}); {affected} cannot be "
            "identified from these data."
        )
    if np.isfinite(condition) and condition > CONDITION_WARNING_THRESHOLD:
        messages.append(
            f"Sensitivities are nearly collinear (condition number {condition:.3g}); "
            "estimates are strongly coupled."
        )
    strong = [
        (i, j, correlation[i, j])
        for i in range(n_params)
        for j in range(i + 1, n_params)
        if np.isfinite(correlation[i, j])
        and abs(correlation[i, j]) > CORRELATION_WARNING_THRESHOLD
    ]
    strong.sort(key=lambda item: -abs(item[2]))
    for i, j, rho in strong[:MAX_CORRELATION_MESSAGES]:
        messages.append(
            f"{names[i]} and {names[j]} are strongly correlated (rho = {rho:+.3f}); "
            "the data do not separate their effects."
        )
    if len(strong) > MAX_CORRELATION_MESSAGES:
        messages.append(
            f"... and {len(strong) - MAX_CORRELATION_MESSAGES} more parameter pair(s) with "
            f"|rho| > {CORRELATION_WARNING_THRESHOLD} (see diagnostics.correlation)."
        )

    estimates: dict[str, ParameterEstimate] = {}
    for k, name in enumerate(names):
        value = values[name]
        std_error = value * std_x[k] if name in log_names else std_x[k]
        span = upper[k] - lower[k]
        at_lower = x[k] - lower[k] <= 1e-6 * span
        at_upper = upper[k] - x[k] <= 1e-6 * span
        estimate = ParameterEstimate(
            name=name,
            value=value,
            unit=units[parameter_symbol(name)],
            standard_error=float(std_error),
            initial_value=float(initial[name]),
            lower_bound=float(bounds[name][0]),
            upper_bound=float(bounds[name][1]),
            at_bound=bool(at_lower or at_upper),
        )
        estimates[name] = estimate
        if estimate.at_bound:
            side = "lower" if at_lower else "upper"
            if name == "SOC0":
                messages.append(
                    f"SOC0 = {value:.6g} lies on the {side} edge of its feasible range (SOC "
                    "limits or OCV domain); its standard error is unreliable."
                )
            else:
                messages.append(
                    f"{name} = {value:.4g} lies on its {side} bound; widen the bounds or "
                    "treat the estimate as unreliable."
                )
        rel = estimate.relative_standard_error
        if np.isfinite(rel) and rel > RELATIVE_ERROR_WARNING_THRESHOLD:
            messages.append(f"{name} is poorly constrained (relative standard error {rel:.0%}).")
        if name in log_names:
            effect = np.log(1.1) * rms_sensitivity[k]
            if effect < max(0.1 * rmse, 1e-6):
                messages.append(
                    f"A 10% change in {name} alters the predicted {response[0]} by only "
                    f"{response[1] * effect:.3g} {response[2]} RMS; the data carry little "
                    "information about it."
                )

    if tau_s is not None:
        tau = np.atleast_1d(np.asarray(tau_s, dtype=float))
        median_step = float(np.median(np.diff(time)))
        if np.min(tau) < median_step:
            messages.append(
                f"tau1 = {np.min(tau):.3g} s is shorter than the median sampling interval "
                f"({median_step:.3g} s); the RC transient is not resolved and R1/C1 may be "
                "confounded with R0."
            )
        if np.max(tau) > 0.5 * (time[-1] - time[0]):
            messages.append(
                f"tau1 = {np.max(tau):.3g} s exceeds half the record length; the RC relaxation "
                "is not fully observed."
            )

    diagnostics = IdentifiabilityDiagnostics(
        parameter_names=names,
        correlation=correlation,
        condition_number=condition,
        jacobian_rank=rank,
        rms_sensitivity={
            name: float(value) for name, value in zip(names, rms_sensitivity, strict=True)
        },
        warnings=messages,
    )
    return estimates, diagnostics
