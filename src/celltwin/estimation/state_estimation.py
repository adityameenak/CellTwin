r"""Online state estimation with an extended Kalman filter (EKF).

The calibrated Thevenin model is run as the process model of an extended Kalman filter
that corrects its states with each measured terminal voltage. This is what lets a model
*track* a cell: an unknown or wrong initial SOC, or Coulomb-counting drift from a
biased current sensor, is corrected from the voltage instead of accumulating.

State vector
------------
The states are those of :class:`~celltwin.models.TheveninModel` for the given
parameters, in this order (absent terms are omitted):

* ``soc`` - state of charge;
* ``vp1`` (and ``vp2``) - RC-branch polarization voltages [V];
* ``h`` - hysteresis state in [-1, 1] (models with hysteresis);
* ``x_d`` - diffusion state (models with a concentration overpotential);
* ``i_bias`` - optional current-sensor offset [A] (``current_bias=True``).

The charge-transfer (Butler-Volmer) term is instantaneous and has no state.

Current-sensor offset
---------------------
A constant offset :math:`b` of the current sensor (measured = true + :math:`b`) makes
Coulomb counting drift by :math:`b\,t / (3600 Q)`. A filter without a state for it
can only treat the drift as random SOC error. With ``current_bias=True`` the offset
is a state, a slow random walk, and every state equation and the voltage use the
corrected current :math:`I_{meas} - b`. It is observable through the SOC drift that
the voltage reveals over time and through the ohmic voltage term.

Prediction
----------
Between samples :math:`t_{k-1}` and :math:`t_k` the states are propagated with the
same exact discretization as :meth:`TheveninModel.simulate` (zero-order or linear
current hold; circuit elements evaluated at the interval's midpoint SOC and mean
temperature). With zero noise, a correct initial state and no measurement updates the
filter therefore reproduces the simulation exactly. Every state equation is linear in
its own state; the only nonlinearity in the prediction is the dependence of SOC-tabulated
R1, C1 (R2, C2) on SOC, whose Jacobian entries are computed by central differences.

The covariance is propagated as :math:`P^- = F P F^\top + Q_k`, with

.. math::

    Q_k = \operatorname{diag}(q^2)\,\Delta t_k + G G^\top \sigma_I^2

where :math:`q` are random-walk intensities per state (``EKFNoise``) and
:math:`G = \partial f / \partial I` maps current-sensor noise :math:`\sigma_I` into the
states (into SOC through Coulomb counting and into the RC and diffusion states).

Measurement update
------------------
The terminal voltage

.. math::

    V_k = \mathrm{OCV}(\mathrm{SOC}) + M h - I_k R_0(\mathrm{SOC}) - \eta_{ct}(I_k, T_k)
          - \sum_i V_{p,i} - \eta_c(x_d, T_k) + v_k

is linearized about the predicted state. The measurement noise variance is
:math:`\sigma_V^2 + \sigma_I^2 (\partial V / \partial I)^2`. Because the model error of
an equivalent-circuit model (tens of mV on dynamic profiles) usually dwarfs the
voltage-sensor noise, :math:`\sigma_V` should describe the *model* error, not the sensor.
The covariance update uses the Joseph form, which keeps :math:`P` symmetric positive
semi-definite.

Constraints and undefined values
--------------------------------
* A NaN voltage skips the measurement update for that sample (predict only); missing
  measurements are never filled in.
* If the predicted SOC leaves the OCV curve's domain, the OCV and its slope are
  evaluated at the nearest end of the domain (the curve is not extrapolated) and the
  sample is counted in :attr:`StateEstimationResult.n_soc_outside_ocv_domain`.
* If the predicted diffusion state reaches :math:`|x_d| \ge 1` the concentration
  overpotential is undefined and the measurement update is skipped.
* The hysteresis state is projected back into [-1, 1] after each update.

Assumptions
-----------
Gaussian, white, mutually uncorrelated noises. The correlation between the current
noise in the measurement at :math:`t_k` and in the prediction from :math:`t_k` is
neglected. The filter estimates states, not parameters. Capacity and resistance
can be corrected from outside with
:meth:`ExtendedKalmanFilter.set_parameter_corrections`; the estimators that measure
those corrections online are in :mod:`celltwin.estimation.parameter_tracking`.

Reference: G. L. Plett, *Battery Management Systems, Volume II: Equivalent-Circuit
Methods*, Artech House, 2016 (Kalman-filter state estimation for battery cells).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import ParameterError
from celltwin.models.electrical import (
    CHARGE_TRANSFER_ALPHA,
    FARADAY_CONSTANT,
    MOLAR_GAS_CONSTANT,
    CurrentInterpolation,
    SOCDependentParameters,
    TheveninParameters,
    _check_interpolation,
    charge_transfer_overpotential,
    concentration_overpotential,
)
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import TemperatureDependentParameters
from celltwin.utils.units import SECONDS_PER_HOUR

SOC_DERIVATIVE_STEP = 1e-4
"""SOC step for central differences of SOC-tabulated circuit elements."""

CHI2_1DOF_95 = 3.841458820694124
"""95th percentile of the chi-square distribution with one degree of freedom."""


@dataclass(frozen=True)
class EKFNoise:
    r"""Noise model of the extended Kalman filter.

    Attributes
    ----------
    voltage_std_v
        Standard deviation of the voltage error [V]. For an equivalent-circuit model
        this should be the *model* error on dynamic profiles (typically 10-50 mV), for
        example the voltage RMSE of an open-loop prediction on data not used for
        calibration, not just the sensor noise.
    voltage_correlation_time_s
        Correlation time of the voltage error [s]; 0 (default) treats it as white.
        Model error is strongly autocorrelated, so successive samples do not carry
        independent information. With a correlation time :math:`\tau_c`, the variance
        of each update is inflated to :math:`\sigma_V^2 \max(1, 2\tau_c/\Delta t)`,
        where :math:`\Delta t` is the time since the previous update: the information
        rate of exponentially correlated error sampled much faster than
        :math:`\tau_c`. A conservative approximation (the alternative is to augment
        the state with a colored-noise state); estimate :math:`\tau_c` from the
        autocorrelation of open-loop residuals.
    current_std_a
        Standard deviation of the current-sensor noise [A]. It enters the SOC, RC and
        diffusion states through the prediction and the voltage through the ohmic and
        charge-transfer terms.
    soc_rate
        Random-walk intensity of SOC [1/sqrt(s)] (e.g. capacity uncertainty, Coulombic
        efficiency); the SOC variance grows by ``soc_rate**2 * dt``.
    polarization_rate_v
        Random-walk intensity of each RC voltage [V/sqrt(s)].
    hysteresis_rate
        Random-walk intensity of the hysteresis state [1/sqrt(s)].
    diffusion_rate
        Random-walk intensity of the diffusion state [1/sqrt(s)].
    current_bias_rate
        Random-walk intensity of the current-sensor offset [A/sqrt(s)], used only by a
        filter with ``current_bias=True``. Small values describe a nearly constant offset.
    """

    voltage_std_v: float = 0.01
    voltage_correlation_time_s: float = 0.0
    current_std_a: float = 0.0
    soc_rate: float = 1e-5
    polarization_rate_v: float = 1e-4
    hysteresis_rate: float = 1e-4
    diffusion_rate: float = 1e-4
    current_bias_rate: float = 1e-6

    def __post_init__(self) -> None:
        if not (np.isfinite(self.voltage_std_v) and self.voltage_std_v > 0.0):
            raise ParameterError("voltage_std_v must be positive and finite.")
        for name in (
            "voltage_correlation_time_s",
            "current_std_a",
            "soc_rate",
            "polarization_rate_v",
            "hysteresis_rate",
            "diffusion_rate",
            "current_bias_rate",
        ):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ParameterError(f"{name} must be non-negative and finite.")

    @classmethod
    def from_residuals(
        cls,
        residuals: Sequence[tuple[ArrayLike, ArrayLike]],
        **other: float,
    ) -> EKFNoise:
        """Voltage-error model from open-loop prediction residuals.

        ``residuals`` holds ``(time_s, residual_v)`` pairs, one per record, ideally from
        data that were not used for calibration. ``voltage_std_v`` is the median RMS
        residual and ``voltage_correlation_time_s`` the median correlation time
        (:func:`voltage_error_statistics`). ``other`` sets the remaining fields.
        """
        if not residuals:
            raise ParameterError("At least one residual record is required.")
        statistics = [voltage_error_statistics(t, r) for t, r in residuals]
        return cls(
            voltage_std_v=float(np.median([rms for rms, _ in statistics])),
            voltage_correlation_time_s=float(np.median([tau for _, tau in statistics])),
            **other,
        )


def voltage_error_statistics(time_s: ArrayLike, residual_v: ArrayLike) -> tuple[float, float]:
    """RMS value [V] and correlation time [s] of a voltage-residual record.

    The correlation time is the integral time scale of the autocorrelation of the
    mean-removed residual, ``dt * (1/2 + sum of rho_k up to its first zero crossing)``,
    with ``dt`` the median sampling interval. Samples where the residual is NaN are
    dropped; the estimate assumes approximately uniform sampling.
    """
    time = np.asarray(time_s, dtype=float)
    residual = np.asarray(residual_v, dtype=float)
    if time.shape != residual.shape or time.ndim != 1:
        raise ParameterError("time_s and residual_v must be 1-D of equal length.")
    keep = np.isfinite(residual) & np.isfinite(time)
    if keep.sum() < 3:
        raise ParameterError("At least three finite residuals are required.")
    time, residual = time[keep], residual[keep]
    rms = float(np.sqrt(np.mean(residual**2)))
    centered = residual - residual.mean()
    n = centered.size
    spectrum = np.fft.rfft(centered, 2 * n)
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    if not autocovariance[0] > 1e-12 * n * max(rms**2, np.finfo(float).tiny):
        raise ParameterError(
            "The residual does not vary (a constant offset); its correlation time is undefined."
        )
    rho = autocovariance / autocovariance[0]
    negative = np.flatnonzero(rho <= 0.0)
    end = int(negative[0]) if negative.size else n
    dt = float(np.median(np.diff(time)))
    return rms, dt * (0.5 + float(rho[1:end].sum()))


@dataclass(frozen=True)
class StateEstimate:
    """Filter state at one time: mean, covariance and state names."""

    time_s: float
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    state_names: tuple[str, ...]

    @property
    def soc(self) -> float:
        """Estimated SOC."""
        return float(self.mean[0])

    @property
    def soc_std(self) -> float:
        """Standard deviation of the SOC estimate."""
        return float(math.sqrt(max(self.covariance[0, 0], 0.0)))

    def std(self) -> NDArray[np.float64]:
        """Standard deviation of each state."""
        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))


@dataclass
class StateEstimationResult:
    """Output of :meth:`ExtendedKalmanFilter.run`.

    Attributes
    ----------
    time_s, current_a, voltage_v, temperature_c
        The input data (``temperature_c`` is None when not used).
    state_names
        Names of the state columns.
    states, state_std
        Posterior (after the measurement update) mean and standard deviation of each
        state, shape ``(n_samples, n_states)``.
    predicted_voltage_v
        One-step-ahead voltage prediction before the update (prior).
    estimated_voltage_v
        Voltage of the posterior state.
    innovation_v, innovation_std_v
        Measured minus predicted voltage and its predicted standard deviation; NaN where
        no update was made.
    updated
        True where a measurement update was applied.
    n_soc_outside_ocv_domain
        Samples at which the predicted SOC lay outside the OCV domain (OCV evaluated at
        the nearest end; see the module notes).
    """

    time_s: NDArray[np.float64]
    current_a: NDArray[np.float64]
    voltage_v: NDArray[np.float64]
    temperature_c: NDArray[np.float64] | None
    state_names: tuple[str, ...]
    states: NDArray[np.float64]
    state_std: NDArray[np.float64]
    predicted_voltage_v: NDArray[np.float64]
    estimated_voltage_v: NDArray[np.float64]
    innovation_v: NDArray[np.float64]
    innovation_std_v: NDArray[np.float64]
    updated: NDArray[np.bool_]
    n_soc_outside_ocv_domain: int = 0
    noise: EKFNoise = field(default_factory=EKFNoise)

    def __len__(self) -> int:
        return int(self.time_s.size)

    @property
    def soc(self) -> NDArray[np.float64]:
        """Posterior SOC estimate."""
        return self.states[:, 0]

    @property
    def soc_std(self) -> NDArray[np.float64]:
        """Posterior SOC standard deviation."""
        return self.state_std[:, 0]

    @property
    def normalized_innovation_squared(self) -> NDArray[np.float64]:
        """``(innovation / innovation_std)**2``; chi-square(1) if the filter is consistent."""
        return (self.innovation_v / self.innovation_std_v) ** 2

    def nis_fraction_within_95(self) -> float:
        """Fraction of updates whose normalized innovation squared is below the chi-square
        95th percentile; about 0.95 for a consistent filter, lower if ``voltage_std_v``
        is too small."""
        nis = self.normalized_innovation_squared[self.updated]
        return float(np.mean(nis < CHI2_1DOF_95)) if nis.size else float("nan")

    def soc_error(self, reference_soc: ArrayLike) -> NDArray[np.float64]:
        """Estimated minus reference SOC at each sample."""
        reference = np.asarray(reference_soc, dtype=float)
        if reference.shape != self.soc.shape:
            raise ParameterError("reference_soc must have one value per sample.")
        return self.soc - reference

    def soc_metrics(self, reference_soc: ArrayLike, *, after_s: float = 0.0) -> dict[str, float]:
        """SOC error statistics against a reference, from ``time_s[0] + after_s`` on.

        Returns RMSE, maximum absolute error, mean (bias), and the fraction of samples
        whose error lies within the filter's own 3-sigma bound.
        """
        error = self.soc_error(reference_soc)
        keep = self.time_s >= self.time_s[0] + after_s
        e, s = error[keep], self.soc_std[keep]
        if e.size == 0:
            raise ParameterError("No samples after after_s.")
        return {
            "rmse": float(np.sqrt(np.mean(e**2))),
            "max_abs": float(np.max(np.abs(e))),
            "bias": float(np.mean(e)),
            "within_3_sigma": float(np.mean(np.abs(e) <= 3.0 * s)),
        }

    def to_frame(self) -> pd.DataFrame:
        """Inputs, states, standard deviations and innovations as a DataFrame."""
        columns: dict[str, Any] = {
            "time_s": self.time_s,
            "current_a": self.current_a,
            "voltage_v": self.voltage_v,
        }
        if self.temperature_c is not None:
            columns["temperature_c"] = self.temperature_c
        for j, name in enumerate(self.state_names):
            columns[name] = self.states[:, j]
            columns[f"{name}_std"] = self.state_std[:, j]
        columns["predicted_voltage_v"] = self.predicted_voltage_v
        columns["estimated_voltage_v"] = self.estimated_voltage_v
        columns["innovation_v"] = self.innovation_v
        columns["innovation_std_v"] = self.innovation_std_v
        columns["updated"] = self.updated
        return pd.DataFrame(columns)


@dataclass(frozen=True)
class _Values:
    """Circuit values at one or more SOC points (arrays of equal shape, or None)."""

    r0: NDArray[np.float64]
    branches: tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...]
    hysteresis_v: NDArray[np.float64] | None
    hysteresis_rate: NDArray[np.float64] | None
    exchange_current: NDArray[np.float64] | None
    limiting_current: NDArray[np.float64] | None
    diffusion_time: NDArray[np.float64] | None


def _values(parameters: Any, soc: NDArray[np.float64], temperature: float | None) -> _Values:
    if isinstance(parameters, TemperatureDependentParameters):
        v = parameters.evaluate(soc, np.full(soc.shape, temperature))
        branches = [(v.r1_ohm, v.c1_farad)]
        if v.r2_ohm is not None:
            branches.append((v.r2_ohm, v.c2_farad))  # type: ignore[arg-type]
        return _Values(
            v.r0_ohm,
            tuple(branches),
            v.hysteresis_v,
            v.hysteresis_rate,
            v.exchange_current_a,
            v.limiting_current_a,
            v.diffusion_time_s,
        )
    circuit = parameters.at_soc(soc)
    branches = [(circuit.r1_ohm, circuit.c1_farad)]
    if circuit.r2_ohm is not None:
        branches.append((circuit.r2_ohm, circuit.c2_farad))  # type: ignore[arg-type]

    def full(value: float | None) -> NDArray[np.float64] | None:
        return None if value is None else np.full(soc.shape, float(value))

    return _Values(
        np.asarray(circuit.r0_ohm, dtype=float),
        tuple(branches),
        full(parameters.hysteresis_v),
        full(parameters.hysteresis_rate),
        full(parameters.exchange_current_a),
        full(parameters.limiting_current_a),
        full(parameters.diffusion_time_s),
    )


def _rc_step(
    dt: float, resistance: float, tau: float, i0: float, i1: float, linear: bool
) -> tuple[float, float]:
    """Decay and forcing of the exact RC update ``v' = decay * v + forcing``."""
    x = dt / tau
    decay = math.exp(-x)
    gain = -math.expm1(-x)
    if not linear:
        return decay, resistance * gain * i0
    ramp = 1.0 - gain / x if x > 1e-4 else x / 2.0 - x**2 / 6.0 + x**3 / 24.0
    return decay, resistance * (gain * i0 + ramp * (i1 - i0))


class ExtendedKalmanFilter:
    """Extended Kalman filter for SOC and the other states of the Thevenin model.

    Parameters
    ----------
    parameters
        Calibrated parameters (:class:`~celltwin.models.TheveninParameters`,
        :class:`~celltwin.models.SOCDependentParameters` or
        :class:`~celltwin.models.TemperatureDependentParameters`). They are held fixed.
    ocv_curve
        Open-circuit voltage curve.
    noise
        Noise model; see :class:`EKFNoise`.
    current_interpolation
        ``"zoh"`` (default) or ``"linear"``, as in :class:`~celltwin.models.TheveninModel`.
    current_bias
        If True, add a state ``i_bias`` [A], the offset of the current sensor
        (measured = true + offset), modelled as a slow random walk
        (:attr:`EKFNoise.current_bias_rate`). Every state equation and the voltage use
        the corrected current ``measured - i_bias``.

    Notes
    -----
    Use :meth:`reset` and then :meth:`step` once per new sample for online use, or
    :meth:`run` for a complete record. See the module documentation for the equations.

    Examples
    --------
    >>> ekf = ExtendedKalmanFilter(params, ocv, EKFNoise(voltage_std_v=0.02))  # doctest: +SKIP
    >>> ekf.reset(initial_soc=0.5, initial_soc_std=0.2)  # doctest: +SKIP
    >>> for t, i, v in stream:  # doctest: +SKIP
    ...     estimate = ekf.step(t, i, v)
    """

    def __init__(
        self,
        parameters: Any,
        ocv_curve: OCVCurve,
        noise: EKFNoise | None = None,
        current_interpolation: CurrentInterpolation = "zoh",
        current_bias: bool = False,
    ) -> None:
        if not isinstance(
            parameters,
            TheveninParameters | SOCDependentParameters | TemperatureDependentParameters,
        ):
            raise ParameterError(
                "parameters must be TheveninParameters, SOCDependentParameters or "
                "TemperatureDependentParameters."
            )
        if not isinstance(ocv_curve, OCVCurve):
            raise ParameterError("ocv_curve must be an OCVCurve instance.")
        _check_interpolation(current_interpolation)
        self.parameters = parameters
        self.ocv_curve = ocv_curve
        self.noise = noise if noise is not None else EKFNoise()
        self.current_interpolation: CurrentInterpolation = current_interpolation
        self._soc_dependent = not isinstance(parameters, TheveninParameters)
        self._needs_temperature = isinstance(parameters, TemperatureDependentParameters) or bool(
            parameters.needs_temperature
        )

        names = ["soc"] + [f"vp{k + 1}" for k in range(parameters.n_rc)]
        if parameters.has_hysteresis:
            names.append("h")
        if parameters.has_concentration:
            names.append("x_d")
        if current_bias:
            names.append("i_bias")
        self.state_names: tuple[str, ...] = tuple(names)
        self._n_rc = parameters.n_rc
        self._ih = names.index("h") if "h" in names else None
        self._ix = names.index("x_d") if "x_d" in names else None
        self._ib = names.index("i_bias") if current_bias else None
        self._mean: NDArray[np.float64] | None = None
        self._cov: NDArray[np.float64] | None = None
        self._time: float | None = None
        self._current: float | None = None
        self._temperature: float | None = None
        self._capacity: float | None = None
        self._last_update: float | None = None
        self._capacity_scale = 1.0
        self._resistance_scale = 1.0

    def save_checkpoint(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically save an initialized filter, including its model and covariance.

        Call after ``reset`` or a successful ``step``. Existing files are protected
        unless ``overwrite=True``. See the persistence guide for schema and scope.
        """
        from celltwin.estimation.checkpoint import save_checkpoint

        return save_checkpoint(self, path, overwrite=overwrite)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> ExtendedKalmanFilter:
        """Load a self-contained checkpoint and resume with the next ``step``.

        Do not call ``reset`` or ``run`` to resume: both discard the restored state.
        The next timestamp must exceed the stored timestamp. Returns a base filter;
        subclass-specific behavior/state is not serialized. Malformed checkpoints
        raise ``ModelFormatError``; filesystem exceptions propagate unchanged.
        """
        from celltwin.estimation.checkpoint import load_checkpoint

        return load_checkpoint(path)

    # ------------------------------------------------------------------ state
    @property
    def needs_temperature(self) -> bool:
        """True if :meth:`step` and :meth:`run` require the cell temperature."""
        return self._needs_temperature

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.state_names)

    @property
    def capacity_scale(self) -> float:
        """Factor applied to the model capacity (1 = as calibrated)."""
        return self._capacity_scale

    @property
    def resistance_scale(self) -> float:
        """Factor applied to the instantaneous overpotential, i.e. R0 and the
        Butler-Volmer term (1 = as calibrated)."""
        return self._resistance_scale

    def set_parameter_corrections(
        self, *, capacity_scale: float | None = None, resistance_scale: float | None = None
    ) -> None:
        """Scale the model capacity and/or resistance from the next :meth:`step` on.

        The calibrated parameters are not modified. A value of None leaves that
        correction unchanged. Corrections survive :meth:`reset` (they describe the
        cell, not its state) and are saved in checkpoints.
        """
        for name, value in (
            ("capacity_scale", capacity_scale),
            ("resistance_scale", resistance_scale),
        ):
            if value is not None and not (np.isfinite(value) and value > 0.0):
                raise ParameterError(f"{name} must be positive and finite.")
        if capacity_scale is not None:
            self._capacity_scale = float(capacity_scale)
        if resistance_scale is not None:
            self._resistance_scale = float(resistance_scale)

    def _resistive_voltage(self, current_a: float, temperature: float | None) -> float:
        """Uncorrected instantaneous overpotential ``R0 I + eta_ct(I)`` [V] now."""
        assert self._mean is not None
        if self._ib is not None:
            current_a = current_a - float(self._mean[self._ib])
        curve = self.ocv_curve
        soc = min(max(float(self._mean[0]), curve.soc_min), curve.soc_max)
        values = _values(self.parameters, np.array([soc]), temperature)
        voltage = float(values.r0[0]) * current_a
        if values.exchange_current is not None:
            assert temperature is not None
            i_ex = float(values.exchange_current[0])
            voltage += float(charge_transfer_overpotential(current_a, i_ex, temperature))
        return voltage

    @property
    def state(self) -> StateEstimate:
        """Current estimate (after the latest :meth:`step`, or the prior after :meth:`reset`)."""
        if self._mean is None or self._cov is None:
            raise ParameterError("Call reset() first.")
        return StateEstimate(
            float("nan") if self._time is None else self._time,
            self._mean.copy(),
            self._cov.copy(),
            self.state_names,
        )

    def reset(
        self,
        initial_soc: float,
        initial_soc_std: float,
        *,
        initial_polarization_v: float | ArrayLike = 0.0,
        polarization_std_v: float = 0.005,
        initial_hysteresis: float = 0.0,
        hysteresis_std: float = 0.5,
        initial_diffusion_state: float = 0.0,
        diffusion_std: float = 0.05,
        initial_current_bias_a: float = 0.0,
        current_bias_std_a: float = 0.1,
    ) -> None:
        """Set the prior at the first sample that will be passed to :meth:`step`.

        ``initial_soc_std`` expresses how uncertain the initial SOC is (e.g. 0.2 for an
        unknown SOC, 0.01 after a full charge). The other states default to a relaxed
        cell with modest uncertainty; ``initial_polarization_v`` is a pair for two RC
        branches (a scalar is accepted only if 0). ``initial_current_bias_a`` and
        ``current_bias_std_a`` are the prior of the current-sensor offset (used only with
        ``current_bias=True``).
        """
        if not (np.isfinite(initial_soc) and 0.0 <= initial_soc <= 1.0):
            raise ParameterError("initial_soc must lie in [0, 1].")
        for name, value in (
            ("initial_soc_std", initial_soc_std),
            ("polarization_std_v", polarization_std_v),
            ("hysteresis_std", hysteresis_std),
            ("diffusion_std", diffusion_std),
            ("current_bias_std_a", current_bias_std_a),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ParameterError(f"{name} must be non-negative and finite.")
        rc = np.atleast_1d(np.asarray(initial_polarization_v, dtype=float))
        if rc.size == 1 and self._n_rc == 2:
            if rc[0] != 0.0:
                raise ParameterError(
                    "With two RC branches, initial_polarization_v must be a pair (Vp1, Vp2)."
                )
            rc = np.zeros(2)
        if rc.size != self._n_rc or not np.all(np.isfinite(rc)):
            raise ParameterError(f"initial_polarization_v must hold {self._n_rc} finite value(s).")
        mean = [float(initial_soc), *rc.tolist()]
        variance = [initial_soc_std**2] + [polarization_std_v**2] * self._n_rc
        if self._ih is not None:
            if not (np.isfinite(initial_hysteresis) and -1.0 <= initial_hysteresis <= 1.0):
                raise ParameterError("initial_hysteresis must lie in [-1, 1].")
            mean.append(float(initial_hysteresis))
            variance.append(hysteresis_std**2)
        if self._ix is not None:
            if not (np.isfinite(initial_diffusion_state) and abs(initial_diffusion_state) < 1.0):
                raise ParameterError("initial_diffusion_state must lie in (-1, 1).")
            mean.append(float(initial_diffusion_state))
            variance.append(diffusion_std**2)
        if self._ib is not None:
            if not np.isfinite(initial_current_bias_a):
                raise ParameterError("initial_current_bias_a must be finite.")
            mean.append(float(initial_current_bias_a))
            variance.append(current_bias_std_a**2)
        self._mean = np.array(mean)
        self._cov = np.diag(variance)
        self._time = self._current = self._temperature = self._capacity = None
        self._last_update = None

    # ------------------------------------------------------------------ filter
    def _check_temperature(self, temperature_c: float | None) -> float | None:
        if not self._needs_temperature:
            return None
        if temperature_c is None or not np.isfinite(temperature_c):
            raise ParameterError(
                "A finite temperature_c is required at every sample for these parameters "
                "(temperature-dependent, Butler-Volmer or concentration term)."
            )
        return float(temperature_c)

    def _predict(self, time_s: float, current_a: float, temperature: float | None) -> None:
        assert self._mean is not None
        assert self._cov is not None
        assert self._time is not None
        assert self._current is not None
        dt = time_s - self._time
        if not (np.isfinite(dt) and dt > 0.0):
            raise ParameterError("Sample times must be finite and strictly increasing.")
        linear = self.current_interpolation == "linear"
        bias = float(self._mean[self._ib]) if self._ib is not None else 0.0
        i0, i1 = self._current - bias, current_a - bias
        interval_current = 0.5 * (i0 + i1) if linear else i0
        assert self._capacity is not None
        capacity = self._capacity * self._capacity_scale
        d_soc = -interval_current * dt / (SECONDS_PER_HOUR * capacity)
        mid_temperature = (
            None
            if temperature is None or self._temperature is None
            else 0.5 * (temperature + self._temperature)
        )
        soc = float(self._mean[0])
        mid = soc + 0.5 * d_soc
        h = SOC_DERIVATIVE_STEP
        points = np.array([mid, mid - h, mid + h]) if self._soc_dependent else np.array([mid])
        values = _values(self.parameters, points, mid_temperature)

        n = self.n_states
        mean = self._mean.copy()
        jacobian = np.eye(n)
        input_gain = np.zeros(n)
        mean[0] = soc + d_soc
        # input_gain: response to a current error held constant over the interval
        input_gain[0] = -dt / (SECONDS_PER_HOUR * capacity)
        for k, (resistance, capacitance) in enumerate(values.branches):
            j = 1 + k
            r, c = float(resistance[0]), float(capacitance[0])
            decay, forcing = _rc_step(dt, r, r * c, i0, i1, linear)
            mean[j] = decay * self._mean[j] + forcing
            jacobian[j, j] = decay
            input_gain[j] = -r * math.expm1(-dt / (r * c))
            if self._ib is not None:
                jacobian[j, self._ib] = -input_gain[j]  # a bias shifts the current uniformly
            if self._soc_dependent:
                # d(mid)/d(soc) = 1, so central differences in the interval SOC
                lo = _rc_step(
                    dt, float(resistance[1]), float(resistance[1] * capacitance[1]), i0, i1, linear
                )
                hi = _rc_step(
                    dt, float(resistance[2]), float(resistance[2] * capacitance[2]), i0, i1, linear
                )
                v_lo = lo[0] * self._mean[j] + lo[1]
                v_hi = hi[0] * self._mean[j] + hi[1]
                jacobian[j, 0] = (v_hi - v_lo) / (2.0 * h)
                if self._ib is not None:
                    # the bias also moves the interval's midpoint SOC by dt / (7200 Q)
                    jacobian[j, self._ib] += (
                        jacobian[j, 0] * 0.5 * dt / (SECONDS_PER_HOUR * capacity)
                    )
        if self._ih is not None:
            j = self._ih
            rate = float(values.hysteresis_rate[0])  # type: ignore[index]
            x = rate * abs(interval_current) * dt / (SECONDS_PER_HOUR * capacity)
            decay = math.exp(-x)
            direction = float(np.sign(interval_current))
            mean[j] = decay * self._mean[j] + math.expm1(-x) * direction
            jacobian[j, j] = decay
            if self._ib is not None:
                # dh'/dx = -e^-x (h + sign I); dx/d(bias) = -rate sign(I) dt / (3600 Q)
                jacobian[j, self._ib] = (
                    decay
                    * (self._mean[j] + direction)
                    * rate
                    * direction
                    * dt
                    / (SECONDS_PER_HOUR * capacity)
                )
        if self._ix is not None:
            j = self._ix
            limiting = float(values.limiting_current[0])  # type: ignore[index]
            tau = float(values.diffusion_time[0])  # type: ignore[index]
            decay, forcing = _rc_step(dt, 1.0 / limiting, tau, i0, i1, linear)
            mean[j] = decay * self._mean[j] + forcing
            jacobian[j, j] = decay
            input_gain[j] = -math.expm1(-dt / tau) / limiting
            if self._ib is not None:
                jacobian[j, self._ib] = -input_gain[j]
        if self._ib is not None:
            jacobian[0, self._ib] = -input_gain[0]

        noise = self.noise
        rates = [noise.soc_rate] + [noise.polarization_rate_v] * self._n_rc
        if self._ih is not None:
            rates.append(noise.hysteresis_rate)
        if self._ix is not None:
            rates.append(noise.diffusion_rate)
        if self._ib is not None:
            rates.append(noise.current_bias_rate)
        process = np.diag(np.square(rates) * dt) + np.outer(input_gain, input_gain) * (
            noise.current_std_a**2
        )
        self._mean = mean
        self._cov = jacobian @ self._cov @ jacobian.T + process

    def _measurement(
        self,
        mean: NDArray[np.float64],
        current_a: float,
        temperature: float | None,
        jacobian: bool = True,
    ) -> tuple[float, NDArray[np.float64], float, bool]:
        """Predicted voltage, Jacobian, d(voltage)/d(current), and whether SOC was outside.

        ``current_a`` is the measured current; with a bias state the corrected current
        is used. With ``jacobian=False`` only the voltage is meaningful.
        """
        if self._ib is not None:
            current_a = current_a - float(mean[self._ib])
        curve = self.ocv_curve
        soc = float(mean[0])
        outside = not (curve.soc_min <= soc <= curve.soc_max)
        point = min(max(soc, curve.soc_min), curve.soc_max)
        h = SOC_DERIVATIVE_STEP
        derivatives = jacobian and self._soc_dependent
        points = np.array([point, point - h, point + h]) if derivatives else np.array([point])
        values = _values(self.parameters, points, temperature)
        scale = self._resistance_scale
        r0 = float(values.r0[0]) * scale
        ocv = float(curve.evaluate_or_nan(np.array([point]))[0])
        slope = float(curve.derivative(np.array([point]))[0]) if jacobian else 0.0
        if derivatives:
            dr0 = float(values.r0[2] - values.r0[1]) / (2.0 * h)
            slope -= current_a * dr0 * scale
        voltage = ocv - current_a * r0
        jac = np.zeros(self.n_states)
        jac[0] = slope
        di = -r0
        for k in range(self._n_rc):
            voltage -= float(mean[1 + k])
            jac[1 + k] = -1.0
        if self._ih is not None:
            magnitude = float(values.hysteresis_v[0])  # type: ignore[index]
            voltage += magnitude * float(mean[self._ih])
            jac[self._ih] = magnitude
        if values.exchange_current is not None:
            assert temperature is not None
            i_ex = float(values.exchange_current[0])
            voltage -= scale * float(charge_transfer_overpotential(current_a, i_ex, temperature))
            thermal_voltage = (
                MOLAR_GAS_CONSTANT
                * (temperature + 273.15)  # type: ignore[operator]
                / (CHARGE_TRANSFER_ALPHA * FARADAY_CONSTANT)
            )
            di -= scale * thermal_voltage / math.sqrt(4.0 * i_ex**2 + current_a**2)
        if self._ix is not None:
            x = float(mean[self._ix])
            voltage -= float(concentration_overpotential(x, temperature))  # type: ignore[arg-type]
            jac[self._ix] = (
                -2.0
                * MOLAR_GAS_CONSTANT
                * (temperature + 273.15)  # type: ignore[operator]
                / FARADAY_CONSTANT
                / (1.0 - x * x)
                if abs(x) < 1.0
                else np.nan
            )
        if self._ib is not None:
            jac[self._ib] = -di  # V depends on (measured - bias)
        return voltage, jac, di, outside

    def step(
        self,
        time_s: float,
        current_a: float,
        voltage_v: float,
        temperature_c: float | None = None,
    ) -> StateEstimate:
        """Process one sample: predict from the previous sample, then update with ``voltage_v``.

        The first call after :meth:`reset` makes no prediction (the prior is at this
        sample). ``voltage_v`` may be NaN (no update). ``temperature_c`` is required for
        temperature-dependent parameters and for Butler-Volmer or concentration terms.
        """
        self._step(time_s, current_a, voltage_v, temperature_c)
        return self.state

    def _step(
        self,
        time_s: float,
        current_a: float,
        voltage_v: float,
        temperature_c: float | None,
    ) -> tuple[float, float, float, float, bool, bool]:
        if self._mean is None or self._cov is None:
            raise ParameterError("Call reset() before step().")
        if not (np.isfinite(time_s) and np.isfinite(current_a)):
            raise ParameterError(
                "time_s and current_a must be finite; CellTwin does not fill missing values."
            )
        temperature = self._check_temperature(temperature_c)
        if self._time is None:
            if isinstance(self.parameters, TemperatureDependentParameters):
                self._capacity = self.parameters.capacity_at(temperature)  # type: ignore[arg-type]
            else:
                self._capacity = float(self.parameters.capacity_ah)
        else:
            self._predict(float(time_s), float(current_a), temperature)
        self._time, self._current, self._temperature = float(time_s), float(current_a), temperature

        predicted, jac, di, outside = self._measurement(self._mean, float(current_a), temperature)
        innovation = innovation_std = np.nan
        updated = False
        if np.isfinite(voltage_v) and np.isfinite(predicted) and np.all(np.isfinite(jac)):
            noise = self.noise
            inflation = 1.0
            if noise.voltage_correlation_time_s > 0.0 and self._last_update is not None:
                since = float(time_s) - self._last_update
                inflation = max(1.0, 2.0 * noise.voltage_correlation_time_s / since)
            r = noise.voltage_std_v**2 * inflation + (noise.current_std_a * di) ** 2
            pht = self._cov @ jac
            s = float(jac @ pht) + r
            gain = pht / s
            innovation = float(voltage_v) - predicted
            innovation_std = math.sqrt(s)
            self._mean = self._mean + gain * innovation
            a = np.eye(self.n_states) - np.outer(gain, jac)
            self._cov = a @ self._cov @ a.T + r * np.outer(gain, gain)
            self._cov = 0.5 * (self._cov + self._cov.T)
            if self._ih is not None:
                self._mean[self._ih] = min(max(self._mean[self._ih], -1.0), 1.0)
            updated = True
            self._last_update = float(time_s)
        estimated = self._measurement(self._mean, float(current_a), temperature, False)[0]
        return predicted, estimated, innovation, innovation_std, updated, outside

    def run(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        voltage_v: ArrayLike,
        initial_soc: float,
        initial_soc_std: float,
        *,
        temperature_c: ArrayLike | None = None,
        **reset_kwargs: Any,
    ) -> StateEstimationResult:
        """Reset the filter and process a complete record.

        ``voltage_v`` may contain NaN (those samples are predicted, not updated); time
        and current must be finite. ``reset_kwargs`` are passed to :meth:`reset`.
        """
        time = np.asarray(time_s, dtype=float)
        current = np.asarray(current_a, dtype=float)
        voltage = np.asarray(voltage_v, dtype=float)
        if time.ndim != 1 or current.shape != time.shape or voltage.shape != time.shape:
            raise ParameterError("time_s, current_a and voltage_v must be 1-D of equal length.")
        if time.size == 0:
            raise ParameterError("At least one sample is required.")
        if not (np.all(np.isfinite(time)) and np.all(np.isfinite(current))):
            raise ParameterError(
                "time_s and current_a must be finite; CellTwin does not fill missing values."
            )
        if np.any(np.diff(time) <= 0.0):
            raise ParameterError("time_s must be strictly increasing.")
        temperature = None
        if temperature_c is not None:
            temperature = np.array(
                np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape)
            )
        if self._needs_temperature and (
            temperature is None or not np.all(np.isfinite(temperature))
        ):
            raise ParameterError(
                "temperature_c with finite values at every sample is required for these "
                "parameters (temperature-dependent, Butler-Volmer or concentration term)."
            )
        self.reset(initial_soc, initial_soc_std, **reset_kwargs)
        n = time.size
        states = np.empty((n, self.n_states))
        std = np.empty((n, self.n_states))
        predicted = np.empty(n)
        estimated = np.empty(n)
        innovation = np.empty(n)
        innovation_std = np.empty(n)
        updated = np.zeros(n, dtype=bool)
        outside = 0
        temps = temperature.tolist() if temperature is not None else [None] * n
        for k, (t, i, v, temp) in enumerate(
            zip(time.tolist(), current.tolist(), voltage.tolist(), temps, strict=True)
        ):
            p, e, nu, s, u, o = self._step(t, i, v, temp)
            assert self._mean is not None
            assert self._cov is not None
            states[k] = self._mean
            std[k] = np.sqrt(np.clip(np.diag(self._cov), 0.0, None))
            predicted[k], estimated[k], innovation[k], innovation_std[k] = p, e, nu, s
            updated[k] = u
            outside += int(o)
        return StateEstimationResult(
            time_s=time,
            current_a=current,
            voltage_v=voltage,
            temperature_c=temperature if self._needs_temperature else None,
            state_names=self.state_names,
            states=states,
            state_std=std,
            predicted_voltage_v=predicted,
            estimated_voltage_v=estimated,
            innovation_v=innovation,
            innovation_std_v=innovation_std,
            updated=updated,
            n_soc_outside_ocv_domain=outside,
            noise=self.noise,
        )
