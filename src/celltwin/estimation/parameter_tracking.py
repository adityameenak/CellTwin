"""Joint online tracking of states (EKF), resistance and total capacity.

The extended Kalman filter estimates the states. Alongside it,
:class:`~celltwin.estimation.resistance.ResistanceEstimator` measures the
fast resistance from voltage steps and
:class:`~celltwin.estimation.capacity.CapacityEstimator` measures capacity from charge
between rest points. The capacity estimate is fed back into the filter as a correction
to the calibrated model; the resistance factor is only reported unless a new-cell
``resistance_baseline`` is given (or ``apply_resistance=True``). The calibrated
parameters themselves stay unchanged.

The two estimators run on separate information from the filter's voltage update, so a
slowly varying model error does not leak directly into them. They still depend on the
filter or model: the resistance estimate on the predicted non-ohmic voltage change, the
capacity estimate on the OCV curve.

The estimators' own memory (resistance variance, capacity segments) is not part of an
EKF checkpoint; the corrections applied to the filter are.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.estimation.capacity import CapacityEstimate, CapacityEstimator, CapacitySegment
from celltwin.estimation.resistance import ResistanceEstimator
from celltwin.estimation.state_estimation import ExtendedKalmanFilter
from celltwin.exceptions import ParameterError

SETTLED_FRACTION = 0.2
"""Allowed deviation from the final current while settling, as a part of the change."""


@dataclass(frozen=True)
class TrackedSample:
    """Estimates after one sample.

    ``resistance_scale`` and ``capacity_ah`` are NaN when the corresponding estimator is off.
    Before any information has arrived they hold the prior.
    """

    time_s: float
    soc: float
    soc_std: float
    resistance_scale: float
    resistance_scale_std: float
    capacity_ah: float
    capacity_std_ah: float


@dataclass
class ParameterTrackingResult:
    """Output of :meth:`ParameterTracker.run`: one value per sample, plus segments."""

    time_s: NDArray[np.float64]
    soc: NDArray[np.float64]
    soc_std: NDArray[np.float64]
    resistance_scale: NDArray[np.float64]
    resistance_scale_std: NDArray[np.float64]
    capacity_ah: NDArray[np.float64]
    capacity_std_ah: NDArray[np.float64]
    capacity_segments: list[CapacitySegment]
    n_resistance_updates: int
    n_rejected_rests: int
    n_broken_segments: int

    def to_frame(self) -> pd.DataFrame:
        """Per-sample estimates as a DataFrame."""
        names = (
            "time_s",
            "soc",
            "soc_std",
            "resistance_scale",
            "resistance_scale_std",
            "capacity_ah",
            "capacity_std_ah",
        )
        return pd.DataFrame({name: getattr(self, name) for name in names})


class ParameterTracker:
    """Run a filter with online resistance and capacity estimation.

    Parameters
    ----------
    estimator
        The state filter.
    resistance, capacity
        The parameter estimators; pass None to leave that parameter fixed.
    apply_capacity
        Feed the capacity estimate to the filter (default True).
    apply_resistance
        Feed the resistance factor to the filter. Default: only if
        ``resistance_baseline`` is given. The raw factor need not be 1 on a new cell,
        and applying it as it is made the SOC error larger on an unchanged cell (see the
        parameter-tracking guide).
    resistance_baseline
        Factor measured on the cell when new, under the same settings. The filter then
        receives ``factor / baseline``; the reported factor is unchanged.
    """

    def __init__(
        self,
        estimator: ExtendedKalmanFilter,
        *,
        resistance: ResistanceEstimator | None = None,
        capacity: CapacityEstimator | None = None,
        apply_resistance: bool | None = None,
        apply_capacity: bool = True,
        resistance_baseline: float | None = None,
    ) -> None:
        if resistance is None and capacity is None:
            raise ParameterError("Provide a resistance and/or a capacity estimator.")
        if resistance_baseline is not None:
            if resistance is None:
                raise ParameterError("resistance_baseline needs a resistance estimator.")
            if not (np.isfinite(resistance_baseline) and resistance_baseline > 0.0):
                raise ParameterError("resistance_baseline must be positive and finite.")
        if apply_resistance is None:
            apply_resistance = resistance_baseline is not None
        self.resistance_baseline = resistance_baseline
        self.estimator = estimator
        self.resistance = resistance
        self.capacity = capacity
        self.apply_resistance = apply_resistance
        self.apply_capacity = apply_capacity
        self._clear_windows()
        self._capacity_estimate: CapacityEstimate | None = None
        # A restored filter may already carry a correction: start from it, so the
        # estimator does not replace it with its own default prior. With a baseline,
        # a correction of 1 means "factor equal to the baseline".
        if resistance is not None and apply_resistance:
            carries = estimator.resistance_scale != 1.0
            unseeded = resistance_baseline is not None and resistance.initial_scale == 1.0
            if carries or unseeded:
                resistance.scale = estimator.resistance_scale * (resistance_baseline or 1.0)

    def _applied_resistance(self) -> float:
        """Correction for the filter: the factor, relative to the baseline if given."""
        assert self.resistance is not None
        return self.resistance.scale / (self.resistance_baseline or 1.0)

    def reset(
        self,
        initial_soc: float,
        initial_soc_std: float,
        *,
        initial_soc_is_reference: bool = False,
        **reset_kwargs: Any,
    ) -> None:
        """Reset the filter, the estimators and the corrections.

        With ``initial_soc_is_reference=True`` the initial SOC and its uncertainty are
        also used as the first point of a capacity segment; only set it when the SOC is
        known independently, e.g. right after a full charge. Other keyword arguments
        go to :meth:`ExtendedKalmanFilter.reset`.
        """
        self.estimator.set_parameter_corrections(capacity_scale=1.0, resistance_scale=1.0)
        self.estimator.reset(initial_soc, initial_soc_std, **reset_kwargs)
        self._clear_windows()
        self._capacity_estimate = None
        if self.resistance is not None:
            self.resistance.reset()
            # Without information the cell is assumed unchanged from the baseline.
            if self.resistance_baseline is not None and self.resistance.initial_scale == 1.0:
                self.resistance.scale = self.resistance_baseline
            if self.apply_resistance:
                self.estimator.set_parameter_corrections(
                    resistance_scale=self._applied_resistance()
                )
        if self.capacity is not None:
            self.capacity.reset()
            if initial_soc_is_reference:
                self.capacity.set_soc_anchor(initial_soc, initial_soc_std)
        elif initial_soc_is_reference:
            raise ParameterError("initial_soc_is_reference needs a capacity estimator.")

    def step(
        self,
        time_s: float,
        current_a: float,
        voltage_v: float,
        temperature_c: float | None = None,
    ) -> TrackedSample:
        """Process one sample."""
        ekf = self.estimator
        scale_used = ekf.resistance_scale
        predicted, estimated, _, _, _, _ = ekf._step(time_s, current_a, voltage_v, temperature_c)
        if self.resistance is not None:
            self._update_resistance(
                float(time_s), float(current_a), float(voltage_v), predicted, estimated, scale_used
            )

        if self.capacity is not None:
            added = self.capacity.step(time_s, current_a, voltage_v, temperature_c)
            carried = self._capacity_estimate is None and bool(self.capacity.segments)
            if added or carried:
                self._use_capacity()
        return self._sample()

    def _clear_windows(self) -> None:
        # (time, voltage, accumulated model change, resistive voltage, current)
        self._window: deque[tuple[float, float, float, float, float]] = deque()
        self._model_change = 0.0
        self._last_sample: tuple[float, float] | None = None  # time, non-resistive voltage
        self._last_update_s = -np.inf

    def _update_resistance(
        self,
        time_s: float,
        current_a: float,
        voltage_v: float,
        predicted: float,
        estimated: float,
        scale_used: float,
    ) -> None:
        resistance = self.resistance
        assert resistance is not None
        ekf = self.estimator
        resistive = ekf._resistive_voltage(current_a, ekf._temperature)
        prior = predicted + scale_used * resistive  # model voltage without that drop
        if self._last_sample is not None:
            last_time, last_posterior = self._last_sample
            resistance.predict(time_s - last_time)
            if np.isfinite(prior) and np.isfinite(last_posterior):
                # prediction only: state corrections between samples are left out
                self._model_change += prior - last_posterior
            else:
                self._window.clear()
        self._last_sample = (time_s, estimated + scale_used * resistive)
        if not np.isfinite(voltage_v):
            return

        window = self._window
        # tolerance: sample times carry floating-point roundoff
        newest = time_s - resistance.window_s + 1e-6
        while len(window) > 1 and window[1][0] <= newest:
            window.popleft()
        if window:
            start, voltage_0, change_0, resistive_0, current_0 = window[0]
            if (
                start <= newest
                and time_s - start <= resistance.max_window_s + 1e-6
                and start >= self._last_update_s  # windows do not overlap
                and abs(current_a - current_0) >= resistance.min_current_step_a
                and self._settled(time_s, current_a, abs(current_a - current_0))
            ):
                unexplained = (voltage_v - voltage_0) - (self._model_change - change_0)
                resistance.update(unexplained, -(resistive - resistive_0))
                self._last_update_s = time_s
                if self.apply_resistance:
                    ekf.set_parameter_corrections(resistance_scale=self._applied_resistance())
        window.append((time_s, voltage_v, self._model_change, resistive, current_a))

    def _settled(self, time_s: float, current_a: float, change_a: float) -> bool:
        """True if the current was already near ``current_a`` for ``settle_s``."""
        assert self.resistance is not None
        since = time_s - self.resistance.settle_s - 1e-6
        for sample_time, _, _, _, sample_current in reversed(self._window):
            if sample_time < since:
                break
            if abs(sample_current - current_a) > SETTLED_FRACTION * change_a:
                return False
        return True

    def finalize(self) -> TrackedSample:
        """Evaluate a rest still open at the end of a record."""
        if self.capacity is not None and self.capacity.finalize():
            self._use_capacity()
        return self._sample()

    def _use_capacity(self) -> None:
        assert self.capacity is not None
        self._capacity_estimate = self.capacity.estimate()
        base = self.estimator._capacity
        usable = not self._capacity_estimate.at_search_bound
        if self.apply_capacity and usable and base is not None:
            self.estimator.set_parameter_corrections(
                capacity_scale=self._capacity_estimate.capacity_ah / base
            )

    def _sample(self) -> TrackedSample:
        state = self.estimator.state
        r0 = r0_std = capacity = capacity_std = float("nan")
        if self.resistance is not None:
            r0, r0_std = self.resistance.scale, self.resistance.std
        if self.capacity is not None:
            if self._capacity_estimate is None:
                self._capacity_estimate = self.capacity.estimate()
            capacity = self._capacity_estimate.capacity_ah
            capacity_std = self._capacity_estimate.std_ah
        return TrackedSample(
            state.time_s, state.soc, state.soc_std, r0, r0_std, capacity, capacity_std
        )

    def run(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        voltage_v: ArrayLike,
        initial_soc: float,
        initial_soc_std: float,
        *,
        temperature_c: ArrayLike | None = None,
        initial_soc_is_reference: bool = False,
        **reset_kwargs: Any,
    ) -> ParameterTrackingResult:
        """Reset, process a complete record and evaluate a final rest."""
        time = np.asarray(time_s, dtype=float)
        current = np.asarray(current_a, dtype=float)
        voltage = np.asarray(voltage_v, dtype=float)
        if time.ndim != 1 or current.shape != time.shape or voltage.shape != time.shape:
            raise ParameterError("time_s, current_a and voltage_v must be 1-D of equal length.")
        if time.size == 0:
            raise ParameterError("At least one sample is required.")
        temps: list[float | None] = [None] * time.size
        if temperature_c is not None:
            temps = np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape).tolist()
        self.reset(
            initial_soc,
            initial_soc_std,
            initial_soc_is_reference=initial_soc_is_reference,
            **reset_kwargs,
        )
        samples = [
            self.step(t, i, v, temp)
            for t, i, v, temp in zip(
                time.tolist(), current.tolist(), voltage.tolist(), temps, strict=True
            )
        ]
        samples[-1] = self.finalize()

        def column(name: str) -> NDArray[np.float64]:
            return np.array([getattr(sample, name) for sample in samples], dtype=float)

        capacity = self.capacity
        return ParameterTrackingResult(
            time_s=time,
            soc=column("soc"),
            soc_std=column("soc_std"),
            resistance_scale=column("resistance_scale"),
            resistance_scale_std=column("resistance_scale_std"),
            capacity_ah=column("capacity_ah"),
            capacity_std_ah=column("capacity_std_ah"),
            capacity_segments=[] if capacity is None else list(capacity.segments),
            n_resistance_updates=0 if self.resistance is None else self.resistance.n_updates,
            n_rejected_rests=0 if capacity is None else capacity.n_rejected_rests,
            n_broken_segments=0 if capacity is None else capacity.n_broken_segments,
        )
