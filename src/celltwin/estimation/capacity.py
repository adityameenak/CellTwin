r"""Online total-capacity estimation from charge throughput between rest points.

Method
------
Total capacity :math:`Q` links the charge removed between two instants to the change of
SOC between them, :math:`\Delta q = Q\,(z_{start} - z_{end})`. The SOC values come from
the open-circuit voltage of a *rested* cell, so they do not depend on the capacity the
model assumes (reading them from a filter that itself integrates current with an assumed
capacity would pull the estimate towards that assumption).

Both sides are uncertain, mainly the SOC change (rest voltage not fully relaxed,
hysteresis, OCV curve error), so ordinary least squares of :math:`\Delta q` on
:math:`x = \Delta z` is biased low. The estimate minimizes the weighted total
least-squares cost over all segments :math:`k`, with a prior :math:`Q_0 \pm \sigma_0`:

.. math::

    \chi^2(Q) = \frac{(Q - Q_0)^2}{\sigma_0^2}
        + \sum_k \lambda^{n-k} \frac{(\Delta q_k - Q x_k)^2}
                                      {\sigma_{q,k}^2 + Q^2 \sigma_{x,k}^2}

where :math:`\lambda \le 1` is a forgetting factor that lets the estimate follow a
fading capacity. This is a one-dimensional problem, minimized numerically over the
stored segments (no recursive approximation). The reported standard deviation follows
from the curvature of :math:`\chi^2`, inflated when the segments disagree by more than
their stated uncertainties. Consecutive segments share a rest point; the correlation
this introduces is neglected.

Rest points
-----------
A rest is a run of samples with :math:`|I| \le` ``rest_current_a`` lasting at least
``min_rest_s``. Its last measured voltage, corrected for hysteresis,
is inverted through the OCV curve. Remaining polarization is not modelled and must be
covered by ``rest_voltage_std_v``. A segment is formed between two rest points (or a
known SOC given with :meth:`CapacityEstimator.set_soc_anchor`) whose SOC differs by at
least ``min_soc_change``.

Hysteresis correction
---------------------
The correction is the hysteresis voltage times the tracked hysteresis state. The model's
value comes from fitting the response under load and need not equal the hysteresis left
in a rested cell. An error in it has the same cause at every rest, so unlike the other
errors it does **not** average out over segments. It is therefore added to the standard
deviation separately: with relative standard uncertainty :math:`f`
(``hysteresis_uncertainty``), the SOC of each rest shifts by :math:`f V_h / (dU/dz)`
times one common unknown, and the resulting first-order change of :math:`Q` is added in
quadrature. It does not change the estimate itself. If the rested hysteresis has been
measured, pass it as ``rest_hysteresis_v``.

Nothing is filled in: a missing current, or a time gap longer than ``max_gap_s`` while
current flows, discards the open segment (counted in
:attr:`CapacityEstimator.n_broken_segments`). A rest whose voltage is outside the OCV
range gives no rest point (:attr:`CapacityEstimator.n_rejected_rests`).

Reference for the total-least-squares treatment of capacity estimation: G. L. Plett,
"Recursive approximate weighted total least squares estimation of battery cell total
capacity", Journal of Power Sources 196(4), 2319-2331, 2011.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from celltwin.estimation.state_estimation import _values
from celltwin.exceptions import ParameterError
from celltwin.models.electrical import CurrentInterpolation, _check_interpolation
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import TemperatureDependentParameters
from celltwin.utils.units import SECONDS_PER_HOUR

SEARCH_RANGE = (0.3, 1.7)
"""Capacity search interval, as multiples of the prior capacity."""

MIN_SOC_STD = 0.005
"""Smallest SOC standard deviation assigned to a rest point."""


@dataclass(frozen=True)
class CapacitySegment:
    """One charge/SOC observation between two rest points.

    ``charge_ah`` is the net discharged charge and ``soc_change`` the SOC *decrease*
    over the segment (both negative for a charging segment). ``soc_change_bias`` is the
    shift of ``soc_change`` for a one-standard-deviation error of the hysteresis
    correction, common to all segments.
    """

    start_time_s: float
    end_time_s: float
    charge_ah: float
    soc_change: float
    charge_std_ah: float
    soc_change_std: float
    soc_change_bias: float = 0.0


@dataclass(frozen=True)
class CapacityEstimate:
    """Capacity estimate; with no segments it is the prior.

    ``at_search_bound`` means the data point outside the search range; such a value
    should not be used.
    """

    capacity_ah: float
    std_ah: float
    n_segments: int
    reduced_chi_square: float
    at_search_bound: bool


@dataclass(frozen=True)
class _Position:
    time_s: float
    charge_ah: float
    offset_integral_s: float
    noise_integral_s2: float


@dataclass(frozen=True)
class _Anchor:
    position: _Position
    soc: float
    soc_std: float
    soc_bias: float = 0.0


class CapacityEstimator:
    """Estimate total capacity from measured current and rested voltage.

    Parameters
    ----------
    parameters
        Model parameters (used for the nominal capacity and the hysteresis).
    ocv_curve
        Strictly increasing open-circuit voltage curve.
    prior_capacity_ah
        Prior capacity; defaults to the model capacity (at the first sample's
        temperature for temperature-dependent parameters).
    prior_std_ah
        Prior standard deviation; defaults to 20 % of the prior capacity.
    rest_current_a
        Largest current magnitude counted as rest; defaults to C/100.
    min_rest_s
        Shortest rest that yields a rest point.
    rest_voltage_std_v
        Uncertainty of a rest voltage as an OCV reading, independent between rests.
    rest_hysteresis_v
        Hysteresis voltage left in a rested cell; defaults to the model's value. Needs a
        model with hysteresis, which supplies the hysteresis state.
    hysteresis_uncertainty
        Relative standard uncertainty of that voltage, common to all rests.
    min_soc_change
        Smallest SOC difference between the two ends of a segment.
    current_std_a, current_offset_std_a
        Current-sensor noise and offset uncertainty, propagated into the charge.
    forgetting
        Weight factor per newer segment, in (0, 1]; 1 weights all segments equally.
    max_gap_s
        Longest sampling gap bridged while current flows.
    initial_hysteresis
        Hysteresis state at the first sample, in [-1, 1].
    previous_segments
        Segments measured in earlier records of the same cell, oldest first. They are
        restored by :meth:`reset`. Nothing else carries over between records: charge
        cannot be counted across an unlogged interval.
    current_interpolation
        ``"zoh"`` or ``"linear"``, as in :class:`~celltwin.models.TheveninModel`.
    """

    def __init__(
        self,
        parameters: Any,
        ocv_curve: OCVCurve,
        *,
        prior_capacity_ah: float | None = None,
        prior_std_ah: float | None = None,
        rest_current_a: float | None = None,
        min_rest_s: float = 600.0,
        rest_voltage_std_v: float = 0.01,
        rest_hysteresis_v: float | None = None,
        hysteresis_uncertainty: float = 1.0,
        min_soc_change: float = 0.3,
        current_std_a: float = 0.0,
        current_offset_std_a: float = 0.0,
        forgetting: float = 1.0,
        max_gap_s: float = 120.0,
        initial_hysteresis: float = 0.0,
        current_interpolation: CurrentInterpolation = "zoh",
        previous_segments: Sequence[CapacitySegment] = (),
    ) -> None:
        if not ocv_curve.is_monotonic:
            raise ParameterError("Capacity estimation needs a strictly increasing OCV curve.")
        _check_interpolation(current_interpolation)
        for name, optional in (
            ("prior_capacity_ah", prior_capacity_ah),
            ("prior_std_ah", prior_std_ah),
            ("rest_current_a", rest_current_a),
        ):
            if optional is not None and not (np.isfinite(optional) and optional > 0.0):
                raise ParameterError(f"{name} must be positive and finite.")
        for name, value in (("rest_voltage_std_v", rest_voltage_std_v), ("max_gap_s", max_gap_s)):
            if not (np.isfinite(value) and value > 0.0):
                raise ParameterError(f"{name} must be positive and finite.")
        for name, value in (
            ("min_rest_s", min_rest_s),
            ("current_std_a", current_std_a),
            ("current_offset_std_a", current_offset_std_a),
            ("hysteresis_uncertainty", hysteresis_uncertainty),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ParameterError(f"{name} must be non-negative and finite.")
        if rest_hysteresis_v is not None:
            if not (np.isfinite(rest_hysteresis_v) and rest_hysteresis_v >= 0.0):
                raise ParameterError("rest_hysteresis_v must be non-negative and finite.")
            if not parameters.has_hysteresis:
                raise ParameterError("rest_hysteresis_v needs a model with hysteresis.")
        if not 0.0 < min_soc_change <= 1.0:
            raise ParameterError("min_soc_change must lie in (0, 1].")
        if not 0.0 < forgetting <= 1.0:
            raise ParameterError("forgetting must lie in (0, 1].")
        if not -1.0 <= initial_hysteresis <= 1.0:
            raise ParameterError("initial_hysteresis must lie in [-1, 1].")
        self.parameters = parameters
        self.ocv_curve = ocv_curve
        self.min_rest_s = min_rest_s
        self.rest_voltage_std_v = rest_voltage_std_v
        self.rest_hysteresis_v = rest_hysteresis_v
        self.hysteresis_uncertainty = hysteresis_uncertainty
        self.min_soc_change = min_soc_change
        self.current_std_a = current_std_a
        self.current_offset_std_a = current_offset_std_a
        self.forgetting = forgetting
        self.max_gap_s = max_gap_s
        self.initial_hysteresis = initial_hysteresis
        self.current_interpolation: CurrentInterpolation = current_interpolation
        self._prior_capacity = prior_capacity_ah
        self._prior_std = prior_std_ah
        self._rest_current = rest_current_a
        self.previous_segments = tuple(previous_segments)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Discard all samples and the segments measured since construction."""
        self.segments: list[CapacitySegment] = list(self.previous_segments)
        self.n_rejected_rests = 0
        self.n_broken_segments = 0
        self._hysteresis = self.initial_hysteresis
        self._time: float | None = None
        self._current = 0.0
        self._temperature: float | None = None
        self._nominal: float | None = None
        self._charge = 0.0
        self._offset_integral = 0.0
        self._noise_integral = 0.0
        self._anchor: _Anchor | None = None
        self._pending: tuple[float, float] | None = None
        self._clear_rest()

    def _clear_rest(self) -> None:
        self._rest_start: float | None = None
        # voltage, temperature and the charge position when the voltage was measured
        self._rest_sample: tuple[float, float | None, _Position] | None = None
        self._rest_used = False

    def _nominal_capacity(self, temperature: float | None) -> float:
        if self._prior_capacity is not None:
            return self._prior_capacity
        if isinstance(self.parameters, TemperatureDependentParameters):
            if temperature is None:
                raise ParameterError("temperature_c is required for these parameters.")
            return float(self.parameters.capacity_at(temperature))
        return float(self.parameters.capacity_ah)

    def set_soc_anchor(self, soc: float, soc_std: float) -> None:
        """Declare the SOC known at the latest sample (or at the first, if none yet).

        Use it, for example, right after a full charge.
        """
        if not (0.0 <= soc <= 1.0 and np.isfinite(soc_std) and soc_std >= 0.0):
            raise ParameterError("soc must lie in [0, 1] and soc_std be non-negative.")
        if self._time is None:
            self._pending = (float(soc), float(soc_std))
        else:
            self._anchor = _Anchor(self._position(self._time), float(soc), float(soc_std))

    def _position(self, time_s: float) -> _Position:
        return _Position(time_s, self._charge, self._offset_integral, self._noise_integral)

    # ------------------------------------------------------------------ samples
    def step(
        self,
        time_s: float,
        current_a: float,
        voltage_v: float,
        temperature_c: float | None = None,
    ) -> bool:
        """Process one sample; return True if a new segment was added.

        A rest is evaluated when it ends (current resumes). Call :meth:`finalize` after
        the last sample of a record that ends at rest.
        """
        if not np.isfinite(time_s):
            raise ParameterError("time_s must be finite.")
        temperature = (
            None if temperature_c is None or not np.isfinite(temperature_c) else temperature_c
        )
        if self._time is not None and not time_s > self._time:
            raise ParameterError("Sample times must be strictly increasing.")
        if temperature is None and isinstance(self.parameters, TemperatureDependentParameters):
            raise ParameterError("A finite temperature_c is required for these parameters.")
        if self._nominal is None:
            self._nominal = self._nominal_capacity(temperature)
        limit = self._rest_current if self._rest_current is not None else self._nominal / 100.0

        if not np.isfinite(current_a):
            self._break()
            self._time, self._current = float(time_s), float("nan")
            return False

        added = False
        if self._time is not None and np.isfinite(self._current):
            dt = time_s - self._time
            flowing = abs(self._current) > limit or abs(current_a) > limit
            if dt > self.max_gap_s and flowing:
                self._break()
            else:
                self._integrate(dt, float(current_a), temperature)

        resting = abs(current_a) <= limit
        if not resting:
            added = self._close_rest()
            self._clear_rest()
        self._time, self._current = float(time_s), float(current_a)
        self._temperature = temperature
        if self._pending is not None:
            self._anchor = _Anchor(self._position(self._time), *self._pending)
            self._pending = None
        if resting:
            if self._rest_start is None:
                self._rest_start = self._time
            if np.isfinite(voltage_v):
                self._rest_sample = (float(voltage_v), temperature, self._position(self._time))
        return added

    def finalize(self) -> bool:
        """Evaluate a rest still open at the last sample; True if a segment was added."""
        return self._close_rest()

    def _break(self) -> None:
        if self._anchor is not None:
            self.n_broken_segments += 1
        self._anchor = None
        self._clear_rest()

    def _integrate(self, dt: float, current_a: float, temperature: float | None) -> None:
        linear = self.current_interpolation == "linear"
        mean = 0.5 * (self._current + current_a) if linear else self._current
        charge = mean * dt / SECONDS_PER_HOUR
        self._charge += charge
        self._offset_integral += dt
        self._noise_integral += dt**2
        if self.parameters.has_hysteresis and mean != 0.0:
            assert self._nominal is not None
            soc = self._anchor.soc if self._anchor is not None else 0.5
            values = _values(self.parameters, np.array([soc]), temperature)
            rate = float(values.hysteresis_rate[0])  # type: ignore[index]
            x = rate * abs(charge) / self._nominal
            direction = math.copysign(1.0, mean)
            self._hysteresis = math.exp(-x) * self._hysteresis + math.expm1(-x) * direction

    def _rest_soc(
        self, voltage_v: float, temperature: float | None
    ) -> tuple[float, float, float] | None:
        """SOC, its independent and its common uncertainty from a rested voltage.

        None if the voltage is outside the OCV range.
        """
        curve = self.ocv_curve
        low, high = float(curve.voltage_v[0]), float(curve.voltage_v[-1])
        offset = 0.0
        soc = 0.5
        for _ in range(3 if self.parameters.has_hysteresis else 1):
            if self.parameters.has_hysteresis:
                magnitude = self.rest_hysteresis_v
                if magnitude is None:
                    values = _values(self.parameters, np.array([soc]), temperature)
                    magnitude = float(values.hysteresis_v[0])  # type: ignore[index]
                offset = magnitude * self._hysteresis
            relaxed = voltage_v - offset
            if not low <= relaxed <= high:
                return None
            soc = float(curve.inverse(relaxed))
        slope = float(curve.derivative(np.array([soc]))[0])
        if not slope > 0.0:
            return None
        soc_std = max(self.rest_voltage_std_v / slope, MIN_SOC_STD)
        return soc, soc_std, self.hysteresis_uncertainty * offset / slope

    def _close_rest(self) -> bool:
        if self._rest_used or self._rest_start is None or self._rest_sample is None:
            return False
        voltage, temperature, position = self._rest_sample
        if position.time_s - self._rest_start < self.min_rest_s:
            return False
        self._rest_used = True
        reading = self._rest_soc(voltage, temperature)
        if reading is None:
            self.n_rejected_rests += 1
            return False
        new = _Anchor(position, *reading)
        old = self._anchor
        if old is None:
            self._anchor = new
            return False
        change = old.soc - new.soc
        if abs(change) < self.min_soc_change:
            return False
        duration = new.position.offset_integral_s - old.position.offset_integral_s
        noise = new.position.noise_integral_s2 - old.position.noise_integral_s2
        charge_std = math.hypot(
            self.current_std_a * math.sqrt(max(noise, 0.0)),
            self.current_offset_std_a * duration,
        )
        self.segments.append(
            CapacitySegment(
                old.position.time_s,
                new.position.time_s,
                new.position.charge_ah - old.position.charge_ah,
                change,
                charge_std / SECONDS_PER_HOUR,
                math.hypot(old.soc_std, new.soc_std),
                old.soc_bias - new.soc_bias,
            )
        )
        self._anchor = new
        return True

    # ------------------------------------------------------------------ estimate
    def estimate(self) -> CapacityEstimate:
        """Weighted total least-squares capacity from the segments collected so far."""
        prior = self._nominal if self._nominal is not None else self._nominal_capacity(None)
        std = self._prior_std if self._prior_std is not None else 0.2 * prior
        n = len(self.segments)
        if n == 0:
            return CapacityEstimate(prior, std, 0, float("nan"), False)
        charge = np.array([s.charge_ah for s in self.segments])
        change = np.array([s.soc_change for s in self.segments])
        charge_var = np.array([s.charge_std_ah**2 for s in self.segments])
        change_var = np.array([s.soc_change_std**2 for s in self.segments])
        weight = self.forgetting ** np.arange(n - 1, -1, -1, dtype=float)

        def data_cost(q: float) -> float:
            variance = charge_var + q**2 * change_var
            return float(np.sum(weight * (charge - q * change) ** 2 / variance))

        def cost(q: float) -> float:
            return ((q - prior) / std) ** 2 + data_cost(q)

        low, high = SEARCH_RANGE[0] * prior, SEARCH_RANGE[1] * prior
        grid = np.linspace(low, high, 281)
        best = int(np.argmin([cost(float(q)) for q in grid]))
        result = minimize_scalar(
            cost,
            bounds=(float(grid[max(best - 1, 0)]), float(grid[min(best + 1, grid.size - 1)])),
            method="bounded",
            options={"xatol": 1e-9},
        )
        q = float(result.x)
        h = 1e-4 * prior
        curvature = (cost(q + h) - 2.0 * cost(q) + cost(q - h)) / h**2
        reduced = data_cost(q) / max(float(np.sum(weight)) - 1.0, 1.0)
        sigma = math.sqrt(2.0 / curvature) if curvature > 0.0 else std
        sigma *= math.sqrt(max(reduced, 1.0))
        # common hysteresis error: first-order shift of the minimum, added separately
        bias = np.array([s.soc_change_bias for s in self.segments])
        variance = charge_var + q**2 * change_var
        information = float(np.sum(weight * change**2 / variance)) + 1.0 / std**2
        shift = q * float(np.sum(weight * change * bias / variance)) / information
        sigma = math.hypot(sigma, shift)
        at_bound = best in (0, grid.size - 1)
        return CapacityEstimate(q, sigma, n, reduced, at_bound)
