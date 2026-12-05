"""Open-circuit voltage from a low-rate (e.g. C/20) discharge/charge test.

Method
------
A low-rate test gives a *pseudo*-OCV: the terminal voltage still contains a small
overpotential (``I * R`` and slow diffusion terms) and the OCV hysteresis between
charge and discharge. The standard approximation used here (see e.g. Plett,
*Battery Management Systems, Vol. I*, 2015) is:

1. Take the longest continuous discharge and the longest continuous charge segment.
2. Define SOC on each branch by its own charge throughput: on discharge,
   ``SOC = 1 - q/Q_dis`` (the cell is assumed full at the start and empty at the
   cut-off); on charge, ``SOC = q/Q_chg`` (empty at the start, full at the end).
   Normalizing the charge branch by its own throughput absorbs Coulombic inefficiency
   and the small extra charge needed to reach the upper limit.
3. Average the two branches on a common SOC grid. The overpotential and hysteresis
   are assumed to be symmetric, so they cancel in the average.

The SOC scale of the resulting curve is defined by the low-rate **discharge capacity**,
which should therefore be used as the model capacity together with this curve.

Limitations: asymmetric hysteresis or overpotential biases the average; the branch
ends are distorted by the voltage limits (end of discharge at the cut-off, start of
charge from a partly relaxed state); and temperature effects during the long test are
ignored. Check the result against relaxed rest voltages where available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from celltwin.models.ocv import OCVCurve, OCVInterpolation
from celltwin.utils.arrays import validate_time_current
from celltwin.utils.units import SECONDS_PER_HOUR


@dataclass
class PseudoOCVResult:
    """Pseudo-OCV curve and diagnostics from a low-rate test.

    Attributes
    ----------
    curve
        Averaged OCV-SOC curve (or a single branch, see ``method``).
    soc
        Common SOC grid.
    discharge_voltage_v, charge_voltage_v
        Branch voltages interpolated onto ``soc`` [V].
    discharge_capacity_ah, charge_capacity_ah
        Charge throughput of the two branches [Ah].
    method
        ``"average"``, ``"discharge"`` or ``"charge"``.
    """

    curve: OCVCurve
    soc: NDArray[np.float64]
    discharge_voltage_v: NDArray[np.float64]
    charge_voltage_v: NDArray[np.float64]
    discharge_capacity_ah: float
    charge_capacity_ah: float
    method: str

    @property
    def branch_gap_v(self) -> NDArray[np.float64]:
        """Charge minus discharge branch voltage [V]: hysteresis plus twice the overpotential."""
        return self.charge_voltage_v - self.discharge_voltage_v

    def hysteresis_bound_v(
        self,
        current_a: float,
        resistance_ohm: float = 0.0,
        soc_range: tuple[float, float] = (0.2, 0.8),
    ) -> float:
        """Upper bound [V] on the hysteresis magnitude ``M`` implied by this test.

        Half of :attr:`branch_gap_v` is hysteresis plus the overpotential of the test
        current. Subtracting ``current_a * resistance_ohm`` removes an estimate of the
        overpotential. A short-time resistance (for example from pulses) is smaller
        than the one acting in a slow test, so the result then errs high, which is the
        safe side for a bound. Pass it as ``bounds={"M": (lower, bound)}`` to a fit:
        pulse data alone often cannot tell hysteresis from slow relaxation.

        Parameters
        ----------
        current_a
            Magnitude of the low-rate current [A].
        resistance_ohm
            Resistance used to estimate the overpotential; 0 keeps the whole half gap.
        soc_range
            The median over this SOC range is returned. The ends of the range are
            avoided by default: there the gap mostly reflects the steep OCV.

        Raises
        ------
        ValueError
            If the test lacks a branch, an argument is invalid, or the overpotential
            estimate accounts for the whole gap.
        """
        if self.method != "average":
            raise ValueError("A hysteresis bound needs both branches (method='average').")
        if not (np.isfinite(current_a) and current_a > 0):
            raise ValueError("current_a must be positive and finite.")
        if not (np.isfinite(resistance_ohm) and resistance_ohm >= 0):
            raise ValueError("resistance_ohm must be non-negative and finite.")
        low, high = soc_range
        inside = (self.soc >= low) & (self.soc <= high)
        if not 0.0 <= low < high <= 1.0 or not inside.any():
            raise ValueError("soc_range must be an interval within [0, 1] holding grid points.")
        half_gap = float(np.median(0.5 * self.branch_gap_v[inside]))
        bound = half_gap - current_a * resistance_ohm
        if bound <= 0:
            raise ValueError(
                f"current_a * resistance_ohm ({current_a * resistance_ohm:.4g} V) is not below "
                f"the half gap ({half_gap:.4g} V); the test gives no positive bound."
            )
        return bound

    @property
    def charge_discharge_ratio(self) -> float:
        """Discharge capacity divided by charge capacity of the low-rate test."""
        return self.discharge_capacity_ah / self.charge_capacity_ah


def _longest_segment(mask: NDArray[np.bool_], weights: NDArray[np.float64]) -> slice:
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if starts.size == 0:
        raise ValueError("No segment found.")
    best = max(
        zip(starts, ends, strict=True), key=lambda se: float(np.sum(weights[se[0] : se[1]]))
    )
    return slice(int(best[0]), int(best[1]))


def pseudo_ocv_from_low_rate_test(
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    *,
    method: Literal["average", "discharge", "charge"] = "average",
    rest_threshold_a: float = 1e-3,
    n_points: int = 201,
    interpolation: OCVInterpolation = "pchip",
    name: str | None = None,
) -> PseudoOCVResult:
    """Build an OCV-SOC curve from a low-rate discharge and charge test.

    Parameters
    ----------
    time_s, current_a, voltage_v
        Test record (current positive = discharge). Voltage must be finite within the
        two branches used.
    method
        ``"average"`` (default) averages both branches; ``"discharge"`` or ``"charge"``
        uses one branch only.
    rest_threshold_a
        Current magnitude [A] below which samples are excluded as rest.
    n_points
        Number of points of the uniform SOC grid on [0, 1].
    interpolation
        Interpolation of the returned :class:`OCVCurve`.
    name
        Label stored on the curve.

    Returns
    -------
    PseudoOCVResult

    Raises
    ------
    ValueError
        If a required branch is missing or contains non-finite voltage.
    """
    if method not in ("average", "discharge", "charge"):
        raise ValueError("method must be 'average', 'discharge' or 'charge'.")
    time, current = validate_time_current(time_s, current_a)
    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.shape != time.shape:
        raise ValueError("voltage_v must have the same length as time_s.")
    grid = np.linspace(0.0, 1.0, n_points)

    def branch(sign: float) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        mask = sign * current > rest_threshold_a
        if not mask.any():
            kind = "discharge" if sign > 0 else "charge"
            raise ValueError(f"No {kind} segment above {rest_threshold_a} A found.")
        seg = _longest_segment(mask, np.abs(current))
        t, i, v = time[seg], sign * current[seg], voltage[seg]
        if t.size < 3 or not np.all(np.isfinite(v)):
            raise ValueError("Branch too short or contains non-finite voltage.")
        throughput = np.concatenate(([0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))))
        capacity = float(throughput[-1]) / SECONDS_PER_HOUR
        fraction = throughput / throughput[-1]
        soc = 1.0 - fraction if sign > 0 else fraction
        order = np.argsort(soc)
        return np.interp(grid, soc[order], v[order]), soc, capacity

    v_dis, _, q_dis = branch(+1.0) if method in ("average", "discharge") else (None, None, np.nan)
    v_chg, _, q_chg = branch(-1.0) if method in ("average", "charge") else (None, None, np.nan)
    if method == "average":
        ocv = 0.5 * (v_dis + v_chg)  # type: ignore[operator]
    elif method == "discharge":
        ocv = v_dis
    else:
        ocv = v_chg
    curve = OCVCurve(
        grid,
        ocv,
        interpolation=interpolation,
        name=name or f"pseudo-OCV ({method} of low-rate branches)",
    )
    nan_branch = np.full(grid.size, np.nan)
    return PseudoOCVResult(
        curve=curve,
        soc=grid,
        discharge_voltage_v=v_dis if v_dis is not None else nan_branch,
        charge_voltage_v=v_chg if v_chg is not None else nan_branch,
        discharge_capacity_ah=float(q_dis),
        charge_capacity_ah=float(q_chg),
        method=method,
    )
