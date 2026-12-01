"""Derived quantities from cycling data: operating mode, Coulomb counting, cycle statistics.

Conventions
-----------
* Current is positive during discharge (see :mod:`celltwin.data.dataset`).
* Charge is reported in ampere-hours: ``Q[Ah] = integral(I dt) / 3600``.
* Two quadrature rules are offered:

  - ``"trapezoid"`` (default) assumes current varies linearly between samples; it is
    second-order accurate for smoothly varying signals.
  - ``"zoh"`` (zero-order hold) assumes each sample's current is held until the next
    sample, as for a cycler applying piecewise-constant steps that are logged at the
    start of each step. This matches the default discretization of
    :class:`celltwin.models.TheveninModel`.

  Throughput quantities integrate ``max(I, 0)`` and ``max(-I, 0)`` with the selected
  rule; at sign changes within one sampling interval the trapezoid rule is therefore
  approximate.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.data.dataset import (
    CHARGE_CAPACITY,
    CYCLE,
    DISCHARGE_CAPACITY,
    TEMPERATURE,
    CyclingData,
)
from celltwin.exceptions import DataQualityWarning, DataValidationError
from celltwin.utils.arrays import validate_time_current
from celltwin.utils.units import SECONDS_PER_HOUR

IntegrationMethod = Literal["trapezoid", "zoh"]

DEFAULT_REST_THRESHOLD_A = 1e-3
"""Default current magnitude [A] below which a sample is classified as rest."""


class OperatingMode(IntEnum):
    """Operating mode of a sample under the discharge-positive convention."""

    CHARGE = -1
    REST = 0
    DISCHARGE = 1


def identify_operating_mode(
    current_a: ArrayLike, rest_threshold_a: float = DEFAULT_REST_THRESHOLD_A
) -> NDArray[np.int8]:
    """Classify each sample as charge (-1), rest (0) or discharge (+1).

    Parameters
    ----------
    current_a
        Current [A], positive = discharge.
    rest_threshold_a
        Samples with ``|I| <= rest_threshold_a`` are classified as rest. Choose a value
        just above the current-measurement noise floor of the cycler.

    Returns
    -------
    numpy.ndarray of int8
        Values of :class:`OperatingMode`.
    """
    current = np.asarray(current_a, dtype=float)
    if rest_threshold_a < 0:
        raise ValueError("rest_threshold_a must be non-negative.")
    if np.isnan(current).any():
        raise DataValidationError(
            "Cannot classify operating mode of samples with missing current."
        )
    mode = np.zeros(current.shape, dtype=np.int8)
    mode[current > rest_threshold_a] = OperatingMode.DISCHARGE
    mode[current < -rest_threshold_a] = OperatingMode.CHARGE
    return mode


def label_steps(mode: ArrayLike) -> NDArray[np.int64]:
    """Assign a zero-based step index that increments whenever the mode changes."""
    values = np.asarray(mode)
    if values.size == 0:
        return np.zeros(0, dtype=np.int64)
    changes = np.concatenate(([False], values[1:] != values[:-1]))
    return np.cumsum(changes, dtype=np.int64)


def _cumulative_integral(
    time_s: NDArray[np.float64], values: NDArray[np.float64], method: IntegrationMethod
) -> NDArray[np.float64]:
    steps = np.diff(time_s)
    if method == "trapezoid":
        increments = 0.5 * (values[1:] + values[:-1]) * steps
    elif method == "zoh":
        increments = values[:-1] * steps
    else:
        raise ValueError(f"Unknown integration method {method!r}; use 'trapezoid' or 'zoh'.")
    return np.concatenate(([0.0], np.cumsum(increments)))


def cumulative_charge_ah(
    time_s: ArrayLike, current_a: ArrayLike, method: IntegrationMethod = "trapezoid"
) -> NDArray[np.float64]:
    """Net charge removed from the cell since the first sample (Coulomb counting).

    Parameters
    ----------
    time_s
        Strictly increasing sample times [s]; irregular spacing is supported.
    current_a
        Current [A], positive = discharge.
    method
        ``"trapezoid"`` or ``"zoh"`` (see module documentation).

    Returns
    -------
    numpy.ndarray
        Cumulative net discharged charge [Ah], zero at the first sample; negative
        values mean net charge was added.
    """
    time, current = validate_time_current(time_s, current_a)
    return _cumulative_integral(time, current, method) / SECONDS_PER_HOUR


def cumulative_throughput_ah(
    time_s: ArrayLike, current_a: ArrayLike, method: IntegrationMethod = "trapezoid"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cumulative discharge and charge throughput since the first sample.

    Returns
    -------
    discharge_ah, charge_ah : numpy.ndarray
        Non-decreasing cumulative charge removed and added [Ah].
    """
    time, current = validate_time_current(time_s, current_a)
    discharge = _cumulative_integral(time, np.clip(current, 0.0, None), method)
    charge = _cumulative_integral(time, np.clip(-current, 0.0, None), method)
    return discharge / SECONDS_PER_HOUR, charge / SECONDS_PER_HOUR


@dataclass(frozen=True)
class CutoffCapacity:
    """Discharge capacity accumulated until a voltage cut-off.

    Attributes
    ----------
    capacity_ah
        Integrated discharge throughput [Ah] from the first sample up to and including
        ``end_index``.
    end_index
        Index of the first loaded sample below the cut-off, or the last sample if the
        cut-off was never reached.
    reached_cutoff
        Whether the voltage fell below the cut-off while discharging.
    """

    capacity_ah: float
    end_index: int
    reached_cutoff: bool


def discharge_capacity_to_cutoff(
    time_s: ArrayLike,
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    cutoff_v: float,
    *,
    rest_threshold_a: float = DEFAULT_REST_THRESHOLD_A,
    method: IntegrationMethod = "trapezoid",
) -> CutoffCapacity:
    """Discharge capacity until the terminal voltage first falls below ``cutoff_v``.

    Only samples under discharge load (``I > rest_threshold_a``) can trigger the
    cut-off, so voltage recovery during rests is ignored. The sample that crosses the
    cut-off is included. If the cut-off is never reached, the whole record is integrated
    and ``reached_cutoff`` is False. This allows capacities to be compared at a common
    voltage cut-off even when cells were discharged to different end voltages.

    Parameters
    ----------
    time_s, current_a, method
        See :func:`cumulative_throughput_ah`. Current is positive during discharge.
    voltage_v
        Terminal voltage [V]. Missing values never trigger the cut-off.
    cutoff_v
        Cut-off voltage [V].
    rest_threshold_a
        Current magnitude [A] at or below which a sample counts as rest.

    Returns
    -------
    CutoffCapacity
    """
    time, current = validate_time_current(time_s, current_a)
    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.shape != time.shape:
        raise ValueError("voltage_v must have the same length as time_s.")
    discharge, _ = cumulative_throughput_ah(time, current, method)
    with np.errstate(invalid="ignore"):
        crossings = np.flatnonzero((voltage < cutoff_v) & (current > rest_threshold_a))
    reached = bool(crossings.size)
    end = int(crossings[0]) if reached else time.size - 1
    return CutoffCapacity(capacity_ah=float(discharge[end]), end_index=end, reached_cutoff=reached)


def coulomb_count_soc(
    time_s: ArrayLike,
    current_a: ArrayLike,
    capacity_ah: float,
    initial_soc: float,
    method: IntegrationMethod = "trapezoid",
) -> NDArray[np.float64]:
    """State of charge by Coulomb counting: ``SOC(t) = SOC0 - Q_net(t) / Q``.

    No clipping to [0, 1] is applied, so inconsistencies between capacity, initial SOC
    and current measurements remain visible.

    Parameters
    ----------
    time_s, current_a, method
        See :func:`cumulative_charge_ah`.
    capacity_ah
        Cell capacity [Ah] used to normalize charge.
    initial_soc
        SOC at the first sample, in [0, 1].

    Returns
    -------
    numpy.ndarray
        Dimensionless SOC.
    """
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        raise ValueError("capacity_ah must be a positive finite number.")
    if not 0.0 <= initial_soc <= 1.0:
        raise ValueError("initial_soc must lie in [0, 1].")
    return initial_soc - cumulative_charge_ah(time_s, current_a, method) / capacity_ah


def annotate_cycling_data(
    data: CyclingData,
    *,
    rest_threshold_a: float = DEFAULT_REST_THRESHOLD_A,
    method: IntegrationMethod = "trapezoid",
) -> CyclingData:
    """Return a copy of ``data`` with derived columns added.

    Added columns: ``operating_mode`` (-1/0/+1), ``step_index``, ``net_discharge_ah``,
    ``discharge_throughput_ah`` and ``charge_throughput_ah``.
    """
    frame = data.frame.copy()
    mode = identify_operating_mode(data.current_a, rest_threshold_a)
    discharge, charge = cumulative_throughput_ah(data.time_s, data.current_a, method)
    frame["operating_mode"] = mode
    frame["step_index"] = label_steps(mode)
    frame["net_discharge_ah"] = cumulative_charge_ah(data.time_s, data.current_a, method)
    frame["discharge_throughput_ah"] = discharge
    frame["charge_throughput_ah"] = charge
    return CyclingData(frame, source=data.source, metadata=dict(data.metadata))


def cycle_statistics(data: CyclingData, method: IntegrationMethod = "trapezoid") -> pd.DataFrame:
    """Compute per-cycle capacity, energy, efficiency and voltage statistics.

    Capacities and energies are obtained by integrating the measured current, not from
    the cycler's reported capacity columns (those are summarized separately when
    present). The sampling interval that crosses a cycle boundary is attributed to the
    earlier cycle.

    Coulombic efficiency is defined as discharge capacity divided by charge capacity
    *within the same cycle*. Its meaning therefore depends on how the source defines
    a cycle (charge-then-discharge or discharge-then-charge).

    Parameters
    ----------
    data
        Cycling data with a ``cycle_number`` column.
    method
        Quadrature rule (see module documentation).

    Returns
    -------
    pandas.DataFrame
        One row per cycle number, sorted ascending.
    """
    cycles = data.cycle_number
    if cycles is None:
        raise ValueError("cycle_statistics requires a cycle_number column.")
    if np.isnan(cycles).any():
        raise DataValidationError("cycle_number contains missing values.")
    time, current = validate_time_current(data.time_s, data.current_a)
    voltage = data.voltage_v
    discharge_ah, charge_ah = cumulative_throughput_ah(time, current, method)
    power_w = voltage * current
    discharge_wh = (
        _cumulative_integral(time, np.clip(power_w, 0.0, None), method) / SECONDS_PER_HOUR
    )
    charge_wh = _cumulative_integral(time, np.clip(-power_w, 0.0, None), method) / SECONDS_PER_HOUR

    n = time.size
    starts = np.flatnonzero(np.concatenate(([True], cycles[1:] != cycles[:-1])))
    ends = np.concatenate((starts[1:], [n - 1]))
    segment_cycles = cycles[starts]
    if np.unique(segment_cycles).size != segment_cycles.size:
        warnings.warn(
            "Some cycle numbers occur in non-contiguous segments; their contributions are summed.",
            DataQualityWarning,
            stacklevel=2,
        )

    temperature = data.temperature_c
    records = []
    for cycle in np.unique(segment_cycles):
        segment = segment_cycles == cycle
        seg_starts, seg_ends = starts[segment], ends[segment]
        mask = cycles == cycle

        def delta(
            cumulative: NDArray[np.float64],
            s: NDArray[np.intp] = seg_starts,
            e: NDArray[np.intp] = seg_ends,
        ) -> float:
            return float(np.sum(cumulative[e] - cumulative[s]))

        q_dis, q_chg = delta(discharge_ah), delta(charge_ah)
        e_dis, e_chg = delta(discharge_wh), delta(charge_wh)
        record: dict[str, float] = {
            "cycle_number": float(cycle),
            "start_time_s": float(time[seg_starts[0]]),
            "duration_s": float(np.sum(time[seg_ends] - time[seg_starts])),
            "n_samples": int(mask.sum()),
            "discharge_capacity_ah": q_dis,
            "charge_capacity_ah": q_chg,
            "coulombic_efficiency": q_dis / q_chg if q_chg > 0 else np.nan,
            "discharge_energy_wh": e_dis,
            "charge_energy_wh": e_chg,
            "energy_efficiency": e_dis / e_chg if e_chg > 0 else np.nan,
            "voltage_min_v": float(np.nanmin(voltage[mask])),
            "voltage_max_v": float(np.nanmax(voltage[mask])),
            "voltage_mean_v": float(np.nanmean(voltage[mask])),
        }
        if temperature is not None and np.isfinite(temperature[mask]).any():
            record["temperature_mean_c"] = float(np.nanmean(temperature[mask]))
            record["temperature_max_c"] = float(np.nanmax(temperature[mask]))
        for column in (CHARGE_CAPACITY, DISCHARGE_CAPACITY):
            if data.has(column):
                reported = data.frame[column].to_numpy(dtype=float)[mask]
                if np.isfinite(reported).any():
                    record[f"reported_{column}_max"] = float(np.nanmax(reported))
        records.append(record)

    stats = pd.DataFrame.from_records(records)
    stats["n_samples"] = stats["n_samples"].astype(int)
    if TEMPERATURE not in data.frame.columns:
        stats = stats.drop(columns=[c for c in stats.columns if c.startswith("temperature")])
    return stats.sort_values(CYCLE).reset_index(drop=True)


def remove_exact_duplicate_rows(data: CyclingData) -> tuple[CyclingData, int]:
    """Explicitly remove rows that exactly duplicate an earlier row.

    This is never done automatically. The number of removed rows is returned and
    recorded in the metadata so that the operation is traceable.

    Returns
    -------
    data, n_removed : tuple
        De-duplicated copy and the number of rows removed.
    """
    duplicated = data.frame.duplicated(keep="first").to_numpy()
    n_removed = int(duplicated.sum())
    metadata = dict(data.metadata)
    metadata["processing"] = [
        *data.metadata.get("processing", []),
        f"removed {n_removed} exact duplicate row(s)",
    ]
    frame = data.frame.loc[~duplicated].reset_index(drop=True)
    return CyclingData(frame, source=data.source, metadata=metadata), n_removed
