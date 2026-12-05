"""Rehearsal of a digital-twin test: one cell's whole life, in order (Samsung 50E).

**This is a rehearsal, not a proof.** The cell has already shaped choices in CellTwin
(the resistance window and the capacity error bars), and it is one cell.

Protocol, written before this script was first run
--------------------------------------------------
* The new-cell model and filter noise come from the first check-up only.
* Records are processed in time order. Every score at record *k* uses only what the twin
  had learned **before** record *k* was ingested.
* Initial hysteresis of a record is the sign of the last current of the record before.
  Updates start from an unknown SOC (0.5 +- 0.3).

Three ways of running the twin:

``library``
    ``DigitalTwin.update`` with default settings on every record, check-ups and ageing
    records alike. Resistance baseline: the first factor it records.
``operating``
    The same, but only the ageing records are ingested: no diagnostics at all.
``assembled``
    Capacity from ``DigitalTwin.update`` on check-ups only, with
    ``capacity_forgetting=0.5``. Resistance carried over the ageing records only, with a
    0.5 s window (``update`` cannot set the window); baseline: the first ageing record.

Pass marks, applied to every way separately:

P1  Capacity before each aged check-up within 2 % of its 1C discharge, every time.
P2  Resistance growth before each later check-up within 5 % of the 1 s pulse ratio
    (relative to the first check-up after ageing began), every time, **and** a smaller
    mean absolute error than the model-free switch-off ratio.
P3  Open-loop voltage RMSE lower with the twin's corrections than with the new-cell
    model on more than half of the records (check-ups and ageing records separately).
P4  Error bars: the measured capacity within +-1.645 standard deviations, and the
    measured voltage within the 5-95 % band, 85 to 95 % of the time each.

Simple rivals reported alongside: for capacity, the new cell's value, the last measured
value, and a straight line through measured values against charge throughput; for
resistance, no change, the model-free ratio and the last check-up's pulses.

Voltage is predicted from the end of the leading rest of each record, with the measured
current and temperature, over the whole check-up or the first 24 h of an ageing record,
on the thinned samples used for calibration.

**Amendment, made after a trial run on the first five records and before the full run.**
Several check-ups have a hole of 25 minutes in the log whose last sample still shows
current, although the cell was resting. Predicting across it is meaningless (about 1 Ah
would be invented), so each voltage prediction stops at the first such hole, for the
twin and the new-cell model alike. Ingestion is left as the library does it. No pass
mark was changed.

Follow-up: temperature (``--temperature``)
------------------------------------------
The first run's updated predictions of ageing records were worse than the new cell's,
and the likely cause was temperature: the cell ages at 45 degC and the model knew only
23 degC. Written before the temperature model was run on any later record:

* One parameter set per temperature (10, 23 and 45 degC), each from the first check-up
  at that temperature, with the same structure and procedure as before.
* Capacity from that temperature's C/20 discharge; the 23 degC OCV curve for all three.
* Each set is placed at the median cell temperature of the samples it was fitted on.
* Filter noise, ways of running, pass marks and rivals are unchanged. Capacity
  corrections are relative to the model's capacity at the 23 degC set.

This is a second look at results already seen, on the same cell. It can show whether
the diagnosed cause was the cause; it cannot show that the twin works.

Second follow-up: revised model (``--revised``)
-----------------------------------------------
With the temperature model, the new-cell model still predicted too much voltage drop in
cycling. Looking at those cycling records suggested two causes: only R0 varied with
state of charge, and the fitted hysteresis stood in for slow relaxation. **The
candidates below come from that look, so these records are not independent of them.**
Written before the revised model was run through the rehearsal:

* As ``--temperature``, but at each temperature the hysteresis magnitude is bounded by
  that check-up's C/20 test (``hysteresis_bound_v``, with the end-of-pulse resistance
  at 20 to 80 % state of charge).
* Candidates: one RC branch with R0 and R1 over SOC; two branches with R0 and R1 over
  SOC; two with R0, R1 and R2 over SOC. Each with ``smoothing_v`` of 0, 1, 3 and 10 mV,
  and two-branch fits started both from the default and from a slow second branch.
* One candidate is chosen for all three temperatures: the lowest error, combined over
  them, on the 1C discharge of the first check-ups down to 10 % SOC. No fit uses that
  discharge, and nothing after the first check-ups enters the choice.
* Filter noise from the chosen 23 degC model, found as before. Ways of running, pass
  marks and rivals unchanged.

**Amendment, made after seeing the values fitted to the first check-ups and before the
revised model entered any rehearsal.** The choice above picked tables with resistances
pinned at their limits at low state of charge, which a discharge stopping at 10 % cannot
see. Candidates now also include a penalty on differences between neighbouring
breakpoints (``smoothing_order=1``, added to the library for this) at 1, 3 and 10 mV,
and a candidate with any tabulated resistance at a limit, at any temperature, is not
eligible.

Needs the files of ``docs/datasets/samsung_50e.md``. Run from the repository root
(tens of minutes)::

    python examples/samsung_50e_rehearsal.py
    python examples/samsung_50e_rehearsal.py --temperature
    python examples/samsung_50e_rehearsal.py --consistency
    python examples/samsung_50e_rehearsal.py --revised
"""

from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import samsung_50e_ageing as ageing

from celltwin import (
    DigitalTwin,
    EKFNoise,
    ParameterTracker,
    ResistanceEstimator,
    TemperatureDependentParameters,
)
from celltwin.core.history import CellHistory
from celltwin.core.twin import RESISTANCE_STD_FLOOR
from celltwin.data import CyclingData
from celltwin.estimation import DEFAULT_BOUNDS, pseudo_ocv_from_low_rate_test
from celltwin.estimation.prediction import predict_ahead
from celltwin.exceptions import CellTwinWarning

WAYS = ("library", "operating", "assembled")
FORGETTING = 0.5
WINDOW_S = 0.5
HORIZON_S = 24 * 3600.0  # of an ageing record
REST_CURRENT_A = ageing.NOMINAL_AH / 100.0
MAX_GAP_S = 120.0  # a longer step while current flows is a hole in the log
N_MEMBERS = 200
FIRST_AT = {10: "01_ET_T10", 23: ageing.FIRST, 45: "01_ET_T45"}
REFERENCE_C = 23
CONSISTENCY_RECORDS = (
    "01_ET_T10",
    "01_ET_T23",
    "01_ET_T45",
    "02_ZYK",
    "04_ZYK",
    "31_AT_T10",
    "31_AT_T23",
    "31_AT_T45",
)


@dataclass
class Record:
    name: str
    data: CyclingData
    step: np.ndarray
    hysteresis: float  # at the first sample
    throughput_ah: float  # discharged before this record

    @property
    def hysteresis_at_rest(self) -> float:
        return self.hysteresis  # nothing flows during the leading rest

    @property
    def checkup(self) -> bool:
        return not self.name.endswith("ZYK")


@dataclass
class Knowledge:
    """What the twin knows before a record."""

    capacity_ah: float | None = None
    capacity_std_ah: float = 0.0
    factor: float | None = None
    factor_std: float = 0.0
    baseline: float | None = None
    history: CellHistory = field(default_factory=CellHistory)

    @property
    def resistance_ratio(self) -> float:
        if self.factor is None or self.baseline is None:
            return 1.0
        return self.factor / self.baseline


def records(root: Path) -> list[Record]:
    """The cell's records in time order, loaded one after another."""
    prefix = len(ageing.CELL) + 1
    names = sorted(p.stem[prefix:] for p in root.glob(f"{ageing.CELL}_*.csv"))
    names = [n for n in names if not n.endswith(("T10", "T45"))]
    if ageing.FIRST not in names or ageing.LAST not in names:
        sys.exit(f"Files missing in {root} (see docs/datasets/samsung_50e.md).")
    out: list[Record] = []
    hysteresis, throughput = 0.0, 0.0
    for name in names:
        (data, step), _ = ageing.load(root, name)
        out.append(Record(name, data, step, hysteresis, throughput))
        t, i = data.time_s, data.current_a
        throughput += float(np.sum(np.clip(i[:-1], 0.0, None) * np.diff(t))) / 3600.0
        flowing = i[np.abs(i) > REST_CURRENT_A]
        hysteresis = -float(np.sign(flowing[-1]))  # discharging leaves -1
    return out


def fitted_temperature(record: tuple[CyclingData, np.ndarray]) -> float:
    """Median cell temperature of the samples ``ageing.calibrate`` fits on."""
    data, step = record
    after = int(np.flatnonzero(step == ageing.DISCHARGE_STEP)[-1]) + 1
    keep = ageing.thin(data)
    keep[:after] = False
    assert data.temperature_c is not None
    return float(np.median(data.temperature_c[keep]))


STRUCTURES = {
    "1rc": (["R0", "R1", "C1", "M", "GAMMA", "I0"], ["R0", "R1"]),
    "2rc": (["R0", "R1", "C1", "R2", "C2", "M", "GAMMA", "I0"], ["R0", "R1"]),
    "2rc-all": (["R0", "R1", "C1", "R2", "C2", "M", "GAMMA", "I0"], ["R0", "R1", "R2"]),
}
# (smoothing_order, smoothing_v)
SMOOTHING = ((2, 0.0), (2, 0.001), (2, 0.003), (2, 0.01), (1, 0.001), (1, 0.003), (1, 0.01))
SLOW_START = {"R0": 0.006, "R1": 0.012, "C1": 3000.0, "R2": 0.025, "C2": 130000.0}
SLOW_START |= {"GAMMA": 50.0, "I0": 4.0}
VALIDATION_SOC_MIN = 0.1


def pulse_end_resistance(record: tuple[CyclingData, np.ndarray]) -> float:
    """Median voltage change over current at the end of the pulses at 20-80 % SOC [Ohm]."""
    data, step = record
    i, v = data.current_a, data.voltage_v
    cuts = np.concatenate(([0], np.flatnonzero(np.diff(step)) + 1, [len(step)]))
    values = []
    for a, b in itertools.pairwise(cuts):
        if not 2000 <= step[a] < 8100 or abs(np.median(i[a:b])) < 0.5:
            continue
        onset = a + int(np.argmax(np.abs(i[a:b]) > 0.05))
        values.append((v[onset - 1] - v[b - 1]) / np.median(i[onset:b]))
    return float(np.median(values))


@dataclass
class FirstCheckup:
    """What the revised calibration takes from one first check-up."""

    fitting: CyclingData  # the pulse part, as in ``ageing.calibrate``
    validation: CyclingData  # the 1C discharge, which no fit uses
    capacity_ah: float
    temperature_c: float
    hysteresis_bound_v: float


def first_checkup(record: tuple[CyclingData, np.ndarray]) -> tuple[FirstCheckup, Any]:
    """Split one first check-up; also return its own pseudo-OCV curve."""
    data, step = record
    low_rate = np.isin(step, (ageing.CHARGE_STEP, ageing.DISCHARGE_STEP))
    ocv = pseudo_ocv_from_low_rate_test(
        data.time_s[low_rate],
        data.current_a[low_rate],
        data.voltage_v[low_rate],
        method="average",
    )
    current_a = np.abs(data.current_a[low_rate])
    bound = ocv.hysteresis_bound_v(
        float(np.median(current_a[current_a > 0.05])), pulse_end_resistance(record)
    )
    after = int(np.flatnonzero(step == ageing.DISCHARGE_STEP)[-1]) + 1
    start = after + int(np.argmax(data.current_a[after:] < -0.05))
    keep = ageing.thin(data)
    fitting = keep & (np.arange(len(data)) >= start)
    discharge = np.flatnonzero(step == ageing.CAPACITY_STEP)
    validation = np.zeros(len(data), dtype=bool)
    validation[discharge[0] - 1 : discharge[-1] + 1] = True
    return (
        FirstCheckup(
            CyclingData(data.frame[fitting].reset_index(drop=True)),
            CyclingData(data.frame[validation & keep].reset_index(drop=True)),
            ocv.discharge_capacity_ah,
            fitted_temperature(record),
            bound,
        ),
        ocv.curve,
    )


def validation_rmse(cell: DigitalTwin, checkup: FirstCheckup) -> float:
    """Time-weighted voltage error [V] on the unfitted 1C discharge."""
    data = checkup.validation
    sim = cell.evaluate(
        data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore"
    ).simulation
    dt = np.diff(sim.time_s, append=sim.time_s[-1]) * (sim.soc >= VALIDATION_SOC_MIN)
    error = data.voltage_v - sim.terminal_voltage_v
    return float(np.sqrt(np.average(error**2, weights=dt)))


def pinned_at_limit(parameters: Any) -> bool:
    """True if a tabulated resistance sits at one of its fitting limits."""
    for symbol, values in (
        ("R0", parameters.r0_ohm),
        ("R1", parameters.r1_ohm),
        ("R2", parameters.r2_ohm),
    ):
        if values is None:
            continue
        low, high = DEFAULT_BOUNDS[symbol]
        if np.any(np.asarray(values) <= 1.01 * low) or np.any(np.asarray(values) >= 0.99 * high):
            return True
    return False


def revised_candidates(
    checkup: FirstCheckup, curve: Any
) -> dict[tuple[str, str, int, float], tuple[Any, float, float]]:
    """``{(structure, start, order, smoothing): (parameters, fit RMSE, validation RMSE)}``."""
    cell = DigitalTwin(nominal_capacity_ah=checkup.capacity_ah)
    cell.set_ocv_curve(curve)
    bound = checkup.hysteresis_bound_v
    limits = {"M": (1e-4, bound)}
    options: dict[str, Any] = {"initial_soc": 0.0, "initial_hysteresis": -1.0}
    out = {}
    for name, (structure, tables) in STRUCTURES.items():
        for start in ("default",) if name == "1rc" else ("default", "slow"):
            guess = SLOW_START | {"M": 0.5 * bound} if start == "slow" else None
            cell.parameters = None
            constant = cell.fit(
                checkup.fitting,
                parameters=structure,
                bounds=limits,
                initial_guess=guess,
                **options,
            ).parameters
            for order, smoothing in SMOOTHING:
                cell.set_parameters(parameters=constant)
                fit = cell.fit(
                    checkup.fitting,
                    model="thevenin_soc",
                    soc_breakpoints=ageing.SOC_BREAKPOINTS,
                    parameters=tables,
                    smoothing_v=smoothing,
                    smoothing_order=order,
                    **options,
                )
                out[name, start, order, smoothing] = (
                    cell.parameters,
                    float(fit.metrics.rmse_v),
                    validation_rmse(cell, checkup),
                )
    return out


def revised_model(root: Path, output: Path | None = None) -> tuple[DigitalTwin, EKFNoise]:
    """Three-temperature model, revised as in the module docstring."""
    loaded = {t: first_checkup(ageing.load(root, name)[0]) for t, name in FIRST_AT.items()}
    curve = loaded[REFERENCE_C][1]
    candidates = {}
    for nominal, (checkup, _) in loaded.items():
        candidates[nominal] = revised_candidates(checkup, curve)
        print(
            f"  {nominal} degC: M bounded at {1e3 * checkup.hysteresis_bound_v:.1f} mV; "
            f"{len(candidates[nominal])} candidates fitted",
            flush=True,
        )
    rows = []
    for key in candidates[REFERENCE_C]:
        names = ("structure", "start", "smoothing_order", "smoothing_v")
        row: dict[str, Any] = dict(zip(names, key, strict=True))
        row["eligible"] = not any(pinned_at_limit(found[key][0]) for found in candidates.values())
        for nominal, found in candidates.items():
            _, fit_rmse, held_out = found[key]
            row[f"fit_{nominal}_mv"] = 1e3 * fit_rmse
            row[f"discharge_{nominal}_mv"] = 1e3 * held_out
        row["combined_mv"] = float(
            np.sqrt(np.mean([row[f"discharge_{t}_mv"] ** 2 for t in candidates]))
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.sort_values("combined_mv").to_string(index=False, float_format="%.3f"))
    if output is not None:
        table.to_csv(output / "candidates.csv", index=False)
    best = table.loc[table.combined_mv.where(table.eligible).idxmin()]
    key = (best.structure, best.start, int(best.smoothing_order), float(best.smoothing_v))
    print(f"chosen: {key}")
    temperatures = [loaded[t][0].temperature_c for t in candidates]
    model = TemperatureDependentParameters(
        temperatures, [candidates[t][key][0] for t in candidates]
    )
    reference = loaded[REFERENCE_C][0]
    cell = DigitalTwin(nominal_capacity_ah=reference.capacity_ah, name=f"{ageing.CELL} new")
    cell.set_ocv_curve(curve)
    cell.set_parameters(parameters=candidates[REFERENCE_C][key][0])
    evaluation = cell.evaluate(
        reference.fitting, initial_soc=0.0, initial_hysteresis=-1.0, on_limit="ignore"
    )
    noise = EKFNoise.from_residuals([(evaluation.simulation.time_s, evaluation.residuals_v)])
    cell.set_parameters(parameters=model)
    return cell, noise


def temperature_model(
    root: Path, temperatures: Sequence[int] = tuple(FIRST_AT)
) -> tuple[DigitalTwin, EKFNoise, TemperatureDependentParameters]:
    """New-cell model calibrated at several temperatures (see the module docstring)."""
    reference = ageing.load(root, FIRST_AT[REFERENCE_C])[0]
    cell, noise, rmse, _ = ageing.calibrate(reference)
    curve = cell.ocv_curve
    assert curve is not None
    points, sets = [], []
    for nominal in temperatures:
        record = reference if nominal == REFERENCE_C else ageing.load(root, FIRST_AT[nominal])[0]
        if nominal != REFERENCE_C:
            single, _, rmse, _ = ageing.calibrate(record, ocv_curve=curve)
        else:
            single = ageing.calibrate(record)[0]
        points.append(fitted_temperature(record))
        sets.append(single.parameters)
        r0 = 1e3 * float(single.parameters.at_soc(0.5).r0_ohm)
        print(
            f"  {nominal} degC set at {points[-1]:.1f} degC: fit RMSE {1e3 * rmse:.1f} mV, "
            f"R0(0.5) {r0:.2f} mOhm, I0 {single.parameters.exchange_current_a:.2f} A, "
            f"capacity {single.parameters.capacity_ah:.3f} Ah"
        )
    model = TemperatureDependentParameters(points, sets)
    cell.set_parameters(parameters=model)
    return cell, noise, model


def at_temperature(cell: DigitalTwin, temperature_c: float) -> Any:
    """The model's parameters at one temperature."""
    parameters = cell.parameters
    if isinstance(parameters, TemperatureDependentParameters):
        return parameters.at_temperature(temperature_c)
    return parameters


def consistency(root: Path) -> pd.DataFrame:
    """Final resistance factor of records at different temperatures, for three models."""
    single, noise, _, _ = ageing.calibrate(ageing.load(root, ageing.FIRST)[0])
    models = {
        "factor_23_only": single,
        "factor_three": temperature_model(root)[0],
        "factor_10_and_45": temperature_model(root, (10, 45))[0],
    }
    rows = []
    for name in CONSISTENCY_RECORDS:
        record = ageing.load(root, name)[0]
        assert record[0].temperature_c is not None
        row: dict[str, Any] = {
            "record": name,
            "median_c": float(np.median(record[0].temperature_c)),
            "pulse_1s_mohm": np.nan
            if name.endswith("ZYK")
            else ageing.pulse_reference(record)["r_1s_mohm"],
        }
        for label, cell in models.items():
            tracker = ParameterTracker(
                cell.state_estimator(noise), resistance=ResistanceEstimator(window_s=WINDOW_S)
            )
            result = ageing.track(cell, noise, record, tracker)
            row[label] = float(result.resistance_scale[-1])
        rows.append(row)
        print(f"  {name} done", flush=True)
    return pd.DataFrame(rows)


def ingest(cell: DigitalTwin, noise: EKFNoise, record: Record, forgetting: float = 1.0) -> None:
    cell.update(
        record.data,
        initial_soc=ageing.INITIAL_SOC,
        initial_soc_std=ageing.INITIAL_SOC_STD,
        initial_hysteresis=record.hysteresis,
        noise=noise,
        capacity_forgetting=forgetting,
        label=record.name,
    )


def learn(cell: DigitalTwin, noise: EKFNoise, way: str, record: Record, known: Knowledge) -> None:
    """Ingest ``record`` in the given way and update ``known``."""
    cell.history = known.history
    use = {"library": True, "operating": not record.checkup, "assembled": record.checkup}[way]
    if use:
        ingest(cell, noise, record, FORGETTING if way == "assembled" else 1.0)
        capacity = cell.history.latest("capacity_ah")
        if capacity is not None:
            known.capacity_ah = float(capacity)
            known.capacity_std_ah = float(cell.history.latest("capacity_std_ah"))
    if way != "assembled":
        factor = cell.history.latest("resistance_factor")
        if factor is not None:
            known.factor = float(factor)
            known.factor_std = float(cell.history.latest("resistance_factor_std"))
            if known.baseline is None:
                known.baseline = known.factor
                cell.history.set_baseline(resistance_factor=known.factor)
        return
    if record.checkup:
        return
    previous = (
        ResistanceEstimator(window_s=WINDOW_S)
        if known.factor is None
        else ResistanceEstimator(
            window_s=WINDOW_S,
            initial_scale=known.factor,
            initial_std=max(known.factor_std, RESISTANCE_STD_FLOOR),
        )
    )
    tracker = ParameterTracker(cell.state_estimator(noise), resistance=previous)
    result = ageing.track(cell, noise, (record.data, record.step), tracker)
    if result.n_resistance_updates:
        known.factor = float(result.resistance_scale[-1])
        known.factor_std = float(result.resistance_scale_std[-1])
        if known.baseline is None:
            known.baseline = known.factor


def first_hole(record: Record) -> float:
    """Time of the first hole in the log under current; infinite if there is none."""
    t, i = record.data.time_s, record.data.current_a
    holes = np.flatnonzero((np.diff(t) > MAX_GAP_S) & (np.abs(i[:-1]) > REST_CURRENT_A))
    return float(t[holes[0]]) if holes.size else np.inf


def prediction_samples(record: Record) -> tuple[np.ndarray, int]:
    """Indices to predict, and the index of the end of the leading rest."""
    t, i = record.data.time_s, record.data.current_a
    start = int(np.argmax(np.abs(i) > REST_CURRENT_A)) - 1
    keep = np.flatnonzero(ageing.thin(record.data))
    end = t[-1] if record.checkup else t[start] + HORIZON_S
    end = min(end, first_hole(record))
    keep = keep[(keep > start) & (t[keep] <= end)]
    return np.concatenate(([start], keep)), start


def predict(
    cell: DigitalTwin, noise: EKFNoise, record: Record, known: Knowledge | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """5, 50 and 95 % voltage, the measured voltage and the sample indices.

    ``known=None`` is the new-cell model.
    """
    data = record.data
    index, start = prediction_samples(record)
    estimator = cell.state_estimator(noise)
    curve = estimator.ocv_curve
    temperature = data.temperature_c
    assert temperature is not None
    hysteresis_v = at_temperature(cell, temperature[start]).hysteresis_v
    relaxed = data.voltage_v[start] - hysteresis_v * record.hysteresis_at_rest
    soc = float(curve.inverse(float(np.clip(relaxed, curve.voltage_v[0], curve.voltage_v[-1]))))
    capacity_scale = resistance_scale = 1.0
    capacity_std = resistance_std = 0.0
    if known is not None:
        # capacities are measured at check-ups, which run at the reference temperature
        model = at_temperature(cell, REFERENCE_C).capacity_ah
        if known.capacity_ah is not None:
            capacity_scale = known.capacity_ah / model
            capacity_std = known.capacity_std_ah / model
        if known.factor is not None and known.baseline is not None:
            resistance_scale = known.resistance_ratio
            resistance_std = known.factor_std / known.baseline
    estimator.set_parameter_corrections(
        capacity_scale=capacity_scale, resistance_scale=resistance_scale
    )
    estimator.reset(soc, 0.01, initial_hysteresis=record.hysteresis_at_rest, hysteresis_std=0.05)
    estimator.step(
        data.time_s[start], data.current_a[start], data.voltage_v[start], temperature[start]
    )
    result = predict_ahead(
        estimator,
        data.time_s[index],
        data.current_a[index],
        temperature_c=temperature[index],
        n_samples=N_MEMBERS,
        capacity_scale_std=capacity_std,
        resistance_scale_std=resistance_std,
    )
    low, median, high = result.voltage_v
    return np.stack([low, median, high]), data.voltage_v[index], index


def score_voltage(updated: np.ndarray, new: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    both = np.isfinite(updated[1]) & np.isfinite(new[1])
    inside = (measured[both] >= updated[0][both]) & (measured[both] <= updated[2][both])

    def rmse(band: np.ndarray) -> float:
        return 1e3 * float(np.sqrt(np.mean((band[1][both] - measured[both]) ** 2)))

    return {
        "rmse_updated_mv": rmse(updated),
        "rmse_new_mv": rmse(new),
        "inside_band": float(np.mean(inside)),
        "defined": float(np.mean(both)),
    }


def line_through(throughput: Sequence[float], capacity: Sequence[float], at: float) -> float:
    if len(capacity) < 2:
        return capacity[-1]
    slope, offset = np.polyfit(throughput, capacity, 1)
    return float(slope * at + offset)


def report(way: str, checks: pd.DataFrame, voltages: pd.DataFrame) -> None:
    ageing.banner(f"Result: {way}")
    aged = checks.iloc[1:]

    error = 100.0 * (aged.capacity_before_ah / aged.measured_ah - 1.0)
    print(
        f"  P1 capacity before the check-up: mean abs {error.abs().mean():.1f} %, worst "
        f"{error.loc[error.abs().idxmax()]:+.1f} % -> "
        f"{'PASS' if error.abs().max() <= 2 else 'FAIL'}"
    )
    after = 100.0 * (aged.capacity_after_ah / aged.measured_ah - 1.0)
    print(f"      (after ingesting it: mean abs {after.abs().mean():.1f} %)")
    for label, column in (
        ("new cell's value", "new_value_ah"),
        ("last measured", "last_measured_ah"),
        ("line against throughput", "line_ah"),
    ):
        rival = 100.0 * (aged[column] / aged.measured_ah - 1.0)
        print(
            f"      rival, {label}: mean abs {rival.abs().mean():.1f} %, "
            f"worst {rival.loc[rival.abs().idxmax()]:+.1f} %"
        )

    later = checks[checks.order >= 2]
    for label, column in (
        ("twin", "ratio_twin"),
        ("model-free", "ratio_no_model"),
        ("no change", "ratio_none"),
        ("last pulses", "ratio_last_pulses"),
    ):
        miss = 100.0 * (later[column] / later.ratio_1s - 1.0)
        print(
            f"  P2 resistance, {label}: mean abs {miss.abs().mean():.1f} %, "
            f"worst {miss.loc[miss.abs().idxmax()]:+.1f} %"
        )
    twin = (later.ratio_twin / later.ratio_1s - 1.0).abs()
    free = (later.ratio_no_model / later.ratio_1s - 1.0).abs()
    passed = twin.max() <= 0.05 and twin.mean() < free.mean()
    print(f"  P2 -> {'PASS' if passed else 'FAIL'}")

    for kind, group in voltages.groupby("kind"):
        better = int((group.rmse_updated_mv < group.rmse_new_mv).sum())
        print(
            f"  P3 {kind}: median RMSE {group.rmse_updated_mv.median():.1f} mV updated, "
            f"{group.rmse_new_mv.median():.1f} mV new-cell model; better on {better} of "
            f"{len(group)} -> {'PASS' if better > len(group) / 2 else 'FAIL'}"
        )
    inside = float((error_in_std(aged) <= 1.645).mean())
    print(f"  P4 capacity within 1.645 std: {100 * inside:.0f} % -> {verdict(inside)}")
    band = float(np.average(voltages.inside_band, weights=voltages.samples))
    print(f"  P4 voltage inside the 5-95 % band: {100 * band:.0f} % -> {verdict(band)}")


def error_in_std(aged: pd.DataFrame) -> pd.Series:
    std = aged.capacity_before_std_ah.replace(0.0, np.nan)
    z = (aged.capacity_before_ah - aged.measured_ah).abs() / std
    return z.fillna(np.inf)  # a value without an error bar counts as outside


def verdict(share: float) -> str:
    return "PASS" if 0.85 <= share <= 0.95 else "FAIL"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ageing.DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--temperature", action="store_true", help="follow-up: temperature-dependent model"
    )
    parser.add_argument(
        "--consistency",
        action="store_true",
        help="follow-up: only compare resistance factors across temperatures",
    )
    parser.add_argument("--revised", action="store_true", help="second follow-up: revised model")
    args = parser.parse_args()
    if args.output_dir is None:
        suffix = "_temperature" if args.temperature or args.consistency else ""
        suffix = "_revised" if args.revised else suffix
        args.output_dir = ageing.REPOSITORY / f"examples/output/samsung_50e_rehearsal{suffix}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)
    if args.consistency:
        table = consistency(args.data_dir)
        table.to_csv(args.output_dir / "consistency.csv", index=False)
        print(table.to_string(index=False, float_format="%.3f"))
        return

    life = records(args.data_dir)
    first = life[0]
    if args.revised:
        cell, noise = revised_model(args.data_dir, args.output_dir)
    elif args.temperature:
        cell, noise, _ = temperature_model(args.data_dir)
    else:
        cell, noise, _, _ = ageing.calibrate((first.data, first.step))
    print(f"model from {first.name}; {len(life)} records")
    known = {way: Knowledge() for way in WAYS}
    checks: dict[str, list[dict[str, float]]] = {way: [] for way in WAYS}
    voltages: dict[str, list[dict[str, object]]] = {way: [] for way in WAYS}
    measured: list[dict[str, float]] = []
    switch_off: list[float] = []

    for position, record in enumerate(life):
        reference = ageing.pulse_reference((record.data, record.step)) if record.checkup else None
        if position:
            new = predict(cell, noise, record, None)
            for way in WAYS:
                updated = predict(cell, noise, record, known[way])
                voltages[way].append(
                    {
                        "record": record.name,
                        "kind": "check-up" if record.checkup else "ageing",
                        "samples": len(updated[2]),
                        "stopped_at_hole": bool(np.isfinite(first_hole(record))),
                        **score_voltage(updated[0], new[0], updated[1]),
                    }
                )
        before = {way: (k.capacity_ah, k.capacity_std_ah, k.factor) for way, k in known.items()}
        for way in WAYS:
            learn(cell, noise, way, record, known[way])
        if reference is not None:
            order = len(measured)
            measured.append({**reference, "throughput": record.throughput_ah})
            new_value = measured[0]["capacity_ah"]
            past = measured[:-1] or measured
            base = measured[min(1, order)]["r_1s_mohm"]
            for way in WAYS:
                capacity, std, factor = before[way]
                after = known[way].capacity_ah
                checks[way].append(
                    {
                        "order": order,
                        "measured_ah": reference["capacity_ah"],
                        "capacity_before_ah": new_value if capacity is None else capacity,
                        "capacity_before_std_ah": std,
                        "capacity_after_ah": new_value if after is None else after,
                        "new_value_ah": new_value,
                        "last_measured_ah": past[-1]["capacity_ah"],
                        "line_ah": line_through(
                            [p["throughput"] for p in past],
                            [p["capacity_ah"] for p in past],
                            record.throughput_ah,
                        ),
                        "ratio_1s": reference["r_1s_mohm"] / base,
                        "factor_before": np.nan if factor is None else factor,
                        "ratio_no_model": switch_off[-1] / switch_off[0] if switch_off else 1.0,
                        "ratio_none": 1.0,
                        "ratio_last_pulses": past[-1]["r_1s_mohm"] / base,
                    }
                )
        else:
            switch_off.append(ageing.switch_off_resistance((record.data, record.step)))
        record.data = None  # type: ignore[assignment]  # free memory
        print(f"  {record.name} done", flush=True)

    for way in WAYS:
        table, volts = pd.DataFrame(checks[way]), pd.DataFrame(voltages[way])
        # growth from the same point as the pulses: what was known before check-up 1
        table["ratio_twin"] = (table.factor_before / table.factor_before.iloc[1]).fillna(1.0)
        table.to_csv(args.output_dir / f"checkups_{way}.csv", index=False)
        volts.to_csv(args.output_dir / f"voltage_{way}.csv", index=False)
        report(way, table, volts)
        columns = ["order", "measured_ah", "capacity_before_ah", "capacity_before_std_ah"]
        columns += ["ratio_1s", "ratio_twin"]
        print(table[columns].to_string(index=False, float_format="%.3f"))
        print(volts.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
