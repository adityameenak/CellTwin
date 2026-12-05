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

Needs the files of ``docs/datasets/samsung_50e.md``. Run from the repository root
(tens of minutes)::

    python examples/samsung_50e_rehearsal.py
    python examples/samsung_50e_rehearsal.py --temperature
    python examples/samsung_50e_rehearsal.py --consistency
"""

from __future__ import annotations

import argparse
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
    args = parser.parse_args()
    if args.output_dir is None:
        suffix = "_temperature" if args.temperature or args.consistency else ""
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
    if args.temperature:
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
