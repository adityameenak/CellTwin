"""Resistance and capacity tracking on a cell whose resistance grows: Samsung INR21700-50E.

One cell (``TP_z17_01``, first study stage) of the multi-stage ageing study, cycled at
45 degC with check-ups at 23 degC. Its pulse resistance rose by about a fifth and its
capacity fell by about 13 %. The method below was fixed before the estimator was run on
the aged records.

* **Model**, from the first check-up only: OCV midway between its C/20 charge and
  discharge, and a 1RC model with hysteresis, Butler-Volmer term and an R0(SOC) table
  fitted to the pulse test that follows.
* **Independent test.** The resistance estimator runs on the *ageing cycles*, compared
  with pulse resistance measured in the *check-up* that follows: different records.
  The cycles are mostly sampled every 10 s, with extra samples at current steps, so the
  window is 0.5 s instead of the default 1 s (chosen from the sample times alone; the
  steps it uses are the ones where discharge switches off).
* **Consistency test.** The parameter tracker, default settings, on each check-up. Its
  resistance reference comes from the same pulses.
* **Capacity.** The tracker's estimate from each check-up against the 1C discharge
  capacity of that check-up.

Two follow-ups were added after those results had been seen, and are printed as such:
a 0.6 s window, and voltage step over current step on the ageing cycles with no model.
The last section, added later still, looks for the cause of the capacity bias: rest
voltages against the OCV curve, and capacity with no hysteresis correction at rests.

Resistances are compared as ratios to the first record of the same kind. This is one
cell. Needs the files listed in ``docs/datasets/samsung_50e.md``. Run from the
repository root (several minutes)::

    python examples/samsung_50e_ageing.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from celltwin import (
    CapacityEstimator,
    DigitalTwin,
    EKFNoise,
    ParameterTracker,
    ResistanceEstimator,
)
from celltwin.data import ColumnMapping, CyclingData, from_dataframe
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning
from celltwin.visualization import COLORS, plot_style

CITATION = (
    'Stroebl, F. et al. (2024). "A multi-stage lithium-ion battery aging dataset using '
    'various experimental design methodologies", Scientific Data 11, 1020, '
    "doi: 10.1038/s41597-024-03859-z"
)
REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPOSITORY / "datasets/external/samsung_50e/TP_z17_01_47632522/data/TP_z17_01"
CELL = "TP_z17_01"
NOMINAL_AH = 4.9
STRUCTURE = ["R0", "R1", "C1", "M", "GAMMA", "I0"]
SOC_BREAKPOINTS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
FIRST = "01_ET_T23"
LAST = "31_AT_T23"
CHARGE_STEP, DISCHARGE_STEP = 31, 32  # C/20
CAPACITY_STEP = 22  # 1C discharge to 2.5 V
HALF_SOC_STEPS = (5000, 5099)  # pulses at 50 % SOC
CYCLING_WINDOW_S = 0.5
FOLLOW_UP_WINDOW_S = 0.6
INITIAL_SOC, INITIAL_SOC_STD = 0.5, 0.3  # records start at an unknown SOC

Record = tuple[CyclingData, np.ndarray]


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load(root: Path, name: str) -> tuple[Record, int]:
    """One CSV file, its step codes and the number of repeated time stamps dropped."""
    frame = pd.read_csv(root / f"{CELL}_{name}.csv")
    parts = frame.run_time.str.split(":", expand=True).astype(float)
    frame["time_s"] = 3600.0 * parts[0] + 60.0 * parts[1] + parts[2]
    # a few samples repeat the previous time stamp: keep the first of each
    keep = np.concatenate(([True], np.diff(frame.time_s.to_numpy()) != 0.0))
    frame = frame[keep]
    mapping = ColumnMapping(
        time="time_s",
        current="c_cur",
        voltage="c_vol",
        temperature="c_surf_temp",
        current_sign_convention="charge_positive",
    )
    data = from_dataframe(frame, mapping, source=name, nominal_capacity_ah=NOMINAL_AH)
    return (data, frame.step_type.to_numpy()), int((~keep).sum())


def thin(data: CyclingData) -> np.ndarray:
    """Samples to keep for calibration: every current step, coarser in between.

    With the current held between samples, the model is exact on the kept samples.
    """
    t, i = data.time_s, data.current_a
    changed = np.concatenate(([False], np.abs(np.diff(i)) > 0.05))
    changed[:-1] |= changed[1:].copy()  # keep the sample before a step as well
    keep = np.zeros(len(data), dtype=bool)
    last_kept, last_step = -np.inf, -np.inf
    for k in range(len(data)):
        if changed[k]:
            last_step = t[k]
        since = t[k] - last_step
        spacing = 0.1 if since < 2.0 else 1.0 if since < 60.0 else 10.0
        if changed[k] or t[k] - last_kept >= spacing:
            keep[k] = True
            last_kept = t[k]
    keep[-1] = True
    return keep


def calibrate(
    record: Record, ocv_curve: Any = None
) -> tuple[DigitalTwin, EKFNoise, float, list[str]]:
    """New-cell model from the first check-up.

    Capacity comes from the record's own C/20 discharge, and so does the OCV curve
    unless one is given.
    """
    data, step = record
    low_rate = np.isin(step, (CHARGE_STEP, DISCHARGE_STEP))
    ocv = pseudo_ocv_from_low_rate_test(
        data.time_s[low_rate], data.current_a[low_rate], data.voltage_v[low_rate], method="average"
    )
    # SOC 0: the first charging sample after the C/20 discharge
    after = int(np.flatnonzero(step == DISCHARGE_STEP)[-1]) + 1
    start = after + int(np.argmax(data.current_a[after:] < -0.05))
    pulses = thin(data) & (np.arange(len(data)) >= start)
    subset = CyclingData(data.frame[pulses].reset_index(drop=True))
    cell = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah, name=f"{CELL} new")
    cell.set_ocv_curve(ocv.curve if ocv_curve is None else ocv_curve)
    options: dict[str, Any] = {"initial_soc": 0.0, "initial_hysteresis": -1.0}
    constant = cell.fit(subset, parameters=STRUCTURE, **options)
    fit = cell.fit(
        subset,
        model="thevenin_soc",
        soc_breakpoints=SOC_BREAKPOINTS,
        parameters=["R0"],
        **options,
    )
    evaluation = cell.evaluate(subset, on_limit="ignore", **options)
    noise = EKFNoise.from_residuals([(evaluation.simulation.time_s, evaluation.residuals_v)])
    return cell, noise, float(fit.metrics.rmse_v), list(constant.diagnostics.warnings)


def pulse_reference(record: Record) -> dict[str, float]:
    """Resistance at 50 % SOC, 1 s and 10 s after each pulse starts, and 1C capacity."""
    data, step = record
    t, i, v = data.time_s, data.current_a, data.voltage_v
    cuts = np.concatenate(([0], np.flatnonzero(np.diff(step)) + 1, [len(step)]))
    r1, r10 = [], []
    for a, b in itertools.pairwise(cuts):
        if not HALF_SOC_STEPS[0] <= step[a] <= HALF_SOC_STEPS[1]:
            continue
        current = float(np.median(i[a:b]))
        if abs(current) < 0.5:
            continue  # the relaxation after a pulse
        onset = a + int(np.argmax(np.abs(i[a:b]) > 0.05))
        for delay, values in ((1.0, r1), (10.0, r10)):
            voltage = np.interp(t[onset] + delay, t, v)
            values.append((v[onset - 1] - voltage) / current)
    dt = np.diff(t, prepend=t[0])
    capacity = float(np.sum((i * dt)[step == CAPACITY_STEP]) / 3600.0)
    return {
        "r_1s_mohm": 1e3 * float(np.median(r1)),
        "r_10s_mohm": 1e3 * float(np.median(r10)),
        "capacity_ah": capacity,
    }


def track(cell: DigitalTwin, noise: EKFNoise, record: Record, tracker: ParameterTracker) -> Any:
    data, _ = record
    return tracker.run(
        data.time_s,
        data.current_a,
        data.voltage_v,
        INITIAL_SOC,
        INITIAL_SOC_STD,
        temperature_c=data.temperature_c,
    )


def switch_off_resistance(record: Record) -> float:
    """Median voltage step over current step where discharge switches off, no model."""
    data, _ = record
    t, i, v = data.time_s, data.current_a, data.voltage_v
    values = []
    for k in np.flatnonzero((i[:-1] > 1.0) & (np.abs(i[1:]) < 0.05)) + 1:
        end = k
        while end + 1 < len(t) and t[end + 1] - t[k] <= 0.5 and abs(i[end + 1]) < 0.05:
            end += 1
        values.append((v[end] - v[k - 1]) / i[k - 1])
    return float(np.median(values))


def cycling_tracker(cell: DigitalTwin, noise: EKFNoise, window_s: float) -> ParameterTracker:
    return ParameterTracker(
        cell.state_estimator(noise), resistance=ResistanceEstimator(window_s=window_s)
    )


def rest_offsets(cell: DigitalTwin, noise: EKFNoise, record: Record) -> pd.DataFrame:
    """Rested voltage minus the OCV curve at the counted SOC, after the C/20 test.

    SOC is counted from the end of the C/20 discharge with the C/20 capacity.
    """
    data, step = record
    t, i, v = data.time_s, data.current_a, data.voltage_v
    curve = cell.state_estimator(noise).ocv_curve
    discharged = np.concatenate(([0.0], np.cumsum(i[:-1] * np.diff(t)))) / 3600.0
    empty = int(np.flatnonzero(step == DISCHARGE_STEP)[-1])
    soc = (discharged[empty] - discharged) / cell.parameters.capacity_ah
    resting = np.abs(i) <= NOMINAL_AH / 100.0
    edges = np.flatnonzero(np.diff(resting.astype(int))) + 1
    rows = []
    for a, b in itertools.pairwise(np.concatenate(([0], edges, [len(t)]))):
        last = b - 1
        if a <= empty or not resting[a] or t[last] - t[a] < 590.0 or not 0 <= soc[last] <= 1:
            continue
        rows.append(
            {
                "soc": float(soc[last]),
                "after": "discharge" if i[a - 1] > 0 else "charge",
                "rest_s": float(t[last] - t[a]),
                "offset_mv": 1e3 * float(v[last] - curve(np.array([soc[last]]))[0]),
            }
        )
    return pd.DataFrame(rows)


def capacity_only(
    cell: DigitalTwin, noise: EKFNoise, record: Record, **settings: Any
) -> tuple[float, float]:
    """Capacity and standard deviation from the capacity estimator alone."""
    data, _ = record
    template = cell.state_estimator(noise)
    estimator = CapacityEstimator(template.parameters, template.ocv_curve, **settings)
    for sample in zip(
        data.time_s, data.current_a, data.voltage_v, data.temperature_c, strict=True
    ):
        estimator.step(*sample)
    estimator.finalize()
    estimate = estimator.estimate()
    return estimate.capacity_ah, estimate.std_ah


def compare(table: pd.DataFrame, label: str, column: str = "ratio_estimated") -> None:
    """Estimated against measured resistance ratios, and against assuming no change."""
    aged = table.iloc[1:]
    for reference in ("ratio_1s", "ratio_10s"):
        for name, values in (
            ("estimator", 100.0 * (aged[column] / aged[reference] - 1.0)),
            ("no update", 100.0 * (1.0 / aged[reference] - 1.0)),
        ):
            print(
                f"  {label} against {reference}, {name}: mean {values.mean():+.1f} %, "
                f"mean absolute {values.abs().mean():.1f} %, "
                f"worst {values.loc[values.abs().idxmax()]:+.1f} %"
            )
        closer = int(((aged[column] - aged[reference]).abs() < (1 - aged[reference]).abs()).sum())
        r = np.corrcoef(aged[column], aged[reference])[0, 1]
        print(f"  {label} correlation with {reference}: {r:.2f}")
        print(f"  {label} closer than no update: {closer} of {len(aged)}")
    last = table.iloc[-1]
    change = {key: 100 * (last[key] - 1) for key in (column, "ratio_1s", "ratio_10s")}
    print(
        f"  {label} change by the last record: estimator {change[column]:+.1f} %, "
        f"pulses 1 s {change['ratio_1s']:+.1f} %, 10 s {change['ratio_10s']:+.1f} %"
    )


def plot(cycling: pd.DataFrame, checkups: pd.DataFrame, path: Path) -> None:
    with plot_style():
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
        panels = (
            (axes[0], cycling, "Estimate from ageing cycles"),
            (axes[1], checkups, "Estimate from check-ups"),
        )
        for axis, table, title in panels:
            axis.plot(
                table.order, table.ratio_1s, "o-", color=COLORS["measured"], label="pulses, 1 s"
            )
            axis.plot(
                table.order, table.ratio_10s, "^-", color=COLORS["auxiliary"], label="pulses, 10 s"
            )
            axis.plot(
                table.order,
                table.ratio_estimated,
                "s-",
                color=COLORS["simulated"],
                label="estimator",
            )
            axis.set_title(title)
            axis.set_ylabel("Resistance / first record [-]")
            axis.legend(loc="best")
        ratios = ["ratio_estimated", "ratio_1s", "ratio_10s"]
        low = float(min(cycling[ratios].min().min(), checkups[ratios].min().min()))
        high = float(max(cycling[ratios].max().max(), checkups[ratios].max().max()))
        for axis in axes[:2]:
            axis.set_ylim(low - 0.02, high + 0.02)
        axes[2].plot(
            checkups.order,
            checkups.capacity_ah,
            "o-",
            color=COLORS["measured"],
            label="measured (1C)",
        )
        axes[2].errorbar(
            checkups.order,
            checkups.estimate_ah,
            yerr=checkups.estimate_std_ah,
            fmt="s",
            capsize=3,
            color=COLORS["simulated"],
            label="estimated (±1 std)",
        )
        axes[2].set_title("Capacity")
        axes[2].set_ylabel("Capacity [Ah]")
        axes[2].legend(loc="best")
        for axis in axes:
            axis.set_xlabel("Check-up (0 = new cell)")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY / "examples/output/samsung_50e_ageing"
    )
    args = parser.parse_args()
    prefix = len(CELL) + 1
    names = sorted(p.stem[prefix:] for p in args.data_dir.glob(f"{CELL}_*.csv"))
    names = [n for n in names if not n.endswith(("T10", "T45"))]
    if FIRST not in names or LAST not in names:
        sys.exit(f"Files missing in {args.data_dir} (see docs/datasets/samsung_50e.md).")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)

    banner(f"Samsung INR21700-50E, cell {CELL} (experimental data, CC BY 4.0)")
    print(f"  citation: {CITATION}")
    check_names = [n for n in names if not n.endswith("ZYK")]
    cycle_names = [n for n in names if n.endswith("ZYK")]

    banner("1. Model of the new cell (first check-up)")
    first, _ = load(args.data_dir, FIRST)
    cell, noise, rmse, notes = calibrate(first)
    for note in notes:
        print(f"  fit warning (constant-parameter stage): {note}")
    parameters = cell.parameters
    print(
        f"  C/20 capacity {parameters.capacity_ah:.3f} Ah, calibration RMSE {1e3 * rmse:.1f} mV, "
        f"hysteresis {1e3 * parameters.hysteresis_v:.1f} mV"
    )
    print(
        "  R0 [mOhm] at SOC 0.2, 0.5, 0.8: "
        + ", ".join(f"{1e3 * float(parameters.at_soc(z).r0_ohm):.1f}" for z in (0.2, 0.5, 0.8))
    )

    banner("2. Check-ups: pulse reference and tracker")
    rows = []
    for order, name in enumerate(check_names):
        record, dropped = (first, 0) if name == FIRST else load(args.data_dir, name)
        tracker = cell.parameter_tracker(noise)
        result = track(cell, noise, record, tracker)
        half = np.flatnonzero((record[1] >= HALF_SOC_STEPS[0]) & (record[1] <= HALF_SOC_STEPS[1]))[
            -1
        ]
        rows.append(
            {
                "order": order,
                "file": name,
                **pulse_reference(record),
                "factor": float(result.resistance_scale[half]),
                "estimate_ah": float(result.capacity_ah[-1]),
                "estimate_std_ah": float(result.capacity_std_ah[-1]),
                "segments": len(result.capacity_segments),
                "repeated_times": dropped,
            }
        )
        print(f"  {name} done", flush=True)
    checkups = pd.DataFrame(rows)
    checkups["ratio_estimated"] = checkups.factor / checkups.factor.iloc[0]
    checkups["ratio_1s"] = checkups.r_1s_mohm / checkups.r_1s_mohm.iloc[0]
    checkups["ratio_10s"] = checkups.r_10s_mohm / checkups.r_10s_mohm.iloc[0]
    checkups["error_pct"] = 100.0 * (checkups.estimate_ah / checkups.capacity_ah - 1.0)
    checkups["no_update_error_pct"] = 100.0 * (
        checkups.capacity_ah.iloc[0] / checkups.capacity_ah - 1.0
    )
    checkups.to_csv(args.output_dir / "checkups.csv", index=False)
    print(checkups.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    banner("3. Independent test: resistance from the ageing cycles")
    rows = []
    for name in cycle_names:
        record, dropped = load(args.data_dir, name)
        following = names[names.index(name) + 1]
        reference = checkups[checkups.file == following].iloc[0]
        result = track(cell, noise, record, cycling_tracker(cell, noise, CYCLING_WINDOW_S))
        longer = track(cell, noise, record, cycling_tracker(cell, noise, FOLLOW_UP_WINDOW_S))
        rows.append(
            {
                "order": int(reference.order),
                "file": name,
                "reference_file": following,
                "factor": float(result.resistance_scale[-1]),
                "updates": result.n_resistance_updates,
                "factor_longer": float(longer.resistance_scale[-1]),
                "updates_longer": longer.n_resistance_updates,
                "switch_off_mohm": 1e3 * switch_off_resistance(record),
                "temperature_c": float(np.median(record[0].temperature_c)),
                "r_1s_mohm": float(reference.r_1s_mohm),
                "r_10s_mohm": float(reference.r_10s_mohm),
                "repeated_times": dropped,
            }
        )
        print(f"  {name} done", flush=True)
    cycling = pd.DataFrame(rows)
    cycling["ratio_estimated"] = cycling.factor / cycling.factor.iloc[0]
    cycling["ratio_1s"] = cycling.r_1s_mohm / cycling.r_1s_mohm.iloc[0]
    cycling["ratio_10s"] = cycling.r_10s_mohm / cycling.r_10s_mohm.iloc[0]
    cycling["ratio_longer"] = cycling.factor_longer / cycling.factor_longer.iloc[0]
    cycling["ratio_switch_off"] = cycling.switch_off_mohm / cycling.switch_off_mohm.iloc[0]
    cycling.to_csv(args.output_dir / "cycling.csv", index=False)
    print(cycling.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    compare(cycling, "cycles")
    print("\n  Follow-up, added after the results above: 0.6 s window")
    compare(cycling, "cycles, 0.6 s", "ratio_longer")
    print("\n  Follow-up, added after the results above: switch-off steps, no model")
    compare(cycling, "no model", "ratio_switch_off")

    banner("4. Consistency test: resistance from the check-ups")
    compare(checkups, "check-ups")

    banner("5. Capacity from the check-ups")
    aged = checkups.iloc[1:]
    for name, values in (("estimator", aged.error_pct), ("no update", aged.no_update_error_pct)):
        print(
            f"  {name}: mean {values.mean():+.1f} %, mean absolute {values.abs().mean():.1f} %, "
            f"worst {values.loc[values.abs().idxmax()]:+.1f} %"
        )
    within = int(((aged.estimate_ah - aged.capacity_ah).abs() <= aged.estimate_std_ah).sum())
    print(f"  within one standard deviation: {within} of {len(aged)}")
    twice = int(((aged.estimate_ah - aged.capacity_ah).abs() <= 2 * aged.estimate_std_ah).sum())
    print(f"  within two standard deviations: {twice} of {len(aged)}")
    print(
        f"  standard deviation: {aged.estimate_std_ah.min():.3f} to "
        f"{aged.estimate_std_ah.max():.3f} Ah"
    )
    closer = int((aged.error_pct.abs() < aged.no_update_error_pct.abs()).sum())
    print(f"  closer than no update: {closer} of {len(aged)}")
    first_row, last_row = checkups.iloc[0], checkups.iloc[-1]
    print(f"  first check-up (the calibration one): {first_row.error_pct:+.1f} %")
    print(
        "  fall from first to last check-up: measured "
        f"{100 * (1 - last_row.capacity_ah / first_row.capacity_ah):.1f} %, estimated "
        f"{100 * (1 - last_row.estimate_ah / first_row.estimate_ah):.1f} %"
    )
    for name in (FIRST, LAST):
        record, _ = load(args.data_dir, name)
        data, step = record
        dt = np.diff(data.time_s, prepend=data.time_s[0])
        slow = float(np.sum((data.current_a * dt)[step == DISCHARGE_STEP]) / 3600.0)
        estimate = float(checkups[checkups.file == name].estimate_ah.iloc[0])
        gap = 100 * (estimate / slow - 1)
        print(f"  {name}: C/20 discharge {slow:.3f} Ah, estimate {gap:+.1f} % against it")

    banner("6. Follow-up: where the capacity bias comes from")
    print(f"  fitted hysteresis: {1e3 * cell.parameters.hysteresis_v:.1f} mV")
    print("  rested voltage minus OCV curve, first check-up [mV]:")
    offsets = rest_offsets(cell, noise, first)
    print(offsets.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    errors = []
    for row in checkups.itertuples():
        record = first if row.file == FIRST else load(args.data_dir, row.file)[0]
        capacity, std = capacity_only(cell, noise, record, rest_hysteresis_v=0.0)
        errors.append((row.file, capacity, std, 100.0 * (capacity / row.capacity_ah - 1.0)))
    none = np.array([e[3] for e in errors[1:]])
    print(
        f"  no correction at rests, 15 aged check-ups: mean {none.mean():+.1f} %, "
        f"worst {none[np.argmax(np.abs(none))]:+.1f} %"
    )
    for name, capacity, std, _ in (errors[0], errors[-1]):
        record, _ = load(args.data_dir, name)
        data, step = record
        dt = np.diff(data.time_s, prepend=data.time_s[0])
        slow = float(np.sum((data.current_a * dt)[step == DISCHARGE_STEP]) / 3600.0)
        gap = 100 * (capacity / slow - 1)
        print(f"  {name}: {capacity:.3f} ± {std:.3f} Ah, {gap:+.1f} % against C/20 {slow:.3f} Ah")

    figure = args.output_dir / "samsung_50e_ageing.png"
    plot(cycling, checkups, figure)
    print(f"\n  figure: {figure}")


if __name__ == "__main__":
    main()
