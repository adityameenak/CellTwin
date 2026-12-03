"""Prediction, resistance baseline, history and recalibration on LG 18650HG2 data.

Models, noise model and test cycles are those of ``lg_hg2_state_estimation.py``. The
dataset holds one new cell, so it contains **no ageing**; a resistance change is
*emulated* by adding a voltage drop to measured data.

1. **Prediction with uncertainty.** The filter runs over the first half of each test
   cycle (known full charge at the start). The second half is predicted from the
   measured current and temperature (a perfectly known future load), and compared with
   the measured voltage: how often it lies in the 5-95 % band, and when it first
   reaches 3.0 V. A calibrated band would contain 90 % of the samples. Two noise
   models are compared: the one from the 25 degC tuning cycles, and one identified at
   each temperature from a single cycle (the baseline cycle of part 2), which is left
   out of the comparison.
2. **Resistance correction relative to a baseline.** The baseline factor is measured on
   one cycle per temperature (a Mixed1 tuning cycle at 25 degC, else UDDS) that is
   then left out. On the other cycles, from a wrong SOC guess, the SOC error without
   correction is compared with feeding back factor / baseline, on the measured voltage
   and with +50 % of the model's R0 + Butler-Volmer drop added.
3. **History.** ``DigitalTwin.update`` ingests the cycles one after another.
4. **Recalibration.** R0 is refitted on LA92 and checked on UDDS, on measured voltage
   (nothing changed) and with the emulated change.

Run from the repository root (about 25 minutes)::

    python examples/lg_hg2_digital_twin.py

``--limit N`` uses only the first N test cycles per temperature (a quick check).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lg_hg2_parameter_tracking import INJECTED, MIN_REST_S, model_drop
from lg_hg2_state_estimation import (
    DEFAULT_ROOT,
    EXCLUDED_AT_25C,
    FOLDERS,
    LABELS,
    METHOD_COLORS,
    REPOSITORY,
    SETTLING_S,
    SOC_GUESS,
    SOC_GUESS_STD,
    START_FRACTION,
    banner,
    build_models,
    identify_noise,
    reference_soc,
)

from celltwin import (
    CellHistory,
    EKFNoise,
    ExtendedKalmanFilter,
    ParameterTracker,
    ResistanceEstimator,
    predict_ahead,
)
from celltwin.data import CyclingData
from celltwin.data.adapters import LG_HG2_CITATION
from celltwin.exceptions import CellTwinWarning
from celltwin.visualization import COLORS, plot_style

CUTOFF_V = 3.0
N_SAMPLES = 300
FIGURE_MINUTES = 30
FIT_CYCLE, CHECK_CYCLE = "LA92", "UDDS"


def reference_cycle(folder: str) -> str:
    """The one cycle per temperature used for the baseline and per-temperature noise."""
    return "Mixed1" if folder == "25degC" else "UDDS"


def temperature_noise(cell, data):  # type: ignore[no-untyped-def]
    evaluation = cell.evaluate(data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore")
    return EKFNoise.from_residuals([(evaluation.simulation.time_s, evaluation.residuals_v)])


def predict_second_half(cell, data, noise):  # type: ignore[no-untyped-def]
    split = data.time_s.size // 2
    ekf = ExtendedKalmanFilter(cell.parameters, cell.ocv_curve, noise)
    ekf.reset(1.0, 0.005, initial_hysteresis=1.0, hysteresis_std=0.05)
    for k in range(split):
        ekf.step(
            float(data.time_s[k]),
            float(data.current_a[k]),
            float(data.voltage_v[k]),
            float(data.temperature_c[k]),
        )
    part = slice(split - 1, None)
    result = predict_ahead(
        ekf,
        data.time_s[part],
        data.current_a[part],
        temperature_c=data.temperature_c[part],
        n_samples=N_SAMPLES,
        cutoff_voltage_v=CUTOFF_V,
    )
    measured = data.voltage_v[split:]
    low, median, high = result.voltage_v[:, 1:]
    defined = np.isfinite(median)
    error = measured[defined] - median[defined]
    row = {
        "samples": int(measured.size),
        "undefined_fraction": float(1 - defined.mean()),
        "inside": float(np.mean((measured >= low)[defined] & (measured <= high)[defined])),
        "below_band": float(np.mean(measured[defined] < low[defined])),
        "above_band": float(np.mean(measured[defined] > high[defined])),
        "half_width_mv": float(1e3 * np.median((high - low)[defined]) / 2),
        "rmse_mv": float(1e3 * np.sqrt(np.mean(error**2))),
        "bias_mv": float(1e3 * np.mean(error)),
    }
    reached = np.flatnonzero(data.voltage_v <= CUTOFF_V)
    if reached.size and reached[0] >= split:
        now = data.time_s[split - 1]
        actual = float(data.time_s[reached[0]] - now)
        q = result.cutoff_time_quantiles() - now
        row.update(
            remaining_min=actual / 60,
            predicted_q5_min=float(q[0]) / 60,
            predicted_q50_min=float(q[1]) / 60,
            predicted_q95_min=float(q[2]) / 60,
        )
    return row, (data.time_s[split:], measured, low, median, high)


def tracked_run(cell, data, voltage, noise, baseline=None, apply=False, track=True):  # type: ignore[no-untyped-def]
    """Filter started 20 % into the record with a wrong SOC guess."""
    start = int(np.searchsorted(data.time_s, data.time_s[0] + START_FRACTION * data.duration_s))
    truth = reference_soc(data, cell.nominal_capacity_ah)[start:]
    ekf = ExtendedKalmanFilter(cell.parameters, cell.ocv_curve, noise)
    arguments = (
        data.time_s[start:],
        data.current_a[start:],
        voltage[start:],
        SOC_GUESS,
        SOC_GUESS_STD,
    )
    keywords = {
        "temperature_c": data.temperature_c[start:],
        "initial_hysteresis": 0.0,
        "hysteresis_std": 0.6,
    }
    if track:
        tracker = ParameterTracker(
            ekf,
            resistance=ResistanceEstimator(),
            apply_resistance=apply,
            resistance_baseline=baseline,
        )
        result = tracker.run(*arguments, **keywords)
        scale = float(result.resistance_scale[-1])
    else:
        result = ekf.run(*arguments, **keywords)
        scale = float("nan")
    late = result.time_s >= result.time_s[0] + SETTLING_S
    return float(np.sqrt(np.mean((result.soc - truth)[late] ** 2))), scale


def with_voltage(data, voltage):  # type: ignore[no-untyped-def]
    return CyclingData.from_arrays(
        data.time_s, data.current_a, voltage, temperature_c=data.temperature_c
    )


def plot_figure(example, prediction, resistance, path):  # type: ignore[no-untyped-def]
    """Example band, coverage by temperature and SOC error with the emulated change."""
    with plot_style():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        blue, aqua = METHOD_COLORS["reference"], METHOD_COLORS["EKF"]
        orange = METHOD_COLORS["Coulomb counting"]

        ax = axes[0]
        if example is not None:
            t, measured, low, median, high = example
            minutes = (t - t[0]) / 60.0
            ax.fill_between(minutes, low, high, color=aqua, alpha=0.35, label="5-95 % band")
            ax.plot(minutes, measured, color=blue, lw=0.8, label="measured")
            ax.plot(minutes, median, color=orange, lw=0.8, label="predicted median")
            ax.set(xlabel="Time since prediction start [min]", ylabel="Voltage [V]")
            ax.set_title(f"25 degC UDDS, last {FIGURE_MINUTES} min of the prediction", loc="left")
            ax.set_xlim(minutes[-1] - FIGURE_MINUTES, minutes[-1])
            ax.legend(loc="lower left")

        ax = axes[1]
        for variant, color, marker, text in (
            ("25 degC noise", orange, "s", "noise from 25 degC"),
            ("local noise", aqua, "o", "noise per temperature"),
        ):
            rows = prediction[prediction.noise == variant]
            values = rows.groupby("folder", sort=False).inside.median()
            temperatures = [LABELS[f] for f in values.index]
            ax.plot(temperatures, values, color=color, marker=marker, label=text)
        ax.axhline(0.9, color=COLORS["muted"], lw=1, ls=":", label="nominal 90 %")
        ax.set(xlabel="Temperature [degC]", ylabel="Share inside 5-95 % band (median)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Coverage of the prediction band", loc="left")
        ax.legend(loc="lower right")

        ax = axes[2]
        if resistance is not None:
            medians = resistance.groupby("folder", sort=False).median(numeric_only=True)
            x = [LABELS[f] for f in medians.index]
            ax.plot(
                x,
                100 * medians.injected_rmse_fixed,
                color=orange,
                marker="s",
                label="no correction",
            )
            ax.plot(
                x,
                100 * medians.injected_rmse_baseline,
                color=aqua,
                marker="o",
                label="factor / baseline fed back",
            )
            ax.set(xlabel="Temperature [degC]", ylabel="SOC RMSE [%]")
            ax.set_ylim(bottom=0)
            ax.set_title(f"+{INJECTED:.0%} resistance drop (emulated)", loc="left")
            ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "lg_hg2_digital_twin",
    )
    args = parser.parse_args()
    missing = [f for f in FOLDERS if not (args.data_root / f).is_dir()]
    if missing:
        sys.exit(f"Missing folders {missing} in {args.data_root}; see docs/datasets/lg_hg2.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)
    clock = time.time()

    banner("LG 18650HG2, six temperatures (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")
    cells, cycles = build_models(args.data_root)
    noise = identify_noise(cells, cycles)
    test = {
        folder: dict(
            [
                (name, data)
                for name, data in cycles[folder].items()
                if not (folder == "25degC" and name in EXCLUDED_AT_25C)
            ][: args.limit]
        )
        for folder in FOLDERS
    }

    def progress(text: str) -> None:
        print(f"  {text} done ({time.time() - clock:.0f} s)", flush=True)

    # 1. prediction ----------------------------------------------------------------------
    banner("1. Predicting the second half of each test cycle")
    rows = []
    example = None
    for folder in FOLDERS:
        cell = cells[folder]
        left_out = reference_cycle(folder)
        local = temperature_noise(cell, cycles[folder][left_out])
        print(
            f"  {folder:8s} noise from {left_out}: {1e3 * local.voltage_std_v:.1f} mV, "
            f"{local.voltage_correlation_time_s:.0f} s (25 degC model: "
            f"{1e3 * noise.voltage_std_v:.1f} mV, {noise.voltage_correlation_time_s:.0f} s)"
        )
        for name, data in test[folder].items():
            if name == left_out:
                continue
            for variant, model_noise in (("25 degC noise", noise), ("local noise", local)):
                row, trace = predict_second_half(cell, data, model_noise)
                rows.append({"folder": folder, "cycle": name, "noise": variant, **row})
                if (folder, variant) == ("25degC", "25 degC noise") and (
                    name == "UDDS" or example is None
                ):
                    example = trace
        progress(folder)
    prediction = pd.DataFrame(rows)
    prediction.to_csv(args.output_dir / "prediction.csv", index=False)
    summary = prediction.groupby(["noise", "folder"], sort=False).agg(
        cycles=("cycle", "size"),
        inside=("inside", "median"),
        inside_min=("inside", "min"),
        inside_max=("inside", "max"),
        below=("below_band", "median"),
        above=("above_band", "median"),
        half_width_mv=("half_width_mv", "median"),
        rmse_mv=("rmse_mv", "median"),
        bias_mv=("bias_mv", "median"),
        undefined=("undefined_fraction", "max"),
    )
    print(summary.round(3).to_string())

    print(f"\n  Time to {CUTOFF_V} V (cycles reaching it only in the predicted half)")
    print("  beyond: share whose median prediction is later than the end of the record")
    cut = prediction.dropna(subset=["remaining_min"]).copy()
    cut["covered"] = (cut.predicted_q5_min <= cut.remaining_min + 1e-9) & (
        cut.remaining_min <= cut.predicted_q95_min + 1e-9
    )
    cut["error_min"] = (cut.predicted_q50_min - cut.remaining_min).replace(np.inf, np.nan)
    cut["beyond"] = np.isinf(cut.predicted_q50_min)
    cut["abs_pct"] = 100 * cut.error_min.abs() / cut.remaining_min
    print(
        cut.groupby(["noise", "folder"], sort=False)
        .agg(
            cycles=("cycle", "size"),
            remaining_min=("remaining_min", "median"),
            median_error_min=("error_min", "median"),
            median_abs_pct=("abs_pct", "median"),
            beyond=("beyond", "mean"),
            covered=("covered", "mean"),
        )
        .round(2)
        .to_string()
    )

    # 2. resistance relative to a baseline -----------------------------------------------
    banner("2. Resistance correction relative to a baseline from one cycle")
    rows = []
    for folder in FOLDERS:
        cell = cells[folder]
        name = reference_cycle(folder)
        reference_data = cycles[folder][name]
        _, baseline = tracked_run(cell, reference_data, reference_data.voltage_v, noise)
        for cycle, data in test[folder].items():
            if cycle == name:
                continue
            row = {"folder": folder, "cycle": cycle, "baseline": baseline}
            drop = model_drop(cell, data)
            for label, voltage in (
                ("control", data.voltage_v),
                ("injected", data.voltage_v - INJECTED * drop),
            ):
                row[f"{label}_rmse_fixed"], _ = tracked_run(
                    cell, data, voltage, noise, track=False
                )
                row[f"{label}_rmse_baseline"], scale = tracked_run(
                    cell, data, voltage, noise, baseline=baseline, apply=True
                )
                row[f"{label}_ratio"] = scale / baseline
            rows.append(row)
        progress(folder)
    if rows:
        resistance = pd.DataFrame(rows)
        resistance.to_csv(args.output_dir / "resistance_baseline.csv", index=False)
        medians = resistance.groupby("folder", sort=False).median(numeric_only=True)
        print("\n  baseline factor and factor/baseline at the end of each record (medians)")
        print(medians[["baseline", "control_ratio", "injected_ratio"]].round(3).to_string())
        print("\n  SOC RMSE after 10 min [%] (medians)")
        columns = [
            "control_rmse_fixed",
            "control_rmse_baseline",
            "injected_rmse_fixed",
            "injected_rmse_baseline",
        ]
        print((100 * medians[columns]).round(2).to_string())
    else:
        resistance = None

    # 3. history -------------------------------------------------------------------------
    banner("3. History: DigitalTwin.update over the test cycles in turn")
    rows = []
    for folder in FOLDERS:
        cell = cells[folder]
        cell.history = CellHistory()
        for k, (name, data) in enumerate(test[folder].items()):
            record, _ = cell.update(
                data,
                initial_soc=1.0,
                initial_soc_std=0.005,
                initial_soc_is_reference=True,
                initial_hysteresis=1.0,
                noise=noise,
                label=name,
                min_rest_s=MIN_REST_S,
            )
            rows.append(
                {
                    "folder": folder,
                    "n": k + 1,
                    "cycle": name,
                    "reference_ah": cell.nominal_capacity_ah,
                    "capacity_ah": record.capacity_ah,
                    "capacity_std_ah": record.capacity_std_ah,
                    "segments": len(cell.history.capacity_segments),
                    "resistance_factor": record.resistance_factor,
                }
            )
        cell.history.save(args.output_dir / f"history_{folder}.json", overwrite=True)
        cell.history = CellHistory()
        progress(folder)
    history = pd.DataFrame(rows)
    history.to_csv(args.output_dir / "history.csv", index=False)
    history["error_pct"] = 100 * (history.capacity_ah / history.reference_ah - 1)
    for folder, group in history.groupby("folder", sort=False):
        first = group.dropna(subset=["capacity_ah"])
        factor = group.resistance_factor.dropna()
        if first.empty:
            print(f"  {folder:8s} no capacity segment")
            continue
        print(
            f"  {folder:8s} {group.segments.iloc[-1]:2d} segments: capacity error "
            f"{first.error_pct.iloc[0]:+6.2f} % (first) -> {first.error_pct.iloc[-1]:+6.2f} % "
            f"(all), std {first.capacity_std_ah.iloc[0]:.3f} -> "
            f"{first.capacity_std_ah.iloc[-1]:.3f} Ah; resistance factor "
            f"{factor.min():.2f}-{factor.max():.2f}"
        )

    # 4. recalibration -------------------------------------------------------------------
    banner(f"4. Recalibrating R0 on {FIT_CYCLE}, checked on {CHECK_CYCLE}")
    rows = []
    for folder in FOLDERS:
        cell = cells[folder]
        if FIT_CYCLE not in cycles[folder] or CHECK_CYCLE not in cycles[folder]:
            print(f"  {folder:8s} skipped: cycle missing")
            continue
        fit_data, check_data = cycles[folder][FIT_CYCLE], cycles[folder][CHECK_CYCLE]
        inside = (cell.parameters.soc_breakpoints >= 0.2) & (
            cell.parameters.soc_breakpoints <= 0.9
        )
        for label, share in (("control", 0.0), ("injected", INJECTED)):
            original = cell.parameters
            report = cell.recalibrate(
                with_voltage(fit_data, fit_data.voltage_v - share * model_drop(cell, fit_data)),
                with_voltage(
                    check_data, check_data.voltage_v - share * model_drop(cell, check_data)
                ),
                initial_soc=1.0,
                validation_initial_soc=1.0,
                initial_hysteresis=1.0,
            )
            ratio = (
                np.asarray(report.candidate_parameters.r0_ohm)[inside]
                / np.asarray(original.r0_ohm)[inside]
            )
            rows.append(
                {
                    "folder": folder,
                    "case": label,
                    "adopted": report.adopted,
                    "rmse_before_mv": 1e3 * report.current.rmse_v,
                    "rmse_after_mv": 1e3 * report.candidate.rmse_v,
                    "improvement": report.improvement,
                    "r0_ratio": float(np.median(ratio)),
                }
            )
            if report.adopted:
                cell.rollback()
        progress(folder)
    recalibration = pd.DataFrame(rows)
    recalibration.to_csv(args.output_dir / "recalibration.csv", index=False)
    print(recalibration.round(3).to_string(index=False))

    path = args.output_dir / "lg_hg2_digital_twin.png"
    plot_figure(example, prediction, resistance, path)
    print(f"\n  figure: {path}\n  total time {time.time() - clock:.0f} s")


if __name__ == "__main__":
    main()
