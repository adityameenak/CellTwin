"""SOC estimation with an extended Kalman filter on the LG 18650HG2 dataset, -20 to 40 degC.

Workflow
--------
1. **Model per temperature**: pseudo-OCV and capacity from the C/20 test; the 1RC +
   hysteresis + Butler-Volmer model with R0 tabulated over SOC (model B+BV of
   ``lg_hg2_temperature.py``) fitted to the discharge part of the HPPC test.
2. **Noise model**, fixed before any test cycle is used: the open-loop voltage residuals
   of the 25 degC model on the tuning cycles Mixed1-4 give the voltage-error standard
   deviation and correlation time (:meth:`EKFNoise.from_residuals`). The same noise
   model is used at every temperature. Process noise keeps its defaults.
3. **Reference SOC**: Coulomb counting of the measured current from SOC 1 (every test
   starts after a full CC-CV charge), with the C/20 capacity at the test temperature.
   It is a reference, not ground truth: it inherits the current sensor's error and the
   capacity definition of the pseudo-OCV.
4. **Scenarios on test cycles** (not used for calibration or noise identification):

   - *Unknown initial SOC*: the filter starts 20 % into the record, under load, with
     SOC guess 0.5 +- 0.3 and an unknown hysteresis state (0 +- 0.6). Compared with
     open-loop Coulomb counting from the same guess, with the same filter treating the
     voltage error as white (correlation time 0), and with a current-offset state.
   - *Biased current sensor*: an artificial +0.1 A offset is added to the measured
     current (about 3.6-4 % SOC per hour of drift for this cell); the filter starts
     from the correct state. Compared: Coulomb counting of the biased current, the
     filter without and with a current-offset state (prior 0 +- 0.2 A, twice the
     injected offset). Control: the filter with the offset state on the unmodified
     current, to show what offset it infers from model error alone.

Test cycles: as in ``lg_hg2_temperature.py`` (all valid drive cycles; at 25 degC the
tuning cycles Mixed1-4 and the empty HWFET file are excluded; the 40 degC Mixed4-8
runs at about 23 degC are excluded).

Run from the repository root (about 20 minutes)::

    python examples/lg_hg2_state_estimation.py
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

from celltwin import DigitalTwin, EKFNoise, ExtendedKalmanFilter
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning, DataValidationError
from celltwin.models.electrical import integrate_soc_change
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPOSITORY / "datasets" / "external" / "kollmeyer_lg_hg2"
FOLDERS = ("n20degC", "n10degC", "0degC", "10degC", "25degC", "40degC")
LABELS = {"n20degC": -20, "n10degC": -10, "0degC": 0, "10degC": 10, "25degC": 25, "40degC": 40}
SOC_BREAKPOINTS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
STRUCTURE = ["R0", "R1", "C1", "M", "GAMMA", "I0"]
CYCLES = ("UDDS", "HWFET", "LA92", "US06", *(f"Mixed{k}" for k in range(1, 9)))
TUNING = ("Mixed1", "Mixed2", "Mixed3", "Mixed4")
EXCLUDED_AT_25C = {*TUNING, "HWFET"}
START_FRACTION = 0.2
SOC_GUESS, SOC_GUESS_STD = 0.5, 0.3
CURRENT_BIAS_A = 0.1
SETTLING_S = 600.0
BIAS_PRIOR_STD_A = 0.2
# one colour per method in every panel; every pair that shares a panel passes the
# palette validator's colour-vision and normal-vision checks
METHOD_COLORS = {
    "reference": SERIES_COLORS[0],  # blue
    "EKF": SERIES_COLORS[2],  # aqua
    "Coulomb counting": SERIES_COLORS[1],  # orange
    "EKF + offset state": SERIES_COLORS[6],  # violet
    "EKF, white noise": SERIES_COLORS[5],  # green
}
WITHIN = 0.02


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def trim_hppc(data):  # type: ignore[no-untyped-def]
    """Keep the HPPC discharge part (see ``lg_hg2_temperature.py``)."""
    t, i, temperature = data.time_s, data.current_a, data.temperature_c
    discharged = np.concatenate(([0.0], np.cumsum(i[:-1] * np.diff(t))))
    peak = int(np.argmax(discharged))
    reference = np.median(temperature[: peak + 1])
    after = np.arange(i.size) > peak
    leave = np.flatnonzero(after & ((np.abs(temperature - reference) > 3.0) | (i < -0.5)))
    end = int(leave[0]) if leave.size else i.size
    return data.slice_time(None, t[end - 1])


def reference_soc(data, capacity_ah: float):  # type: ignore[no-untyped-def]
    return 1.0 + integrate_soc_change(data.time_s, data.current_a, capacity_ah)


def unknown_start(cell, data, noise, current_bias=False):  # type: ignore[no-untyped-def]
    """Filter started under load with a wrong SOC guess; returns metrics and traces."""
    reference = reference_soc(data, cell.nominal_capacity_ah)
    start = int(np.searchsorted(data.time_s, data.time_s[0] + START_FRACTION * data.duration_s))
    part = data.slice_time(data.time_s[start], None)
    ekf = ExtendedKalmanFilter(cell.parameters, cell.ocv_curve, noise, current_bias=current_bias)
    result = ekf.run(
        part.time_s,
        part.current_a,
        part.voltage_v,
        SOC_GUESS,
        SOC_GUESS_STD,
        temperature_c=part.temperature_c,
        initial_hysteresis=0.0,
        hysteresis_std=0.6,
        current_bias_std_a=BIAS_PRIOR_STD_A,
    )
    truth = reference[start:]
    error = result.soc - truth
    elapsed = result.time_s - result.time_s[0]
    inside = np.flatnonzero(np.abs(error) <= WITHIN)
    metrics = result.soc_metrics(truth, after_s=SETTLING_S)
    return {
        "initial_error": SOC_GUESS - truth[0],
        "time_to_2pct_s": float(elapsed[inside[0]]) if inside.size else np.nan,
        "rmse": metrics["rmse"],
        "max_abs": metrics["max_abs"],
        "final_error": float(error[-1]),
        "within_3_sigma": metrics["within_3_sigma"],
    }, (result, truth)


def biased_sensor(cell, data, noise):  # type: ignore[no-untyped-def]
    """Correct start; current sensor offset by CURRENT_BIAS_A (and a clean control)."""
    reference = reference_soc(data, cell.nominal_capacity_ah)
    biased = data.current_a + CURRENT_BIAS_A
    counted = 1.0 + integrate_soc_change(data.time_s, biased, cell.nominal_capacity_ah)

    def run(current, current_bias):  # type: ignore[no-untyped-def]
        ekf = ExtendedKalmanFilter(
            cell.parameters, cell.ocv_curve, noise, current_bias=current_bias
        )
        return ekf.run(
            data.time_s,
            current,
            data.voltage_v,
            1.0,
            0.01,
            temperature_c=data.temperature_c,
            initial_hysteresis=1.0,
            hysteresis_std=0.05,
            current_bias_std_a=BIAS_PRIOR_STD_A,
        )

    plain, offset, control = run(biased, False), run(biased, True), run(data.current_a, True)
    return {
        "duration_h": data.duration_s / 3600.0,
        "counting_final_error": float(counted[-1] - reference[-1]),
        "ekf_final_error": float(plain.soc[-1] - reference[-1]),
        "ekf_max_abs": plain.soc_metrics(reference)["max_abs"],
        "ekf_within_3_sigma": plain.soc_metrics(reference)["within_3_sigma"],
        "offset_final_error": float(offset.soc[-1] - reference[-1]),
        "offset_max_abs": offset.soc_metrics(reference)["max_abs"],
        "offset_within_3_sigma": offset.soc_metrics(reference)["within_3_sigma"],
        "offset_estimate_a": float(offset.states[-1, -1]),
        "offset_estimate_std_a": float(offset.state_std[-1, -1]),
        "control_final_error": float(control.soc[-1] - reference[-1]),
        "control_offset_estimate_a": float(control.states[-1, -1]),
    }, (plain, offset, reference, counted)


def build_models(data_root):  # type: ignore[no-untyped-def]
    """Calibrated cell and usable drive cycles for each temperature folder."""
    banner("1. Model per temperature (C/20 OCV, HPPC calibration of 1RC + H + I0, R0 table)")
    cells: dict[str, DigitalTwin] = {}
    cycles: dict[str, dict[str, object]] = {}
    excluded: list[str] = []
    for folder in FOLDERS:
        directory = data_root / folder
        c20 = load_mcmaster_test(find_test(directory, "C20DisCh"))
        ocv = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v)
        hppc = trim_hppc(load_mcmaster_test(find_test(directory, "HPPC")))
        calibration_temperature = float(np.mean(hppc.temperature_c))
        cell = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah, name=folder)
        cell.set_ocv_curve(ocv.curve)
        cell.fit(hppc, parameters=STRUCTURE, initial_soc=1.0, initial_hysteresis=1.0)
        fit = cell.fit(
            hppc,
            model="thevenin_soc",
            soc_breakpoints=SOC_BREAKPOINTS,
            parameters=["R0"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        cells[folder] = cell
        cycles[folder] = {}
        for name in CYCLES:
            try:
                data = load_mcmaster_test(find_test(directory, name))
            except FileNotFoundError:
                continue
            except DataValidationError:
                excluded.append(f"{folder}/{name}: fails data validation")
                continue
            if abs(float(np.mean(data.temperature_c[:50])) - calibration_temperature) > 6.0:
                excluded.append(f"{folder}/{name}: starts at a different temperature")
                continue
            cycles[folder][name] = data
        print(
            f"  {folder:8s} capacity {ocv.discharge_capacity_ah:.3f} Ah, HPPC fit "
            f"{1e3 * fit.metrics.rmse_v:.1f} mV, I0 {cell.parameters.exchange_current_a:.3f} A"
        )
    for line in excluded:
        print(f"  excluded {line}")
    return cells, cycles


def identify_noise(cells, cycles):  # type: ignore[no-untyped-def]
    """Voltage-error model from the 25 degC tuning-cycle residuals."""
    residuals = []
    for name in TUNING:
        data = cycles["25degC"][name]
        evaluation = cells["25degC"].evaluate(
            data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore"
        )
        residuals.append((evaluation.simulation.time_s, evaluation.residuals_v))
    return EKFNoise.from_residuals(residuals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "lg_hg2_state_estimation",
    )
    args = parser.parse_args()
    missing = [f for f in FOLDERS if not (args.data_root / f).is_dir()]
    if missing:
        sys.exit(f"Missing folders {missing} in {args.data_root}; see docs/datasets/lg_hg2.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)  # findings are reported explicitly
    start_clock = time.time()

    banner("LG 18650HG2, six temperatures (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")

    # 1. models -------------------------------------------------------------------------
    cells, cycles = build_models(args.data_root)

    # 2. noise model from tuning-cycle residuals ----------------------------------------
    banner("2. Noise model from open-loop residuals on the 25 degC tuning cycles Mixed1-4")
    noise = identify_noise(cells, cycles)
    white = EKFNoise(voltage_std_v=noise.voltage_std_v)
    print(
        f"  voltage error {1e3 * noise.voltage_std_v:.1f} mV, correlation time "
        f"{noise.voltage_correlation_time_s:.0f} s; process noise: defaults"
    )

    # 3-4. scenarios on test cycles -----------------------------------------------------
    banner("3-4. Test cycles: unknown initial SOC and biased current sensor")
    rows_unknown, rows_bias = [], []
    traces: dict[str, object] = {}
    for folder in FOLDERS:
        for name, data in cycles[folder].items():
            if folder == "25degC" and name in EXCLUDED_AT_25C:
                continue
            cell = cells[folder]
            for variant, model_noise, offset_state in (
                ("EKF", noise, False),
                ("EKF, white noise", white, False),
                ("EKF + offset state", noise, True),
            ):
                metrics, trace = unknown_start(cell, data, model_noise, offset_state)
                rows_unknown.append(
                    {"folder": folder, "cycle": name, "filter": variant, **metrics}
                )
                if folder == "25degC" and name == "UDDS" and variant == "EKF":
                    traces["unknown"] = trace
            metrics, trace = biased_sensor(cell, data, noise)
            rows_bias.append({"folder": folder, "cycle": name, **metrics})
            if folder == "25degC" and name == "UDDS":
                traces["bias"] = trace
            print(f"  {folder:8s} {name:7s} done ({time.time() - start_clock:.0f} s)", flush=True)
    unknown = pd.DataFrame(rows_unknown)
    bias = pd.DataFrame(rows_bias)
    unknown.to_csv(args.output_dir / "unknown_initial_soc.csv", index=False)
    bias.to_csv(args.output_dir / "biased_current_sensor.csv", index=False)

    banner("Unknown initial SOC: medians over test cycles (errors in % SOC)")
    summary = (
        unknown.groupby(["folder", "filter"], sort=False)
        .agg(
            cycles=("cycle", "size"),
            initial_error=("initial_error", lambda v: 100 * np.median(np.abs(v))),
            time_to_2pct_s=("time_to_2pct_s", "median"),
            rmse=("rmse", lambda v: 100 * np.median(v)),
            max_abs=("max_abs", lambda v: 100 * np.median(v)),
            worst_max_abs=("max_abs", lambda v: 100 * np.max(v)),
            within_3_sigma=("within_3_sigma", "median"),
        )
        .round(2)
    )
    print(summary.to_string())
    banner("Biased current sensor (+0.1 A): medians over test cycles (errors in % SOC)")

    def pct(column):  # type: ignore[no-untyped-def]
        return (column, lambda v: 100 * np.median(np.abs(v)))

    bias_summary = (
        bias.groupby("folder", sort=False)
        .agg(
            cycles=("cycle", "size"),
            hours=("duration_h", "median"),
            counting_final=pct("counting_final_error"),
            ekf_final=pct("ekf_final_error"),
            ekf_max=pct("ekf_max_abs"),
            ekf_3sig=("ekf_within_3_sigma", "median"),
            offset_final=pct("offset_final_error"),
            offset_max=pct("offset_max_abs"),
            offset_3sig=("offset_within_3_sigma", "median"),
            control_final=pct("control_final_error"),
            offset_est_a=("offset_estimate_a", "median"),
            control_est_a=("control_offset_estimate_a", "median"),
        )
        .round(3)
    )
    print(bias_summary.to_string())

    # figure ----------------------------------------------------------------------------
    with plot_style():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        result, truth = traces["unknown"]  # type: ignore[misc]
        minutes = (result.time_s - result.time_s[0]) / 60.0
        ax = axes[0]
        ax.plot(
            minutes, truth, color=METHOD_COLORS["reference"], label="reference (Coulomb counting)"
        )
        ax.plot(minutes, result.soc, color=METHOD_COLORS["EKF"], ls="--", label="EKF")
        ax.fill_between(
            minutes,
            result.soc - 3 * result.soc_std,
            result.soc + 3 * result.soc_std,
            color=METHOD_COLORS["EKF"],
            alpha=0.15,
            lw=0,
            label="EKF 3-sigma",
        )
        ax.axhline(SOC_GUESS, color=COLORS["muted"], lw=1, ls=":", label="initial guess")
        ax.set(xlabel="Time since filter start [min]", ylabel="SOC", ylim=(0, 1))
        ax.set_title("25 degC UDDS, unknown initial SOC", loc="left")
        ax.legend(loc="lower left")

        result, offset, reference, counted = traces["bias"]  # type: ignore[misc]
        hours = (result.time_s - result.time_s[0]) / 3600.0
        ax = axes[1]
        ax.plot(
            hours,
            100 * (counted - reference),
            color=METHOD_COLORS["Coulomb counting"],
            label="Coulomb counting",
        )
        ax.plot(
            hours, 100 * (result.soc - reference), color=METHOD_COLORS["EKF"], ls="--", label="EKF"
        )
        ax.plot(
            hours,
            100 * (offset.soc - reference),
            color=METHOD_COLORS["EKF + offset state"],
            label="EKF + offset state",
        )
        ax.axhline(0, color=COLORS["muted"], lw=0.8)
        ax.set(xlabel="Time [h]", ylabel="SOC error [%]")
        ax.set_title("25 degC UDDS, current sensor +0.1 A", loc="left")
        ax.legend(loc="lower left")

        ax = axes[2]
        temperatures = [LABELS[f] for f in FOLDERS]
        for variant in ("EKF", "EKF, white noise", "EKF + offset state"):
            values = [
                100 * unknown[(unknown.folder == f) & (unknown["filter"] == variant)].rmse.median()
                for f in FOLDERS
            ]
            ax.plot(temperatures, values, marker="o", color=METHOD_COLORS[variant], label=variant)
        ax.set(xlabel="Temperature [degC]", ylabel="Median SOC RMSE after 10 min [%]")
        ax.set_ylim(bottom=0)
        ax.set_title("Unknown initial SOC, all test cycles", loc="left")
        ax.legend()
        fig.tight_layout()
        path = args.output_dir / "lg_hg2_state_estimation.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"\n  figure: {path}\n  total time {time.time() - start_clock:.0f} s")


if __name__ == "__main__":
    main()
