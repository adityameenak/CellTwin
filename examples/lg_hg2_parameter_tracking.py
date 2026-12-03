"""Online capacity and resistance estimation on the LG 18650HG2 dataset, -20 to 40 degC.

Models and the filter noise model are those of ``lg_hg2_state_estimation.py``. Estimator
settings were chosen on the 25 degC tuning cycles Mixed1-4; the test cycles below were
not used for calibration or for choosing settings. The dataset holds one new cell, so it
contains **no ageing**: capacity is checked against the C/20 capacity at each
temperature, and a resistance change is *emulated* on the measured voltage.

1. **Capacity from drive cycles.** Each record starts after a full charge (SOC 1, known)
   and ends with a 10-minute rest. The estimator reads the rest SOC from the OCV curve
   and divides the counted charge by the SOC change. Prior: the 3.0 Ah rating with a
   1 Ah standard deviation. The OCV curve comes from the same C/20 test as the
   reference capacity, so this is a consistency check, not an independent measurement.
2. **Capacity from HPPC rests**, several segments per temperature. The HPPC test also
   calibrated the model's dynamics and hysteresis.
3. **Resistance with an emulated change.** From a wrong SOC guess 20 % into each record
   (as in the state-estimation example), the filter runs on the measured voltage
   (control) and on the voltage with an extra drop of 50 % of the model's R0 +
   Butler-Volmer overpotential added. The estimate should rise by 0.5. SOC errors are
   compared with and without feeding the estimate back (``apply_resistance=True``,
   which is not the default).
4. **A real resistance change: temperature.** The 25 degC model (not temperature
   dependent) runs on the other temperatures' cycles. The estimate, relative to the
   25 degC control, is compared with the ratio of the fast resistance of the models
   calibrated at each temperature.

Run from the repository root (about 20 minutes)::

    python examples/lg_hg2_parameter_tracking.py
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
    trim_hppc,
)

from celltwin import (
    CapacityEstimator,
    ExtendedKalmanFilter,
    ParameterTracker,
    ResistanceEstimator,
)
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.exceptions import CellTwinWarning
from celltwin.models.electrical import charge_transfer_overpotential, integrate_soc_change
from celltwin.visualization import COLORS, plot_style

RATED_CAPACITY_AH = 3.0
PRIOR_STD_AH = 1.0
MIN_REST_S = 500.0  # the drive cycles end with a 600 s rest
INJECTED = 0.5
REFERENCE_CURRENT_A = 3.0


def capacity_estimate(cell, data, anchor_full):  # type: ignore[no-untyped-def]
    estimator = CapacityEstimator(
        cell.parameters,
        cell.ocv_curve,
        prior_capacity_ah=RATED_CAPACITY_AH,
        prior_std_ah=PRIOR_STD_AH,
        min_rest_s=MIN_REST_S,
        initial_hysteresis=1.0,
        current_interpolation=cell.current_interpolation,
    )
    if anchor_full:
        estimator.set_soc_anchor(1.0, 0.005)
    for t, i, v, temperature in zip(
        data.time_s, data.current_a, data.voltage_v, data.temperature_c, strict=True
    ):
        estimator.step(float(t), float(i), float(v), float(temperature))
    estimator.finalize()
    return estimator.estimate(), estimator


def model_drop(cell, data):  # type: ignore[no-untyped-def]
    """Model R0 + Butler-Volmer overpotential along the reference SOC."""
    parameters = cell.parameters
    soc = np.clip(reference_soc(data, cell.nominal_capacity_ah), 0.0, 1.0)
    return parameters.at_soc(soc).r0_ohm * data.current_a + charge_transfer_overpotential(
        data.current_a, parameters.exchange_current_a, data.temperature_c
    )


def fast_resistance(cell, temperature_c):  # type: ignore[no-untyped-def]
    """(R0 + eta_ct / I) at a 3 A step, averaged over SOC 0.3-0.7 [ohm]."""
    parameters = cell.parameters
    soc = np.linspace(0.3, 0.7, 9)
    r0 = float(np.mean(parameters.at_soc(soc).r0_ohm))
    eta = charge_transfer_overpotential(
        REFERENCE_CURRENT_A, parameters.exchange_current_a, temperature_c
    )
    return r0 + float(eta) / REFERENCE_CURRENT_A


def from_unknown_start(cell, data, voltage, noise, track):  # type: ignore[no-untyped-def]
    """Filter started under load with a wrong SOC guess; with or without tracking."""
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
        tracker = ParameterTracker(ekf, resistance=ResistanceEstimator(), apply_resistance=True)
        result = tracker.run(*arguments, **keywords)
    else:
        result = ekf.run(*arguments, **keywords)
    late = result.time_s >= result.time_s[0] + SETTLING_S
    rmse = float(np.sqrt(np.mean((result.soc - truth)[late] ** 2)))
    return rmse, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "lg_hg2_parameter_tracking",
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
        folder: {
            name: data
            for name, data in cycles[folder].items()
            if not (folder == "25degC" and name in EXCLUDED_AT_25C)
        }
        for folder in FOLDERS
    }

    # 1. capacity from drive cycles ------------------------------------------------------
    banner("1. Capacity from each test cycle (known full charge -> final rest)")
    rows = []
    for folder in FOLDERS:
        cell = cells[folder]
        for name, data in test[folder].items():
            estimate, estimator = capacity_estimate(cell, data, anchor_full=True)
            if estimate.n_segments == 0:
                print(
                    f"  {folder:8s} {name:7s} no segment ({estimator.n_rejected_rests} "
                    "rests outside the OCV range, "
                    f"{estimator.n_broken_segments} discarded for a data gap)"
                )
                continue
            drawn = -integrate_soc_change(data.time_s, data.current_a, 1.0)[-1]
            rows.append(
                {
                    "folder": folder,
                    "cycle": name,
                    "reference_ah": cell.nominal_capacity_ah,
                    "estimate_ah": estimate.capacity_ah,
                    "std_ah": estimate.std_ah,
                    "drawn_ah": float(drawn),
                    "error_pct": 100 * (estimate.capacity_ah / cell.nominal_capacity_ah - 1),
                }
            )
    capacity = pd.DataFrame(rows)
    capacity["within_2_std"] = (capacity.estimate_ah - capacity.reference_ah).abs() <= (
        2 * capacity.std_ah
    )
    capacity.to_csv(args.output_dir / "capacity_drive_cycles.csv", index=False)
    print(
        capacity.groupby("folder", sort=False)
        .agg(
            cycles=("cycle", "size"),
            c20_ah=("reference_ah", "first"),
            drawn_ah=("drawn_ah", "median"),
            estimate_ah=("estimate_ah", "median"),
            median_error_pct=("error_pct", "median"),
            worst_error_pct=("error_pct", lambda e: e.iloc[np.argmax(np.abs(e))]),
            std_ah=("std_ah", "median"),
            within_2_std=("within_2_std", "mean"),
        )
        .round(3)
        .to_string()
    )

    # 2. capacity from HPPC rests --------------------------------------------------------
    banner("2. Capacity from HPPC rest points (several segments)")
    for folder in FOLDERS:
        cell = cells[folder]
        hppc = trim_hppc(load_mcmaster_test(find_test(args.data_root / folder, "HPPC")))
        estimate, _ = capacity_estimate(cell, hppc, anchor_full=False)
        print(
            f"  {folder:8s} {estimate.n_segments} segments: {estimate.capacity_ah:.3f} +- "
            f"{estimate.std_ah:.3f} Ah vs C/20 {cell.nominal_capacity_ah:.3f} Ah "
            f"({100 * (estimate.capacity_ah / cell.nominal_capacity_ah - 1):+.1f} %)"
        )

    # 3. emulated resistance change ------------------------------------------------------
    banner(f"3. Emulated resistance change (+{INJECTED:.0%} of the model's R0 + BV drop)")
    rows = []
    traces = {}
    for folder in FOLDERS:
        cell = cells[folder]
        for name, data in test[folder].items():
            row = {"folder": folder, "cycle": name}
            drop = model_drop(cell, data)
            for label, voltage in (
                ("control", data.voltage_v),
                ("injected", data.voltage_v - INJECTED * drop),
            ):
                rmse, tracked = from_unknown_start(cell, data, voltage, noise, track=True)
                row[f"{label}_scale"] = float(tracked.resistance_scale[-1])
                row[f"{label}_windows"] = tracked.n_resistance_updates
                row[f"{label}_rmse_tracked"] = rmse
                row[f"{label}_rmse_fixed"], _ = from_unknown_start(
                    cell, data, voltage, noise, track=False
                )
                if folder == "25degC" and name == "UDDS":
                    traces[label] = tracked
            rows.append(row)
            print(f"  {folder:8s} {name:7s} done ({time.time() - clock:.0f} s)", flush=True)
    resistance = pd.DataFrame(rows)
    resistance["recovered"] = resistance.injected_scale - resistance.control_scale
    resistance.to_csv(args.output_dir / "resistance_emulated.csv", index=False)
    print("\n  Estimated factor (end of record; medians over test cycles)")
    print(
        resistance.groupby("folder", sort=False)
        .agg(
            cycles=("cycle", "size"),
            windows=("control_windows", "median"),
            control=("control_scale", "median"),
            control_min=("control_scale", "min"),
            control_max=("control_scale", "max"),
            injected=("injected_scale", "median"),
            recovered=("recovered", "median"),
            recovered_min=("recovered", "min"),
            recovered_max=("recovered", "max"),
        )
        .round(3)
        .to_string()
    )
    print("\n  SOC RMSE after 10 min [%], unknown initial SOC (medians)")
    columns = [
        "control_rmse_fixed",
        "control_rmse_tracked",
        "injected_rmse_fixed",
        "injected_rmse_tracked",
    ]
    print((100 * resistance.groupby("folder", sort=False)[columns].median()).round(2).to_string())

    # 4. temperature as a real resistance change -----------------------------------------
    banner("4. 25 degC model on other temperatures: estimate / 25 degC control")
    base = cells["25degC"]
    rows = []
    for folder in FOLDERS:
        for name, data in test[folder].items():
            _, tracked = from_unknown_start(base, data, data.voltage_v, noise, track=True)
            rows.append(
                {"folder": folder, "cycle": name, "scale": float(tracked.resistance_scale[-1])}
            )
        print(f"  {folder:8s} done ({time.time() - clock:.0f} s)", flush=True)
    cross = pd.DataFrame(rows)
    medians = cross.groupby("folder", sort=False).scale.median()
    temperature_of = {f: float(LABELS[f]) for f in FOLDERS}
    reference = {
        f: fast_resistance(cells[f], temperature_of[f]) / fast_resistance(base, 25.0)
        for f in FOLDERS
    }
    table = pd.DataFrame(
        {
            "estimate": medians,
            "relative_to_25degC": medians / medians["25degC"],
            "calibrated_ratio": pd.Series(reference),
        }
    )
    cross.to_csv(args.output_dir / "resistance_cross_temperature.csv", index=False)
    print(table.round(3).to_string())

    # figure -----------------------------------------------------------------------------
    with plot_style():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        temperatures = [LABELS[f] for f in FOLDERS]
        blue, aqua = METHOD_COLORS["reference"], METHOD_COLORS["EKF"]
        orange = METHOD_COLORS["Coulomb counting"]

        ax = axes[0]
        ax.plot(
            temperatures,
            [cells[f].nominal_capacity_ah for f in FOLDERS],
            color=blue,
            marker="s",
            label="C/20 capacity (reference)",
        )
        ax.plot(
            [LABELS[f] for f in capacity.folder],
            capacity.estimate_ah,
            color=aqua,
            ls="none",
            marker="o",
            markersize=4,
            label="estimate, one per cycle",
        )
        ax.set(xlabel="Temperature [degC]", ylabel="Capacity [Ah]")
        ax.set_title("Capacity from charge to a final rest", loc="left")
        ax.legend(loc="lower right")

        ax = axes[1]
        for label, color, text in (
            ("control", blue, "measured voltage"),
            ("injected", orange, f"+{INJECTED:.0%} drop added"),
        ):
            trace = traces[label]
            minutes = (trace.time_s - trace.time_s[0]) / 60.0
            ax.plot(minutes, trace.resistance_scale, color=color, label=text)
        ax.axhline(1.0, color=COLORS["muted"], lw=1, ls=":")
        ax.set(xlabel="Time since filter start [min]", ylabel="Resistance factor")
        ax.set_ylim(bottom=0)
        ax.set_title("25 degC UDDS, emulated resistance change", loc="left")
        ax.legend(loc="lower right")

        ax = axes[2]
        ax.plot(
            temperatures,
            table.calibrated_ratio,
            color=blue,
            marker="s",
            label="ratio of calibrated models",
        )
        ax.plot(
            temperatures,
            table.relative_to_25degC,
            color=aqua,
            marker="o",
            ls="--",
            label="online estimate",
        )
        ax.set(xlabel="Temperature [degC]", ylabel="Fast resistance / 25 degC value")
        ax.set_ylim(bottom=0)
        ax.set_title("25 degC model on other temperatures", loc="left")
        ax.legend()
        fig.tight_layout()
        path = args.output_dir / "lg_hg2_parameter_tracking.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"\n  figure: {path}\n  total time {time.time() - clock:.0f} s")


if __name__ == "__main__":
    main()
