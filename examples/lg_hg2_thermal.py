"""Lumped thermal model on the LG 18650HG2 dataset, -20 to 40 degC.

Electrical models are those of ``lg_hg2_state_estimation.py``. The dataset records the
cell's surface temperature but no ambient sensor, so the **ambient temperature of each
record is taken to be the mean of its first 50 temperature samples** (the cell starts
equilibrated in the chamber). Entropic heat is neglected: the data give no entropy coefficient.

1. **Calibration**: heat capacity and thermal resistance per temperature, fitted to one
   drive cycle (Mixed1) with heat computed from the measured voltage.
2. **Test cycles** (all others; at 25 degC also not Mixed2-4 or HWFET): temperature
   from measured heat, and from the coupled model using the current only, against the
   yardstick of assuming the cell stays at ambient. The 25 degC thermal parameters are
   also tried at every temperature. Records whose coulomb-counted SOC leaves the OCV
   curve are left out, since no heat can be computed there.
3. **Coupling in the voltage**: temperature-dependent parameters (all six
   calibrations) with the cell temperature measured, simulated by the coupled model, or
   held at ambient.

Run from the repository root (about 1 minute)::

    python examples/lg_hg2_thermal.py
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
    banner,
    build_models,
    trim_hppc,
)

from celltwin import (
    ElectroThermalModel,
    TemperatureDependentParameters,
    TheveninModel,
    fit_thermal,
    measured_heat_w,
)
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.exceptions import CellTwinError, CellTwinWarning
from celltwin.models import simulate_temperature
from celltwin.models.electrical import integrate_soc_change
from celltwin.visualization import COLORS, plot_style

CALIBRATION_CYCLE = "Mixed1"


def ambient_of(data) -> float:  # type: ignore[no-untyped-def]
    return float(np.mean(data.temperature_c[:50]))


def inside_ocv(cell, data) -> bool:  # type: ignore[no-untyped-def]
    """True if coulomb-counted SOC stays where the OCV curve (and so the heat) exists."""
    soc = 1.0 + integrate_soc_change(data.time_s, data.current_a, cell.nominal_capacity_ah)
    return bool(soc.min() >= cell.ocv_curve.soc_min and soc.max() <= cell.ocv_curve.soc_max)


def heat_of(cell, data):  # type: ignore[no-untyped-def]
    return measured_heat_w(
        data.time_s,
        data.current_a,
        data.voltage_v,
        cell.ocv_curve,
        capacity_ah=cell.nominal_capacity_ah,
        initial_soc=1.0,
    )


def rmse(a, b) -> float:  # type: ignore[no-untyped-def]
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))


def evaluate_cycle(cell, thermal, data):  # type: ignore[no-untyped-def]
    ambient = ambient_of(data)
    measured = data.temperature_c
    from_measured = simulate_temperature(
        data.time_s,
        heat_of(cell, data),
        thermal,
        ambient_c=ambient,
        initial_temperature_c=float(measured[0]),
    )
    row = {
        "rise_k": float(measured.max() - ambient),
        "ambient_only_rmse_k": rmse(ambient, measured),
        "measured_heat_rmse_k": rmse(from_measured, measured),
        "measured_heat_peak_error_k": float(from_measured.max() - measured.max()),
    }
    coupled = None
    try:
        coupled = ElectroThermalModel(cell.model, thermal).simulate(
            data.time_s,
            data.current_a,
            1.0,
            ambient_c=ambient,
            initial_temperature_c=float(measured[0]),
            initial_hysteresis=1.0,
            on_limit="ignore",
        )
        row["coupled_rmse_k"] = rmse(coupled.temperature_c, measured)
        row["coupled_peak_error_k"] = float(coupled.temperature_c.max() - measured.max())
    except CellTwinError as error:
        row["coupled_failure"] = str(error)[:60]
    return row, (data.time_s, measured, from_measured, coupled)


def voltage_with_temperature(cell, tables, thermal, data):  # type: ignore[no-untyped-def]
    """Voltage RMSE [mV] of temperature-dependent parameters, three temperature inputs."""
    parameters = TemperatureDependentParameters(
        tables.temperatures_c,
        [p.with_values(capacity_ah=cell.nominal_capacity_ah) for p in tables.parameter_sets],
    )
    model = TheveninModel(parameters, cell.ocv_curve)
    ambient = ambient_of(data)
    common = {"initial_hysteresis": 1.0, "on_limit": "ignore"}
    row = {}
    for label, temperature in (("measured", data.temperature_c), ("ambient", ambient)):
        simulated = model.simulate(
            data.time_s, data.current_a, 1.0, temperature_c=temperature, **common
        )
        row[f"voltage_{label}_t_mv"] = 1e3 * rmse(simulated.terminal_voltage_v, data.voltage_v)
    try:
        coupled = ElectroThermalModel(model, thermal).simulate(
            data.time_s,
            data.current_a,
            1.0,
            ambient_c=ambient,
            initial_temperature_c=float(data.temperature_c[0]),
            **common,
        )
        row["voltage_coupled_t_mv"] = 1e3 * rmse(
            coupled.electrical.terminal_voltage_v, data.voltage_v
        )
    except CellTwinError as error:
        row["coupled_voltage_failure"] = str(error)[:60]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY / "examples" / "output" / "lg_hg2_thermal"
    )
    args = parser.parse_args()
    missing = [f for f in FOLDERS if not (args.data_root / f).is_dir()]
    if missing:
        sys.exit(f"Missing folders {missing} in {args.data_root}; see docs/datasets/lg_hg2.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)
    clock = time.time()

    banner("LG 18650HG2 thermal model (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")
    cells, cycles = build_models(args.data_root)

    # 1. calibration ---------------------------------------------------------------------
    banner(f"1. Heat capacity and thermal resistance from {CALIBRATION_CYCLE}")
    fits = {}
    calibration = []
    for folder in FOLDERS:
        data = cycles[folder][CALIBRATION_CYCLE]
        fit = fit_thermal(
            data.time_s,
            heat_of(cells[folder], data),
            data.temperature_c,
            ambient_c=ambient_of(data),
        )
        fits[folder] = fit
        calibration.append(
            {
                "folder": folder,
                "heat_capacity_j_per_k": fit.parameters.heat_capacity_j_per_k,
                "thermal_resistance_k_per_w": fit.parameters.thermal_resistance_k_per_w,
                "time_constant_min": fit.parameters.time_constant_s / 60,
                "rise_k": float(data.temperature_c.max() - ambient_of(data)),
                "rmse_k": fit.rmse_k,
                "warnings": len(fit.diagnostics.warnings),
            }
        )
    calibration = pd.DataFrame(calibration)
    calibration.to_csv(args.output_dir / "calibration.csv", index=False)
    print(calibration.round(3).to_string(index=False))

    # temperature-dependent electrical parameters from all six calibrations
    temperatures = [
        float(
            np.mean(
                trim_hppc(load_mcmaster_test(find_test(args.data_root / f, "HPPC"))).temperature_c
            )
        )
        for f in FOLDERS
    ]
    tables = TemperatureDependentParameters(
        temperatures,
        [
            cells[f].parameters.with_values(capacity_ah=cells["25degC"].nominal_capacity_ah)
            for f in FOLDERS
        ],
    )

    # 2-3. test cycles -------------------------------------------------------------------
    banner("2-3. Test cycles")
    rows = []
    example = None
    left_out = []
    for folder in FOLDERS:
        cell, thermal = cells[folder], fits[folder].parameters
        for name, data in cycles[folder].items():
            if name == CALIBRATION_CYCLE or (folder == "25degC" and name in EXCLUDED_AT_25C):
                continue
            if not inside_ocv(cell, data):
                left_out.append(f"{folder}/{name}")
                continue
            row, trace = evaluate_cycle(cell, thermal, data)
            row.update(voltage_with_temperature(cell, tables, thermal, data))
            # do the 25 degC thermal parameters carry over to other temperatures?
            transferred = simulate_temperature(
                data.time_s,
                heat_of(cell, data),
                fits["25degC"].parameters,
                ambient_c=ambient_of(data),
                initial_temperature_c=float(data.temperature_c[0]),
            )
            row["transferred_rmse_k"] = rmse(transferred, data.temperature_c)
            rows.append({"folder": folder, "cycle": name, **row})
            if folder == "n10degC" and name == "US06":
                example = trace
        print(f"  {folder:8s} done ({time.time() - clock:.0f} s)", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "test_cycles.csv", index=False)
    print(f"\n  left out, SOC outside the OCV curve: {', '.join(left_out) or 'none'}")
    print(f"  test cycles per folder: {results.groupby('folder', sort=False).size().to_dict()}")
    failures = [c for c in results.columns if c.endswith("failure")]
    for column in failures:
        print(results.dropna(subset=[column])[["folder", "cycle", column]].to_string(index=False))
    grouped = results.groupby("folder", sort=False)
    print("\n  Temperature RMSE [K] (medians over test cycles)")
    columns = [
        "rise_k",
        "ambient_only_rmse_k",
        "measured_heat_rmse_k",
        "transferred_rmse_k",
        "coupled_rmse_k",
    ]
    print(grouped[columns].median().round(3).to_string())
    print("\n  Peak temperature error [K], simulated minus measured (medians)")
    print(
        grouped[["measured_heat_peak_error_k", "coupled_peak_error_k"]]
        .median()
        .round(3)
        .to_string()
    )
    print("\n  Voltage RMSE [mV] with temperature-dependent parameters (medians)")
    columns = [c for c in results.columns if c.startswith("voltage_") and c.endswith("_mv")]
    print(grouped[columns].median().round(2).to_string())

    # figure -----------------------------------------------------------------------------
    with plot_style():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        blue, aqua = METHOD_COLORS["reference"], METHOD_COLORS["EKF"]
        orange = METHOD_COLORS["Coulomb counting"]
        ax = axes[0]
        if example is not None:
            t, measured, from_measured, coupled = example
            minutes = (t - t[0]) / 60.0
            ax.plot(minutes, measured, color=blue, label="measured")
            ax.plot(minutes, from_measured, color=aqua, label="from measured heat")
            if coupled is not None:
                ax.plot(minutes, coupled.temperature_c, color=orange, label="from current only")
            ax.set(xlabel="Time [min]", ylabel="Cell temperature [degC]")
            ax.set_title("-10 degC US06 (not used for calibration)", loc="left")
            ax.legend(loc="lower right")
        ax = axes[1]
        x = [LABELS[f] for f in FOLDERS]
        medians = grouped.median(numeric_only=True)
        for column, color, marker, text in (
            ("ambient_only_rmse_k", COLORS["muted"], "x", "assume ambient"),
            ("measured_heat_rmse_k", aqua, "o", "from measured heat"),
            ("coupled_rmse_k", orange, "s", "from current only"),
        ):
            ax.plot(x, medians[column], color=color, marker=marker, label=text)
        ax.set(xlabel="Temperature [degC]", ylabel="Median temperature RMSE [K]")
        ax.set_ylim(bottom=0)
        ax.set_title("Test cycles", loc="left")
        ax.legend()
        path = args.output_dir / "lg_hg2_thermal.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"\n  figure: {path}\n  total time {time.time() - clock:.0f} s")


if __name__ == "__main__":
    main()
