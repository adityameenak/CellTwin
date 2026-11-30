"""Temperature-dependent Thevenin parameters on the LG 18650HG2 dataset, -20 to 40 degC.

Workflow
--------
1. **Characterization per temperature**: pseudo-OCV and capacity from each C/20 test.
2. **Calibration per temperature**: the structure selected at 25 degC (1RC +
   hysteresis + R0 tabulated over SOC; see ``lg_hg2_validation.py``) is fitted to the
   *discharge part* of each HPPC test. At temperatures other than 25 degC the HPPC
   file ends with a warm-up and recharge at room temperature, which is trimmed off.
   The calibration temperature is the mean measured cell temperature.
3. **Arrhenius analysis** of the per-temperature parameters.
4. **Models compared on drive cycles not used for calibration**:

   - A: 25 degC parameters at every temperature (no temperature dependence);
   - B: the isothermal calibration at the test's own temperature;
   - C: all per-temperature calibrations, Arrhenius-interpolated and scheduled on the
     measured cell temperature (captures self-heating);
   - D: as C but without the test temperature's calibration (leave one temperature out);
   - E: one global Arrhenius fit to all six HPPC tests jointly;
   - F: as E but without the test temperature's HPPC test (leave one temperature out,
     with Arrhenius extrapolation at the extremes).

   B, C, E and F are repeated with a Butler-Volmer charge-transfer term (exchange
   current I0, using the measured cell temperature): B+BV, C+BV, E+BV, F+BV.
   B+BV, C+BV and E+BV are repeated with a concentration overpotential as well
   (limiting current ILIM, diffusion time constant TAUD): B+BV+CO, C+BV+CO, E+BV+CO.

   Every model uses the test temperature's C/20 OCV and capacity (characterization
   data), the initial SOC 1 and the initial hysteresis state +1, because every test
   starts after a full CC-CV charge. No model is selected using these results; they
   are a comparison on the same test cycles.

Test cycles: all valid drive cycles (UDDS, HWFET, LA92, US06, Mixed1-8) at each
temperature, except that at 25 degC the tuning cycles Mixed1-4 (used to choose the
model structure) and the empty HWFET file are excluded. Data problems are excluded
and listed: the 10 degC LA92 file fails validation (missing current values), Mixed3
is absent at 0 and 10 degC, and the 40 degC Mixed4-8 files are short runs at about
23 degC.

Run from the repository root (about 5 minutes; ``--skip-loto`` skips model F)::

    python examples/lg_hg2_temperature.py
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
from matplotlib.ticker import FuncFormatter, LogLocator

from celltwin import DigitalTwin, TemperatureDependentParameters
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.estimation import (
    CalibrationRecord,
    fit_arrhenius,
    fit_thevenin_arrhenius,
    pseudo_ocv_from_low_rate_test,
)
from celltwin.estimation.parameter_fitting import limiting_current_floor
from celltwin.exceptions import CellTwinWarning, DataValidationError
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style, plot_voltage_comparison

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPOSITORY / "datasets" / "external" / "kollmeyer_lg_hg2"
FOLDERS = ("n20degC", "n10degC", "0degC", "10degC", "25degC", "40degC")
SOC_BREAKPOINTS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
CYCLES = ("UDDS", "HWFET", "LA92", "US06", *(f"Mixed{k}" for k in range(1, 9)))
EXCLUDED_AT_25C = {"Mixed1", "Mixed2", "Mixed3", "Mixed4", "HWFET"}
GRID_C = np.linspace(-25.0, 45.0, 15)  # sampling grid; wider than the data for extrapolation
MODEL_LABELS = {
    "A": "A: 25 °C parameters everywhere",
    "B": "B: own-temperature calibration",
    "C": "C: per-temperature, scheduled",
    "D": "D: C without own temperature",
    "E": "E: global Arrhenius fit",
    "F": "F: E without own temperature",
    "B+BV": "B with Butler-Volmer",
    "C+BV": "C with Butler-Volmer",
    "E+BV": "E with Butler-Volmer",
    "F+BV": "F with Butler-Volmer",
    "B+BV+CO": "B with Butler-Volmer and concentration",
    "C+BV+CO": "C with Butler-Volmer and concentration",
    "E+BV+CO": "E with Butler-Volmer and concentration",
}
STRUCTURE = ["R0", "R1", "C1", "M", "GAMMA"]
STRUCTURE_BV = [*STRUCTURE, "I0"]
STRUCTURE_CO = [*STRUCTURE_BV, "ILIM", "TAUD"]


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def trim_hppc(data):  # type: ignore[no-untyped-def]
    """Keep the HPPC discharge part: stop when the cell leaves its calibration temperature
    by more than 3 degC or a charge starts after the point of maximum discharge."""
    t, i, temperature = data.time_s, data.current_a, data.temperature_c
    discharged = np.concatenate(([0.0], np.cumsum(i[:-1] * np.diff(t))))
    peak = int(np.argmax(discharged))
    reference = np.median(temperature[: peak + 1])
    after = np.arange(i.size) > peak
    leave = np.flatnonzero(after & ((np.abs(temperature - reference) > 3.0) | (i < -0.5)))
    end = int(leave[0]) if leave.size else i.size
    return data.slice_time(None, t[end - 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "lg_hg2_temperature",
    )
    parser.add_argument("--skip-loto", action="store_true", help="skip model F (slow)")
    args = parser.parse_args()
    missing = [f for f in FOLDERS if not (args.data_root / f).is_dir()]
    if missing:
        sys.exit(
            f"Missing temperature folders {missing} in {args.data_root}; see "
            "docs/datasets/lg_hg2.md."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)  # findings are reported explicitly

    banner("LG 18650HG2, six temperatures (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")

    # 1-2. characterization and per-temperature calibration -------------------------------
    banner("1-2. Characterization (C/20) and calibration (HPPC) per temperature")
    per: dict[str, dict] = {}
    for folder in FOLDERS:
        directory = args.data_root / folder
        c20 = load_mcmaster_test(find_test(directory, "C20DisCh"))
        ocv = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v)
        hppc = trim_hppc(load_mcmaster_test(find_test(directory, "HPPC")))
        calibration_temperature = float(np.mean(hppc.temperature_c))
        cell = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah)
        cell.set_ocv_curve(ocv.curve)
        cell.fit(hppc, parameters=STRUCTURE, initial_soc=1.0, initial_hysteresis=1.0)
        constant = cell.parameters
        fit = cell.fit(
            hppc,
            model="thevenin_soc",
            soc_breakpoints=SOC_BREAKPOINTS,
            parameters=["R0"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        cell_bv = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah)
        cell_bv.set_ocv_curve(ocv.curve)
        cell_bv.fit(hppc, parameters=STRUCTURE_BV, initial_soc=1.0, initial_hysteresis=1.0)
        fit_bv = cell_bv.fit(
            hppc,
            model="thevenin_soc",
            soc_breakpoints=SOC_BREAKPOINTS,
            parameters=["R0"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        cell_co = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah)
        cell_co.set_ocv_curve(ocv.curve)
        cell_co.fit(hppc, parameters=STRUCTURE_CO, initial_soc=1.0, initial_hysteresis=1.0)
        fit_co = cell_co.fit(
            hppc,
            model="thevenin_soc",
            soc_breakpoints=SOC_BREAKPOINTS,
            parameters=["R0"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        cycles, skipped = {}, []
        for name in CYCLES:
            if folder == "25degC" and name in EXCLUDED_AT_25C:
                continue
            try:
                data = load_mcmaster_test(find_test(directory, name))
            except FileNotFoundError:
                skipped.append(f"{name} (absent)")
                continue
            except DataValidationError:
                skipped.append(f"{name} (fails validation)")
                continue
            start_temperature = float(np.mean(data.temperature_c[:50]))
            if abs(start_temperature - calibration_temperature) > 6.0:
                skipped.append(f"{name} (starts at {start_temperature:.0f} degC)")
                continue
            cycles[name] = data
        per[folder] = {
            "ocv": ocv,
            "hppc": hppc,
            "temperature": calibration_temperature,
            "parameters": cell.parameters,
            "parameters_bv": cell_bv.parameters,
            "calibration_rmse_bv_mv": 1e3 * fit_bv.metrics.rmse_v,
            "parameters_co": cell_co.parameters,
            "calibration_rmse_co_mv": 1e3 * fit_co.metrics.rmse_v,
            "constant": constant,
            "calibration_rmse_mv": 1e3 * fit.metrics.rmse_v,
            "cycles": cycles,
        }
        print(
            f"  {folder:8s} cell {calibration_temperature:6.2f} degC | C/20 capacity "
            f"{ocv.discharge_capacity_ah:.3f} Ah | HPPC fit {1e3 * fit.metrics.rmse_v:5.1f} mV "
            f"(with BV {1e3 * fit_bv.metrics.rmse_v:5.1f} mV, I0 "
            f"{cell_bv.parameters.exchange_current_a:.3f} A; with BV and concentration "
            f"{1e3 * fit_co.metrics.rmse_v:5.1f} mV, ILIM "
            f"{cell_co.parameters.limiting_current_a:.2f} A (lower bound "
            f"{limiting_current_floor(hppc.current_a):.2f} A), TAUD "
            f"{cell_co.parameters.diffusion_time_s:.2f} s) | "
            f"{len(cycles)} test cycles" + (f" | skipped: {', '.join(skipped)}" if skipped else "")
        )

    temperatures = np.array([per[f]["temperature"] for f in FOLDERS])
    per_temperature = TemperatureDependentParameters(
        temperatures, [per[f]["parameters"] for f in FOLDERS]
    )
    per_temperature_bv = TemperatureDependentParameters(
        temperatures, [per[f]["parameters_bv"] for f in FOLDERS]
    )
    per_temperature_co = TemperatureDependentParameters(
        temperatures, [per[f]["parameters_co"] for f in FOLDERS]
    )
    capacities = {per[f]["temperature"]: per[f]["ocv"].discharge_capacity_ah for f in FOLDERS}

    # 3. Arrhenius analysis -------------------------------------------------------------------
    banner("3. Per-temperature parameters and Arrhenius fits")
    rows = []
    quantities = {
        "R0 (SOC 0.3-0.7) [mOhm]": [
            1e3 * np.mean(per[f]["parameters"].r0_ohm[4:9]) for f in FOLDERS
        ],
        "R1 [mOhm]": [1e3 * per[f]["constant"].r1_ohm for f in FOLDERS],
        "C1 [F]": [per[f]["constant"].c1_farad for f in FOLDERS],
        "tau1 [s]": [per[f]["constant"].tau1_s for f in FOLDERS],
        "M [mV]": [1e3 * per[f]["constant"].hysteresis_v for f in FOLDERS],
        "gamma [-]": [per[f]["constant"].hysteresis_rate for f in FOLDERS],
        "I0 (BV model) [A]": [per[f]["parameters_bv"].exchange_current_a for f in FOLDERS],
        "ILIM (BV + conc. model) [A]": [
            per[f]["parameters_co"].limiting_current_a for f in FOLDERS
        ],
        "TAUD (BV + conc. model) [s]": [per[f]["parameters_co"].diffusion_time_s for f in FOLDERS],
    }
    for label, values in quantities.items():
        arrhenius = fit_arrhenius(temperatures, values)
        rows.append(
            {
                "quantity": label,
                **dict(zip(FOLDERS, values, strict=True)),
                "Ea_kJ_per_mol": arrhenius.activation_energy_kj_per_mol,
                "R2": arrhenius.r_squared,
                "max_rel_residual": float(np.max(np.abs(arrhenius.relative_residuals))),
            }
        )
    parameter_table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(parameter_table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    parameter_table.to_csv(args.output_dir / "lg_hg2_temperature_parameters.csv", index=False)

    # global Arrhenius fit -------------------------------------------------------------------
    banner("3b. Global Arrhenius fit to all six HPPC tests")
    records = {
        f: CalibrationRecord(
            per[f]["hppc"], per[f]["ocv"].curve, per[f]["ocv"].discharge_capacity_ah, 1.0, 1.0, f
        )
        for f in FOLDERS
    }
    started = time.time()
    global_fit = fit_thevenin_arrhenius(
        list(records.values()),
        soc_breakpoints=SOC_BREAKPOINTS,
        initial_guess=per_temperature,
        temperature_grid_c=GRID_C,
        capacity_points=capacities,
    )
    print(
        f"  {time.time() - started:.0f} s, reference temperature "
        f"{global_fit.reference_temperature_c:.1f} degC"
    )
    print(
        "  activation energies [kJ/mol]: "
        + ", ".join(f"{k} {v:.1f}" for k, v in global_fit.activation_energies_kj_per_mol.items())
    )
    print(
        "  calibration RMSE per record [mV]: "
        + ", ".join(f"{k} {1e3 * m.rmse_v:.1f}" for k, m in global_fit.record_metrics.items())
    )

    started = time.time()
    global_fit_bv = fit_thevenin_arrhenius(
        list(records.values()),
        parameters=STRUCTURE_BV,
        soc_breakpoints=SOC_BREAKPOINTS,
        initial_guess=per_temperature_bv,
        temperature_grid_c=GRID_C,
        capacity_points=capacities,
    )
    print(
        f"  with Butler-Volmer: {time.time() - started:.0f} s, activation energies [kJ/mol]: "
        + ", ".join(
            f"{k} {v:.1f}" for k, v in global_fit_bv.activation_energies_kj_per_mol.items()
        )
    )
    print(
        "  calibration RMSE per record with BV [mV]: "
        + ", ".join(f"{k} {1e3 * m.rmse_v:.1f}" for k, m in global_fit_bv.record_metrics.items())
    )

    started = time.time()
    global_fit_co = fit_thevenin_arrhenius(
        list(records.values()),
        parameters=STRUCTURE_CO,
        soc_breakpoints=SOC_BREAKPOINTS,
        initial_guess=per_temperature_co,
        temperature_grid_c=GRID_C,
        capacity_points=capacities,
    )
    print(
        f"  with Butler-Volmer and concentration: {time.time() - started:.0f} s, activation "
        "energies [kJ/mol]: "
        + ", ".join(
            f"{k} {v:.1f}" for k, v in global_fit_co.activation_energies_kj_per_mol.items()
        )
    )
    print(
        "  reference values: "
        + ", ".join(
            f"{k} {e.value:.4g} {e.unit}"
            for k, e in global_fit_co.estimates.items()
            if k in ("I0", "ILIM", "TAUD")
        )
    )
    print(
        "  calibration RMSE per record with BV and concentration [mV]: "
        + ", ".join(f"{k} {1e3 * m.rmse_v:.1f}" for k, m in global_fit_co.record_metrics.items())
    )

    loto: dict[str, TemperatureDependentParameters] = {}
    loto_bv: dict[str, TemperatureDependentParameters] = {}
    if not args.skip_loto:
        for folder in FOLDERS:
            started = time.time()
            others = [records[f] for f in FOLDERS if f != folder]
            loto[folder] = fit_thevenin_arrhenius(
                others,
                soc_breakpoints=SOC_BREAKPOINTS,
                initial_guess=per_temperature.without(per[folder]["temperature"]),
                temperature_grid_c=GRID_C,
                capacity_points=capacities,
            ).parameters
            print(f"  leave-one-out fit without {folder}: {time.time() - started:.0f} s")
            started = time.time()
            loto_bv[folder] = fit_thevenin_arrhenius(
                others,
                parameters=STRUCTURE_BV,
                soc_breakpoints=SOC_BREAKPOINTS,
                initial_guess=per_temperature_bv.without(per[folder]["temperature"]),
                temperature_grid_c=GRID_C,
                capacity_points=capacities,
            ).parameters
            print(f"  leave-one-out fit with BV without {folder}: {time.time() - started:.0f} s")

    # 4. comparison on test cycles -------------------------------------------------------------
    banner("4. Prediction of drive cycles not used for calibration")

    def errors(parameters, folder: str) -> pd.DataFrame:  # type: ignore[no-untyped-def]
        twin = DigitalTwin(nominal_capacity_ah=per[folder]["ocv"].discharge_capacity_ah)
        twin.set_ocv_curve(per[folder]["ocv"].curve)
        twin.set_parameters(parameters=parameters)
        out = []
        for name, data in per[folder]["cycles"].items():
            ev = twin.evaluate(data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore")
            r, soc = ev.residuals_v, ev.simulation.soc
            finite = np.isfinite(r)
            high = finite & (soc >= 0.2)
            out.append(
                {
                    "cycle": name,
                    "rmse_mv": 1e3 * np.sqrt(np.mean(r[finite] ** 2)),
                    "rmse_soc_above_0.2_mv": 1e3 * np.sqrt(np.mean(r[high] ** 2))
                    if high.any()
                    else np.nan,
                }
            )
        return pd.DataFrame(out)

    results = []
    for folder in FOLDERS:
        models = {
            "A": per["25degC"]["parameters"].with_values(
                capacity_ah=per[folder]["ocv"].discharge_capacity_ah
            ),
            "B": per[folder]["parameters"],
            "C": per_temperature,
            "D": per_temperature.without(per[folder]["temperature"]),
            "E": global_fit.parameters,
            "B+BV": per[folder]["parameters_bv"],
            "C+BV": per_temperature_bv,
            "E+BV": global_fit_bv.parameters,
            "B+BV+CO": per[folder]["parameters_co"],
            "C+BV+CO": per_temperature_co,
            "E+BV+CO": global_fit_co.parameters,
        }
        if folder in loto:
            models["F"] = loto[folder]
            models["F+BV"] = loto_bv[folder]
        for key, parameters in models.items():
            table = errors(parameters, folder)
            table.insert(0, "model", key)
            table.insert(0, "temperature_c", per[folder]["temperature"])
            table.insert(0, "folder", folder)
            results.append(table)
    results_table = pd.concat(results, ignore_index=True)
    results_table.to_csv(args.output_dir / "lg_hg2_temperature_test_errors.csv", index=False)
    medians = results_table.groupby(["folder", "model"], sort=False)["rmse_mv"].median().unstack()
    medians = medians.loc[list(FOLDERS)]
    print("  median RMSE over test cycles [mV]:")
    print(medians.to_string(float_format=lambda v: f"{v:.1f}"))
    us06 = (
        results_table[results_table["cycle"] == "US06"]
        .pivot(index="folder", columns="model", values="rmse_mv")
        .loc[list(FOLDERS)]
    )
    print("  US06 RMSE [mV]:")
    print(us06.to_string(float_format=lambda v: f"{v:.1f}"))
    high = (
        results_table.groupby(["folder", "model"], sort=False)["rmse_soc_above_0.2_mv"]
        .median()
        .unstack()
        .loc[list(FOLDERS)]
    )
    print("  median RMSE above SOC 0.2 [mV]:")
    print(high.to_string(float_format=lambda v: f"{v:.1f}"))

    # figures ----------------------------------------------------------------------------------
    banner("Saving figures")
    saved = []
    with plot_style():
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
        inverse = 1000.0 / (temperatures + 273.15)
        for ax, (label, values) in zip(
            axes, [*list(quantities.items())[:2], list(quantities.items())[3]], strict=True
        ):
            arrhenius = fit_arrhenius(temperatures, values)
            line_t = np.linspace(temperatures.min(), temperatures.max(), 100)
            ax.plot(
                inverse,
                values,
                linestyle="none",
                marker="o",
                markersize=7,
                color=SERIES_COLORS[0],
                label="per-temperature fit",
            )
            ax.plot(
                1000.0 / (line_t + 273.15),
                arrhenius.predict(line_t),
                color=SERIES_COLORS[1],
                linestyle="--",
                label=f"Arrhenius, Ea {arrhenius.activation_energy_kj_per_mol:.0f} kJ/mol",
            )
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.set_xlabel("1000 / T [1/K]")
            ax.set_ylabel(label)
            ax.legend(loc="upper left", fontsize=7)
            for t, x, v in zip(temperatures, inverse, values, strict=True):
                ax.annotate(
                    f"{round(t):d}°",
                    (x, v),
                    xytext=(4, -10),
                    textcoords="offset points",
                    fontsize=7,
                    color=COLORS["muted"],
                )
        fig.suptitle("LG HG2: calibrated parameters versus temperature")
        saved.append((fig, "lg_hg2_temperature_arrhenius.png"))

        fig, (ax, ax_bv, ax_co) = plt.subplots(1, 3, figsize=(16.0, 4.4), sharey=True)
        markers = {"A": "o", "B": "s", "C": "^", "D": "v", "E": "D", "F": "P"}
        color_of = {key: SERIES_COLORS[k] for k, key in enumerate(markers)}
        styles = {"D": "--", "F": "--"}
        for key in markers:
            if key not in medians.columns:
                continue
            ax.plot(
                temperatures,
                medians[key],
                marker=markers[key],
                markersize=6,
                linestyle=styles.get(key, "-"),
                color=color_of[key],
                label=MODEL_LABELS[key],
            )
        for key in ("B", "C", "E", "F"):
            if f"{key}+BV" not in medians.columns:
                continue
            ax_bv.plot(
                temperatures,
                medians[key],
                marker=markers[key],
                markersize=5,
                linestyle=":",
                color=color_of[key],
                alpha=0.8,
                label=f"{key} without BV",
            )
            ax_bv.plot(
                temperatures,
                medians[f"{key}+BV"],
                marker=markers[key],
                markersize=6,
                linestyle="-",
                color=color_of[key],
                label=f"{key} with BV",
            )
        for key in ("B", "C", "E"):
            if f"{key}+BV+CO" not in medians.columns:
                continue
            ax_co.plot(
                temperatures,
                medians[f"{key}+BV"],
                marker=markers[key],
                markersize=5,
                linestyle=":",
                color=color_of[key],
                alpha=0.8,
                label=f"{key} with BV",
            )
            ax_co.plot(
                temperatures,
                medians[f"{key}+BV+CO"],
                marker=markers[key],
                markersize=6,
                linestyle="-",
                color=color_of[key],
                label=f"{key} with BV + concentration",
            )
        for axis in (ax, ax_bv, ax_co):
            axis.set_yscale("log")
            axis.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            axis.set_xlabel("Cell temperature during calibration [°C]")
        ax.set_ylabel("Median voltage RMSE, test cycles [mV]")
        ax.set_title("Temperature handling (no BV term)")
        ax_bv.set_title("Effect of the Butler-Volmer term")
        ax.legend(loc="upper right", fontsize=7.5)
        ax_bv.legend(loc="upper right", fontsize=7.5, ncol=2)
        ax_co.set_title("Adding a concentration overpotential")
        ax_co.legend(loc="upper right", fontsize=7.5)
        fig.suptitle("LG HG2: prediction error versus temperature")
        saved.append((fig, "lg_hg2_temperature_rmse.png"))

        twin = DigitalTwin(nominal_capacity_ah=per["n20degC"]["ocv"].discharge_capacity_ah)
        twin.set_ocv_curve(per["n20degC"]["ocv"].curve)
        twin.set_parameters(parameters=per_temperature)
        ev = twin.evaluate(
            per["n20degC"]["cycles"]["US06"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
            on_limit="ignore",
        )
        saved.append(
            (
                plot_voltage_comparison(
                    ev.simulation.time_s,
                    ev.measured_voltage_v,
                    ev.simulation.terminal_voltage_v,
                    title="LG HG2 US06 at -20 °C: model C (scheduled on measured temperature)",
                ),
                "lg_hg2_temperature_us06_n20.png",
            )
        )
    for fig, name in saved:
        path = args.output_dir / name
        fig.savefig(path)
        print(f"  {path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path}")
    plt.close("all")


if __name__ == "__main__":
    main()
