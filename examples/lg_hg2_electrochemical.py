"""PyBaMM single-particle models on the LG 18650HG2 dataset at 25 degC.

Needs the optional dependency: ``pip install 'celltwin[pybamm]'``.

**PyBaMM has no parameter set used here for this cell.** The ``Chen2020`` set describes
an LG M50 (5 Ah, 21700), which is adapted to the 3 Ah 18650:

1. electrode area scaled to the C/20 capacity;
2. electrode stoichiometry windows fitted to the C/20 pseudo-OCV;
3. a series resistance and kinetic and diffusivity factors fitted to the discharge part
   of the HPPC test.

The reference is the equivalent-circuit model of ``lg_hg2_state_estimation.py`` (1RC +
hysteresis + Butler-Volmer with R0 over SOC), calibrated on the same C/20 and HPPC
data. Which factors are fitted, and the 1 s current averaging, are fixed here in
advance; SPM against SPMe is judged on calibration error. The drive cycles are used
for testing only (as elsewhere, Mixed1-4 and the empty HWFET file are left out).

The current of the 10 Hz records is averaged over 1 s steps for the electrochemical
models (their solve time grows with the number of current changes); voltage is compared
at every measured sample, and the effect of the step is checked on one cycle. Both
model families start at SOC 1.

Run from the repository root (a few minutes)::

    python examples/lg_hg2_electrochemical.py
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
    CYCLES,
    DEFAULT_ROOT,
    EXCLUDED_AT_25C,
    REPOSITORY,
    SOC_BREAKPOINTS,
    STRUCTURE,
    banner,
    trim_hppc,
)

from celltwin import (
    DigitalTwin,
    ElectrochemicalModel,
    fit_electrochemical,
    fit_stoichiometry_window,
)
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning, DataValidationError
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style

FOLDER = "25degC"
CURRENT_STEP_S = 1.0
ESTIMATE = {
    "SPM": ("R_CONTACT", "DS_N", "DS_P", "J0_N"),
    "SPMe": ("R_CONTACT", "DS_N", "DS_P", "J0_N", "DE"),
}
LOW_SOC = 0.2
PLOT_CYCLE = "US06"
MODEL_COLORS = {
    "measured": SERIES_COLORS[0],
    "SPMe": SERIES_COLORS[1],
    "ECM": SERIES_COLORS[2],
    "SPM": SERIES_COLORS[6],
}


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error**2)))


def metrics(simulated, data, soc) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """Errors [mV] over the samples the model reached, overall and by SOC."""
    error = 1e3 * (simulated - data.voltage_v)
    reached = np.isfinite(error)
    high, low = reached & (soc > LOW_SOC), reached & (soc <= LOW_SOC)
    return {
        "rmse_mv": rmse(error[reached]),
        "max_abs_mv": float(np.max(np.abs(error[reached]))),
        "rmse_high_soc_mv": rmse(error[high]) if high.any() else np.nan,
        "rmse_low_soc_mv": rmse(error[low]) if low.any() else np.nan,
        "reached_share": float(reached.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "lg_hg2_electrochemical",
    )
    args = parser.parse_args()
    directory = args.data_root / FOLDER
    if not directory.is_dir():
        sys.exit(f"{directory} not found; see docs/datasets/lg_hg2.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)  # findings are reported explicitly
    clock = time.time()

    banner("LG 18650HG2 at 25 degC (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")
    c20 = load_mcmaster_test(find_test(directory, "C20DisCh"))
    ocv = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v)
    capacity = ocv.discharge_capacity_ah
    hppc = trim_hppc(load_mcmaster_test(find_test(directory, "HPPC")))
    temperature = float(np.mean(hppc.temperature_c))

    ecm = DigitalTwin(nominal_capacity_ah=capacity, name=FOLDER)
    ecm.set_ocv_curve(ocv.curve)
    ecm.fit(hppc, parameters=STRUCTURE, initial_soc=1.0, initial_hysteresis=1.0)
    ecm_fit = ecm.fit(
        hppc,
        model="thevenin_soc",
        soc_breakpoints=SOC_BREAKPOINTS,
        parameters=["R0"],
        initial_soc=1.0,
        initial_hysteresis=1.0,
    )
    print(f"  capacity {capacity:.3f} Ah; ECM calibration {1e3 * ecm_fit.metrics.rmse_v:.1f} mV")

    # 1. OCV balancing ------------------------------------------------------------------
    banner("1. Stoichiometry window fitted to the C/20 pseudo-OCV")
    unadapted = ElectrochemicalModel(capacity)
    z = np.linspace(0.0, 1.0, 101)
    inside = z[(z >= ocv.curve.soc_min) & (z <= ocv.curve.soc_max)]
    before = 1e3 * rmse(unadapted.ocv(inside) - ocv.curve(inside))
    window_fit = fit_stoichiometry_window(unadapted, ocv.curve)
    w, w0 = window_fit.window, unadapted.window
    print(
        f"  OCV RMSE {before:.1f} mV with the set's window, {1e3 * window_fit.rmse_v:.1f} fitted"
    )
    print(f"  set's window  x {w0.x0:.3f}-{w0.x100:.3f}, y {w0.y0:.3f}-{w0.y100:.3f}")
    print(f"  fitted window x {w.x0:.3f}-{w.x100:.3f}, y {w.y0:.3f}-{w.y100:.3f}")
    for message in window_fit.diagnostics.warnings:
        print(f"  warning: {message}")

    # 2. dynamic factors on HPPC ---------------------------------------------------------
    banner("2. Resistance and property factors fitted to HPPC (discharge part)")
    models, calibration_rows = {}, []
    for name, estimate in ESTIMATE.items():
        start = time.time()
        model = ElectrochemicalModel(capacity, model=name, window=w)
        fit = fit_electrochemical(
            model,
            hppc.time_s,
            hppc.current_a,
            hppc.voltage_v,
            initial_soc=1.0,
            temperature_c=temperature,
            current_step_s=CURRENT_STEP_S,
            estimate=estimate,
        )
        print(f"\n  {name} ({time.time() - start:.0f} s, completed: {fit.completed})")
        print(fit.summary())
        model.parameters = fit.parameters
        models[name] = model
        calibration_rows.append(
            {
                "model": name,
                "rmse_mv": 1e3 * fit.rmse_v,
                "completed": fit.completed,
                **{e.name: e.value for e in fit.estimates.values()},
            }
        )
    calibration_rows.append({"model": "ECM", "rmse_mv": 1e3 * ecm_fit.metrics.rmse_v})
    pd.DataFrame(calibration_rows).to_csv(args.output_dir / "calibration.csv", index=False)

    # 3. test cycles ----------------------------------------------------------------------
    banner("3. Test cycles")
    rows, traces = [], {}
    candidates = {"SPM": models["SPM"], "SPMe": models["SPMe"], "unadapted SPMe": unadapted}
    for cycle in CYCLES:
        if cycle in EXCLUDED_AT_25C:
            continue
        try:
            data = load_mcmaster_test(find_test(directory, cycle))
        except (FileNotFoundError, DataValidationError) as error:
            print(f"  {cycle}: left out ({type(error).__name__})")
            continue
        simulation = ecm.evaluate(
            data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore"
        ).simulation
        soc = simulation.soc
        voltages = {"ECM": simulation.terminal_voltage_v}
        solve_s, termination = {}, {}
        for label, model in candidates.items():
            start = time.time()
            result = model.simulate(
                data.time_s,
                data.current_a,
                1.0,
                temperature_c=float(np.mean(data.temperature_c)),
                current_step_s=CURRENT_STEP_S,
            )
            solve_s[label] = time.time() - start
            voltages[label] = result.terminal_voltage_v
            termination[label] = result.termination
        for label, voltage in voltages.items():
            # the equivalent circuit over exactly the samples this model reached
            same = np.where(np.isfinite(voltage), voltages["ECM"], np.nan)
            rows.append(
                {
                    "cycle": cycle,
                    "model": label,
                    **metrics(voltage, data, soc),
                    "ecm_same_samples_mv": metrics(same, data, soc)["rmse_mv"],
                    "solve_s": solve_s.get(label, np.nan),
                    "termination": termination.get(label, ""),
                }
            )
        if cycle == PLOT_CYCLE:
            traces = {"data": data, "voltages": voltages}
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "test_cycles.csv", index=False)
    print("\n  voltage RMSE [mV]")
    wide = table.pivot(index="cycle", columns="model", values="rmse_mv")
    print(wide.round(1).to_string())
    print("\n  share of each record reached before the solver stopped")
    print(table.pivot(index="cycle", columns="model", values="reached_share").round(3).to_string())
    stopped = table[(table.model != "ECM") & (table.reached_share < 1.0)]
    print("\n  why runs stopped")
    print(stopped.groupby(["model", "termination"]).size().to_string())
    print("\n  ECM RMSE [mV] over the samples each model reached")
    print(
        table.pivot(index="cycle", columns="model", values="ecm_same_samples_mv")
        .round(1)
        .to_string()
    )
    print("\n  medians over the cycles")
    print(table.groupby("model").median(numeric_only=True).round(3).T.to_string())

    # 4. effect of the current step --------------------------------------------------------
    banner(f"4. {PLOT_CYCLE}: effect of averaging the current (exact = every sample)")
    data = traces["data"]
    step_rows = []
    for name in ESTIMATE:
        reference = None
        for step in (None, 0.5, 1.0, 2.0, 5.0):
            start = time.time()
            voltage = (
                models[name]
                .simulate(
                    data.time_s,
                    data.current_a,
                    1.0,
                    temperature_c=float(np.mean(data.temperature_c)),
                    current_step_s=step,
                )
                .terminal_voltage_v
            )
            elapsed = time.time() - start
            reference = voltage if reference is None else reference
            difference = voltage - reference
            error = voltage - data.voltage_v
            step_rows.append(
                {
                    "model": name,
                    "step_s": "exact" if step is None else step,
                    "reached_share": float(np.isfinite(voltage).mean()),
                    "rmse_to_data_mv": 1e3 * rmse(error[np.isfinite(error)]),
                    "rmse_to_exact_mv": 1e3 * rmse(difference[np.isfinite(difference)]),
                    "solve_s": elapsed,
                }
            )
    steps = pd.DataFrame(step_rows)
    steps.to_csv(args.output_dir / "current_step.csv", index=False)
    print(steps.round(3).to_string(index=False))

    # figure --------------------------------------------------------------------------------
    with plot_style():
        figure, axes = plt.subplots(
            4, 1, figsize=(11, 11), height_ratios=(1.1, 1, 0.8, 1), layout="constrained"
        )
        top, middle, coverage, bottom = axes
        minutes = data.time_s / 60.0
        top.plot(minutes, data.voltage_v, color=MODEL_COLORS["measured"], lw=0.8, label="measured")
        for label in ("ECM", "SPM"):
            voltage = traces["voltages"][label]
            top.plot(minutes, voltage, color=MODEL_COLORS[label], lw=0.7, label=label)
            middle.plot(
                minutes,
                1e3 * (voltage - data.voltage_v),
                color=MODEL_COLORS[label],
                lw=0.7,
                label=label,
            )
        middle.axhline(0.0, color=COLORS["muted"], lw=0.8)
        top.set_ylabel("Voltage [V]")
        top.set_title(f"{PLOT_CYCLE} at 25 degC (not used for calibration)")
        middle.set_ylabel("Model - measured [mV]")
        middle.set_xlabel("Time [min]")
        top.legend(ncols=3)
        middle.legend(ncols=2)

        names = list(wide.index)
        position = np.arange(len(names))
        reached = table.pivot(index="cycle", columns="model", values="reached_share")
        for offset, label in zip((-0.2, 0.2), ("SPM", "SPMe"), strict=True):
            coverage.bar(
                position + offset,
                100.0 * reached.loc[names, label],
                width=0.36,
                color=MODEL_COLORS[label],
                label=label,
            )
        coverage.set_xticks(position, names)
        coverage.set_ylim(0.0, 135.0)
        coverage.set_yticks((0, 50, 100))
        coverage.set_ylabel("Record reached [%]")
        coverage.set_title("How far each electrochemical model got before it had to stop")
        coverage.legend(ncols=2, loc="upper left")

        same = table[table.model == "SPM"].set_index("cycle")
        for offset, label, column in (
            (-0.2, "SPM", "rmse_mv"),
            (0.2, "ECM", "ecm_same_samples_mv"),
        ):
            bottom.bar(
                position + offset,
                same.loc[names, column],
                width=0.36,
                color=MODEL_COLORS[label],
                label=label,
            )
        bottom.set_xticks(position, names)
        bottom.set_ylabel("Voltage RMSE [mV]")
        bottom.set_title("Error over the samples the SPM reached")
        bottom.legend(ncols=2, loc="upper left")
        path = args.output_dir / "lg_hg2_electrochemical.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
    print(f"\n  figure: {path}\n  total time {time.time() - clock:.0f} s")


if __name__ == "__main__":
    main()
