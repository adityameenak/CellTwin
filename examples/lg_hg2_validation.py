"""Experimental validation of Thevenin models on the LG 18650HG2 dataset, 25 degC.

Workflow
--------
1. **OCV**: pseudo-OCV from the C/20 discharge and charge test (branch average).
   The C/20 discharge capacity defines the SOC scale and is used as model capacity.
   The curve is checked against relaxed (>30 min) rest voltages in the HPPC test.
2. **Calibration**: R0, R1 and C1 fitted to the full HPPC pulse test (100 % to ~0 %
   SOC). The cell is fully charged (CC-CV) before every test, so the initial SOC is 1.
3. **Validation**: prediction of 11 drive cycles not used for fitting (UDDS, LA92,
   US06, Mixed1-8), each starting from full charge. The HWFET file at 25 degC holds no
   drive cycle (zero current only) and is skipped.
4. **Model structure**: candidate models (SOC-dependent tables, one-state hysteresis, a
   second RC branch, a Butler-Volmer charge-transfer term, a concentration
   overpotential) are fitted on the same HPPC test. One candidate is *selected* on
   four tuning cycles (Mixed1-4) and *reported* on the remaining seven test cycles, so
   the data used to choose the model never measure its accuracy. Every test starts
   after a full CC-CV charge, so the initial hysteresis state is +1.
5. **Diagnostic**: a 2RC model calibrated on a drive cycle instead of HPPC, to show
   what the extra flexibility is used for.

Errors are reported over the whole record and in SOC bands, because a constant-
parameter 1RC model is expected to degrade at low SOC and high current.

Data
----
Download the 25 degC folder of the LG 18650HG2 dataset (Mendeley Data, CC BY 4.0) as
described in ``docs/datasets/lg_hg2.md``. Citation: Kollmeyer, P., Naguib, M., Skells, M.
(2020). "LG 18650HG2 Li-ion Battery Data", Mendeley Data, V2, doi:
10.17632/b5mj79w5w9.2.

Run from the repository root::

    python examples/lg_hg2_validation.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celltwin import DigitalTwin
from celltwin.data.adapters import LG_HG2_CITATION, find_test, load_mcmaster_test
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style, plot_voltage_comparison

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPOSITORY / "datasets" / "external" / "kollmeyer_lg_hg2" / "25degC"
VALIDATION_TESTS = ("UDDS", "LA92", "US06", *(f"Mixed{k}" for k in range(1, 9)))
SOC_BANDS = ((0.8, 1.0), (0.5, 0.8), (0.2, 0.5), (0.0, 0.2))
RELAXED_REST_S = 1800.0
TUNING_TESTS = ("Mixed1", "Mixed2", "Mixed3", "Mixed4")
TEST_TESTS = ("UDDS", "LA92", "US06", "Mixed5", "Mixed6", "Mixed7", "Mixed8")
SOC_BREAKPOINTS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
RC1 = ("R0", "R1", "C1")
RC2 = (*RC1, "R2", "C2")
HYSTERESIS = ("M", "GAMMA")
BASELINE = "1RC (baseline)"
CANDIDATES = (
    # label, constant-fit symbols, tabulated symbols (None = constant), smoothing [V]
    ("1RC, R0 table", RC1, ("R0",), 0.0),
    ("1RC, R0/R1/C1 tables", RC1, RC1, 0.0),
    ("1RC, R0/R1/C1 tables, s=3 mV", RC1, RC1, 0.003),
    ("1RC, R0/R1/C1 tables, s=10 mV", RC1, RC1, 0.01),
    ("1RC + hysteresis", (*RC1, *HYSTERESIS), None, 0.0),
    ("1RC + hysteresis, R0 table", (*RC1, *HYSTERESIS), ("R0",), 0.0),
    ("2RC", RC2, None, 0.0),
    ("2RC + hysteresis", (*RC2, *HYSTERESIS), None, 0.0),
    ("1RC + hysteresis + I0", (*RC1, *HYSTERESIS, "I0"), None, 0.0),
    ("1RC + hysteresis + I0, R0 table", (*RC1, *HYSTERESIS, "I0"), ("R0",), 0.0),
    ("1RC + hysteresis + I0 + conc.", (*RC1, *HYSTERESIS, "I0", "ILIM", "TAUD"), None, 0.0),
    (
        "1RC + hysteresis + I0 + conc., R0 table",
        (*RC1, *HYSTERESIS, "I0", "ILIM", "TAUD"),
        ("R0",),
        0.0,
    ),
)
INITIAL_HYSTERESIS = 1.0  # every test starts after a full CC-CV charge


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def banded_rmse_mv(soc: np.ndarray, residual: np.ndarray) -> dict[str, float]:
    """RMSE [mV] of finite residuals within each SOC band (upper edge inclusive at 1)."""
    out = {}
    for low, high in SOC_BANDS:
        mask = (
            np.isfinite(residual) & (soc >= low) & ((soc < high) | (high == 1.0) & (soc <= high))
        )
        out[f"rmse_soc_{low:.1f}_{high:.1f}_mv"] = (
            float(1e3 * np.sqrt(np.mean(residual[mask] ** 2))) if mask.any() else np.nan
        )
    return out


def split_rmse_mv(soc: np.ndarray, residual: np.ndarray) -> tuple[float, float, float]:
    """RMSE [mV] over the whole record, above SOC 0.2, and below SOC 0.2."""
    finite = np.isfinite(residual)
    low = soc < 0.2

    def rmse(mask: np.ndarray) -> float:
        return float(1e3 * np.sqrt(np.mean(residual[mask] ** 2))) if mask.any() else np.nan

    return rmse(finite), rmse(finite & ~low), rmse(finite & low)


def describe(parameters: object) -> str:
    """Compact description of constant parameters (tables are summarized as such)."""
    if np.ndim(parameters.tau1_s) > 0:  # type: ignore[attr-defined]
        text = "SOC tables"
    else:
        text = (
            f"R0 {1e3 * parameters.r0_ohm:.1f} mOhm, R1 {1e3 * parameters.r1_ohm:.1f} mOhm, "  # type: ignore[attr-defined]
            f"tau1 {parameters.tau1_s:.0f} s"  # type: ignore[attr-defined]
        )
        if parameters.tau2_s is not None:  # type: ignore[attr-defined]
            text += f"; R2 {1e3 * parameters.r2_ohm:.1f} mOhm, tau2 {parameters.tau2_s:.0f} s"  # type: ignore[attr-defined]
    if parameters.has_hysteresis:  # type: ignore[attr-defined]
        text += (
            f"; M {1e3 * parameters.hysteresis_v:.1f} mV, "  # type: ignore[attr-defined]
            f"gamma {parameters.hysteresis_rate:.1f}"  # type: ignore[attr-defined]
        )
    if parameters.has_charge_transfer:  # type: ignore[attr-defined]
        text += f"; I0 {parameters.exchange_current_a:.2f} A"  # type: ignore[attr-defined]
    if parameters.has_concentration:  # type: ignore[attr-defined]
        text += (
            f"; ILIM {parameters.limiting_current_a:.2f} A, "  # type: ignore[attr-defined]
            f"TAUD {parameters.diffusion_time_s:.2f} s"  # type: ignore[attr-defined]
        )
    return text


def relaxed_rest_points(data, capacity_ah: float) -> tuple[np.ndarray, np.ndarray]:
    """SOC (Coulomb counted from SOC 1) and voltage at the end of rests > 30 min."""
    t, i, v = data.time_s, data.current_a, data.voltage_v
    soc = 1.0 - np.concatenate(([0.0], np.cumsum(i[:-1] * np.diff(t)))) / 3600.0 / capacity_ah
    rest = np.abs(i) < 1e-3
    edges = np.diff(np.concatenate(([0], rest.astype(int), [0])))
    points = [
        (soc[end - 1], v[end - 1])
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
        if t[end - 1] - t[start] > RELAXED_REST_S and 0.0 <= soc[end - 1] <= 1.0
    ]
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY / "examples" / "output" / "lg_hg2"
    )
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        sys.exit(f"Data not found in {args.data_dir}. See docs/datasets/lg_hg2.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)  # findings are reported explicitly below

    banner("LG 18650HG2, 25 degC (experimental data, CC BY 4.0)")
    print(f"  citation: {LG_HG2_CITATION}")

    # 1. OCV ------------------------------------------------------------------------
    banner("1. Pseudo-OCV from the C/20 test")
    c20 = load_mcmaster_test(find_test(args.data_dir, "C20DisCh"))
    ocv = pseudo_ocv_from_low_rate_test(
        c20.time_s, c20.current_a, c20.voltage_v, name="LG HG2 25 degC pseudo-OCV (C/20 average)"
    )
    capacity = ocv.discharge_capacity_ah
    print(
        f"  C/20 discharge {capacity:.4f} Ah, charge {ocv.charge_capacity_ah:.4f} Ah "
        f"(ratio {ocv.charge_discharge_ratio:.4f})"
    )
    for s in (0.05, 0.1, 0.2, 0.5, 0.8, 0.95):
        k = round(s * (ocv.soc.size - 1))
        print(
            f"  SOC {s:4.2f}: OCV {float(ocv.curve(s)):.4f} V, charge-discharge gap "
            f"{1e3 * ocv.branch_gap_v[k]:5.1f} mV"
        )
    hppc = load_mcmaster_test(find_test(args.data_dir, "HPPC"))
    rest_soc, rest_v = relaxed_rest_points(hppc, capacity)
    deviation_mv = 1e3 * (rest_v - ocv.curve(rest_soc))
    print(
        f"  relaxed HPPC rest voltages minus OCV ({rest_soc.size} rests > 30 min, after "
        f"discharge steps): median {np.median(deviation_mv):+.1f} mV, range "
        f"{deviation_mv.min():+.1f} to {deviation_mv.max():+.1f} mV"
    )

    # 2. calibration ----------------------------------------------------------------
    banner("2. Calibration on the HPPC test (initial SOC = 1 after full CC-CV charge)")
    print(f"  {hppc.metadata['processing']}")
    cell = DigitalTwin(
        nominal_capacity_ah=capacity, chemistry="NMC (LG 18650HG2)", name="LG HG2 #25degC"
    )
    cell.set_ocv_curve(ocv.curve)
    fit = cell.fit(hppc, parameters=["R0", "R1", "C1"], initial_soc=1.0)
    print(fit.summary())
    hppc_bands = banded_rmse_mv(fit.simulation.soc, fit.residuals_v)
    print(
        "  HPPC residual RMSE by SOC band:",
        ", ".join(
            f"{k.split('_soc_')[1][:-3].replace('_', '-')}: {v:.1f} mV"
            for k, v in hppc_bands.items()
        ),
    )

    # 3. validation -----------------------------------------------------------------
    banner("3. Prediction of drive cycles not used for calibration")
    rows, evaluations, cycle_data = [], {}, {}
    for test in VALIDATION_TESTS:
        data = load_mcmaster_test(find_test(args.data_dir, test))
        cycle_data[test] = data
        evaluation = cell.evaluate(data, initial_soc=1.0, on_limit="ignore")
        evaluations[test] = evaluation
        temperature = data.temperature_c
        rows.append(
            {
                "test": test,
                "duration_h": data.duration_s / 3600.0,
                "max_discharge_a": float(np.max(data.current_a)),
                "max_charge_a": float(-np.min(data.current_a)),
                "rmse_mv": 1e3 * evaluation.metrics.rmse_v,
                "mae_mv": 1e3 * evaluation.metrics.mae_v,
                "max_abs_error_mv": 1e3 * evaluation.metrics.max_abs_error_v,
                "bias_mv": 1e3 * evaluation.metrics.mean_error_v,
                **banded_rmse_mv(evaluation.simulation.soc, evaluation.residuals_v),
                "excluded_samples": evaluation.metrics.n_excluded,
                "final_soc": float(evaluation.simulation.soc[-1]),
                "temperature_rise_c": float(np.nanmax(temperature) - temperature[0]),
            }
        )
    table = pd.DataFrame(rows)
    columns = [
        "test",
        "rmse_mv",
        "mae_mv",
        "max_abs_error_mv",
        "bias_mv",
        "rmse_soc_0.8_1.0_mv",
        "rmse_soc_0.5_0.8_mv",
        "rmse_soc_0.2_0.5_mv",
        "rmse_soc_0.0_0.2_mv",
        "max_discharge_a",
        "temperature_rise_c",
        "excluded_samples",
    ]
    print(table[columns].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("  excluded samples: SOC fractionally above 1 during initial regenerative charging;")
    print("  the OCV is undefined there and is not extrapolated.")
    summary = table[[c for c in columns if c.startswith("rmse")]].median()
    print("  median over cycles: " + ", ".join(f"{k}: {v:.1f} mV" for k, v in summary.items()))
    table.to_csv(args.output_dir / "lg_hg2_25degC_validation_metrics.csv", index=False)

    # 4. model structure -----------------------------------------------------------------
    banner("4. Model structure: select on tuning cycles, report on test cycles")
    print(f"  SOC breakpoints for tables: {SOC_BREAKPOINTS.tolist()}")
    print(f"  tuning (selection only): {', '.join(TUNING_TESTS)}")
    print(f"  test (reported): {', '.join(TEST_TESTS)}")
    candidates: dict[str, tuple[DigitalTwin, object]] = {BASELINE: (cell, fit)}
    for label, constant_symbols, table_symbols, smoothing in CANDIDATES:
        candidate = DigitalTwin(nominal_capacity_ah=capacity, chemistry="NMC (LG 18650HG2)")
        candidate.set_ocv_curve(ocv.curve)
        candidate_fit = candidate.fit(
            hppc,
            parameters=list(constant_symbols),
            initial_soc=1.0,
            initial_hysteresis=INITIAL_HYSTERESIS,
        )
        if table_symbols is not None:
            candidate_fit = candidate.fit(  # warm start from the constant fit above
                hppc,
                model="thevenin_soc",
                soc_breakpoints=SOC_BREAKPOINTS,
                parameters=list(table_symbols),
                smoothing_v=smoothing,
                initial_soc=1.0,
                initial_hysteresis=INITIAL_HYSTERESIS,
            )
        candidates[label] = (candidate, candidate_fit)

    def cycle_errors(twin: DigitalTwin, tests: tuple[str, ...]) -> pd.DataFrame:
        records = []
        for test in tests:
            ev = twin.evaluate(
                cycle_data[test],
                initial_soc=1.0,
                initial_hysteresis=INITIAL_HYSTERESIS,
                on_limit="ignore",
            )
            whole, high, low = split_rmse_mv(ev.simulation.soc, ev.residuals_v)
            records.append(
                {
                    "test": test,
                    "rmse_mv": whole,
                    "rmse_soc_above_0.2_mv": high,
                    "rmse_soc_below_0.2_mv": low,
                }
            )
        return pd.DataFrame(records)

    selection = []
    for label, (twin, candidate_fit) in candidates.items():
        tuning = cycle_errors(twin, TUNING_TESTS)
        selection.append(
            {
                "candidate": label,
                "hppc_rmse_mv": 1e3 * candidate_fit.metrics.rmse_v,
                "warnings": len(candidate_fit.diagnostics.warnings),
                "tuning_median_rmse_mv": tuning["rmse_mv"].median(),
                "tuning_above_0.2_mv": tuning["rmse_soc_above_0.2_mv"].median(),
                "tuning_below_0.2_mv": tuning["rmse_soc_below_0.2_mv"].median(),
                "parameters": describe(twin.parameters),
            }
        )
    selection_table = pd.DataFrame(selection)
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(selection_table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    others = selection_table[selection_table["candidate"] != BASELINE]
    selected = str(others.loc[others["tuning_median_rmse_mv"].idxmin(), "candidate"])
    print(f"  selected on tuning cycles: {selected}")

    comparison = []
    for label in (BASELINE, selected):
        errors = cycle_errors(candidates[label][0], TEST_TESTS)
        errors.insert(0, "model", label)
        comparison.append(errors)
    comparison_table = pd.concat(comparison, ignore_index=True)
    medians = comparison_table.groupby("model", sort=False)[
        ["rmse_mv", "rmse_soc_above_0.2_mv", "rmse_soc_below_0.2_mv"]
    ].median()
    print("  test-cycle RMSE [mV]:")
    print(
        comparison_table.pivot(index="test", columns="model", values="rmse_mv")
        .loc[list(TEST_TESTS), [BASELINE, selected]]
        .to_string(float_format=lambda v: f"{v:.1f}")
    )
    print("  test-cycle medians [mV]:")
    print(medians.to_string(float_format=lambda v: f"{v:.1f}"))
    print("  for information only (not used for selection): test-cycle medians [mV]")
    for label, (twin, _) in candidates.items():
        info = cycle_errors(twin, TEST_TESTS)
        print(
            f"    {label:<32} whole {info['rmse_mv'].median():5.1f}, "
            f"above 0.2 {info['rmse_soc_above_0.2_mv'].median():5.1f}, "
            f"below 0.2 {info['rmse_soc_below_0.2_mv'].median():5.1f}"
        )
    selected_twin, selected_fit = candidates[selected]
    print(f"  selected model ({selected}):")
    print("\n".join("  " + line for line in selected_fit.summary().splitlines()))
    selection_table.to_csv(args.output_dir / "lg_hg2_25degC_model_selection.csv", index=False)
    comparison_table.to_csv(args.output_dir / "lg_hg2_25degC_test_comparison.csv", index=False)

    # 5. diagnostic --------------------------------------------------------------------------
    banner("5. Diagnostic: 2RC calibrated on a drive cycle (Mixed1) instead of HPPC")
    diagnostic = DigitalTwin(nominal_capacity_ah=capacity)
    diagnostic.set_ocv_curve(ocv.curve)
    diagnostic_fit = diagnostic.fit(cycle_data["Mixed1"], parameters=list(RC2), initial_soc=1.0)
    diagnostic_errors = cycle_errors(diagnostic, TEST_TESTS)
    at_bound = [e.name for e in diagnostic_fit.estimates.values() if e.at_bound]
    print(f"  parameters: {describe(diagnostic.parameters)}")
    us06_rmse = float(diagnostic_errors.set_index("test").loc["US06", "rmse_mv"])
    print(
        f"  test-cycle median RMSE {diagnostic_errors['rmse_mv'].median():.1f} mV, "
        f"US06 {us06_rmse:.1f} mV"
    )
    print(f"  estimates on a bound: {at_bound or 'none'}")
    single = DigitalTwin(nominal_capacity_ah=capacity)
    single.set_ocv_curve(ocv.curve)
    single.fit(cycle_data["Mixed1"], parameters=list(RC1), initial_soc=1.0)
    print(f"  1RC calibrated on the same cycle: {describe(single.parameters)}")
    print("  A second RC branch with a time constant of many hours behaves like a series")
    print("  capacitor, i.e. a voltage term proportional to charge throughput. It corrects")
    print("  the OCV slope or capacity for drive-cycle use rather than describing relaxation,")
    print("  so this calibration is not a physically meaningful model and is not selected.")

    # figures ----------------------------------------------------------------------
    banner("Saving figures")
    saved = []
    with plot_style():
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(
            ocv.soc,
            ocv.discharge_voltage_v,
            color=SERIES_COLORS[0],
            linewidth=1.2,
            label="C/20 discharge",
        )
        ax.plot(
            ocv.soc,
            ocv.charge_voltage_v,
            color=SERIES_COLORS[1],
            linewidth=1.2,
            label="C/20 charge",
        )
        ax.plot(
            ocv.soc,
            ocv.curve(ocv.soc),
            color=COLORS["ink"],
            linestyle="--",
            linewidth=1.4,
            label="Pseudo-OCV (average)",
        )
        ax.plot(
            rest_soc,
            rest_v,
            linestyle="none",
            marker="o",
            markersize=6,
            color=SERIES_COLORS[2],
            markeredgecolor="white",
            label="Relaxed HPPC rest",
        )
        ax.set_xlabel("State of charge [-]")
        ax.set_ylabel("Voltage [V]")
        ax.set_title("LG 18650HG2, 25 °C: open-circuit voltage")
        ax.legend(loc="lower right")
        saved.append((fig, "lg_hg2_ocv.png"))

        sim = fit.simulation
        saved.append(
            (
                plot_voltage_comparison(
                    sim.time_s,
                    fit.measured_voltage_v,
                    sim.terminal_voltage_v,
                    title="LG HG2 25 °C calibration: HPPC test, measured vs fitted",
                ),
                "lg_hg2_hppc_fit.png",
            )
        )
        window = (sim.soc < 0.62) & (sim.soc > 0.50)
        start = sim.time_s[window][0]
        zoom = window & (sim.time_s < start + 1500)
        saved.append(
            (
                plot_voltage_comparison(
                    sim.time_s[zoom] - sim.time_s[zoom][0],
                    fit.measured_voltage_v[zoom],
                    sim.terminal_voltage_v[zoom],
                    time_unit="s",
                    title="HPPC pulse set near 55 % SOC: measured vs fitted",
                ),
                "lg_hg2_hppc_pulses.png",
            )
        )
        for test in ("UDDS", "US06"):
            ev = evaluations[test]
            saved.append(
                (
                    plot_voltage_comparison(
                        ev.simulation.time_s,
                        ev.measured_voltage_v,
                        ev.simulation.terminal_voltage_v,
                        title=f"LG HG2 25 °C validation: {test}, measured vs predicted",
                    ),
                    f"lg_hg2_{test.lower()}_prediction.png",
                )
            )

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        x = np.arange(len(table))
        ax.bar(
            x - 0.2,
            table["rmse_mv"],
            width=0.38,
            color=SERIES_COLORS[0],
            label="Whole cycle (SOC 1 → ~0.07)",
        )
        ax.bar(
            x + 0.2,
            table["rmse_soc_0.2_0.5_mv"],
            width=0.38,
            color=SERIES_COLORS[1],
            label="SOC 0.2-0.5 only",
        )
        for xi, value in zip(x, table["rmse_mv"], strict=True):
            ax.text(
                xi - 0.2,
                value + 0.5,
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=COLORS["ink"],
            )
        ax.set_xticks(x, table["test"], rotation=0, fontsize=8)
        ax.set_ylabel("Voltage RMSE [mV]")
        ax.set_title("LG HG2 25 °C: prediction error on drive cycles not used for fitting")
        ax.set_ylim(0, 1.3 * float(table["rmse_mv"].max()))
        ax.legend(loc="upper center", ncols=2)
        ax.grid(axis="x", visible=False)
        saved.append((fig, "lg_hg2_validation_rmse.png"))

        full = candidates["1RC, R0/R1/C1 tables"][0].parameters
        fig, (ax_r0, ax_tau) = plt.subplots(1, 2, figsize=(9.0, 3.6))
        ax_r0.axhline(
            1e3 * fit.parameters.r0_ohm, color=COLORS["muted"], linestyle=":", label="Constant fit"
        )
        ax_r0.plot(
            SOC_BREAKPOINTS,
            1e3 * candidates["1RC, R0 table"][0].parameters.r0_ohm,
            color=SERIES_COLORS[0],
            marker="o",
            markersize=6,
            label="R0 table",
        )
        ax_r0.plot(
            SOC_BREAKPOINTS,
            1e3 * full.r0_ohm,
            color=SERIES_COLORS[1],
            marker="s",
            markersize=6,
            linestyle="--",
            label="R0/R1/C1 tables",
        )
        ax_r0.set_xlabel("State of charge [-]")
        ax_r0.set_ylabel("R0 [mΩ]")
        ax_r0.set_title("Ohmic resistance")
        ax_r0.legend(loc="upper right")
        ax_tau.axhline(
            fit.parameters.tau1_s, color=COLORS["muted"], linestyle=":", label="Constant fit"
        )
        ax_tau.plot(
            SOC_BREAKPOINTS,
            full.tau1_s,
            color=SERIES_COLORS[1],
            marker="s",
            markersize=6,
            linestyle="--",
            label="R0/R1/C1 tables",
        )
        ax_tau.set_yscale("log")
        ax_tau.set_xlabel("State of charge [-]")
        ax_tau.set_ylabel("τ1 = R1·C1 [s]")
        ax_tau.set_title("RC time constant (unconstrained tables)")
        ax_tau.legend(loc="upper right")
        fig.suptitle("LG HG2 25 °C: 1RC parameters tabulated over SOC (fitted on HPPC)")
        saved.append((fig, "lg_hg2_soc_parameters.png"))

        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        pivot = comparison_table.pivot(index="test", columns="model", values="rmse_mv").loc[
            list(TEST_TESTS)
        ]
        x = np.arange(len(pivot))
        for k, (label, offset) in enumerate(((BASELINE, -0.2), (selected, 0.2))):
            ax.bar(x + offset, pivot[label], width=0.38, color=SERIES_COLORS[k], label=label)
        ax.set_xticks(x, pivot.index, fontsize=8)
        ax.set_ylabel("Voltage RMSE [mV]")
        ax.set_ylim(0, 1.3 * float(pivot.to_numpy().max()))
        ax.set_title("LG HG2 25 °C test cycles: baseline vs selected model")
        ax.legend(loc="upper center", ncols=2)
        ax.grid(axis="x", visible=False)
        saved.append((fig, "lg_hg2_model_comparison.png"))

        us06 = selected_twin.evaluate(
            cycle_data["US06"],
            initial_soc=1.0,
            initial_hysteresis=INITIAL_HYSTERESIS,
            on_limit="ignore",
        )
        saved.append(
            (
                plot_voltage_comparison(
                    us06.simulation.time_s,
                    us06.measured_voltage_v,
                    us06.simulation.terminal_voltage_v,
                    title=f"LG HG2 25 °C validation: US06, {selected}",
                ),
                "lg_hg2_us06_selected_prediction.png",
            )
        )
    for fig, name in saved:
        path = args.output_dir / name
        fig.savefig(path)
        print(f"  {path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path}")
    plt.close("all")


if __name__ == "__main__":
    main()
