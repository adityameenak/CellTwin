"""Experimental validation of the Thevenin (1RC) model on the LG 18650HG2 dataset, 25 degC.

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
    rows, evaluations = [], {}
    for test in VALIDATION_TESTS:
        data = load_mcmaster_test(find_test(args.data_dir, test))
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
    for fig, name in saved:
        path = args.output_dir / name
        fig.savefig(path)
        print(f"  {path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path}")
    plt.close("all")


if __name__ == "__main__":
    main()
