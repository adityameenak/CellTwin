"""Resistance tracking as a cell ages: Stanford INR21700-M50T, cell G1.

The model is calibrated on the first check-up only: OCV from its C/20 discharge, and a
1RC model with hysteresis, Butler-Volmer term and an R0(SOC) table from its HPPC pulse
test (the structure used for the LG HG2 examples). The parameter tracker, with library
default settings, then runs on each check-up's HPPC test. The method was fixed before
the aged check-ups were run through it.

1. **Resistance factor.** The factor at the end of each record, divided by the first
   check-up's, against resistance read directly from the current steps: voltage change
   over current change about 1 s and about 10 s after each pulse starts, as the median
   over pulses of the ratio to the same pulse of the first check-up. The 1 s reference
   uses the same samples as the estimator, so it is a consistency check, **not an
   independent measurement**.
2. **Prediction of the next check-up.** Voltage predicted open loop (no voltage
   updates) with the new-cell model alone, with the previous check-up's capacity
   estimate, and with its capacity estimate and resistance factor.

A **follow-up**, added after the first results, repeats both with a model without
hysteresis: the files give only a discharge OCV curve, and a symmetric hysteresis term
around that branch pushes the capacity estimate high.

This is one cell. Needs the files listed in ``docs/datasets/stanford_m50t.md``. Run
from the repository root::

    python examples/stanford_aged_resistance.py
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
from stanford_aged_capacity import (
    CAPACITY_FILE,
    CYCLES,
    DEFAULT_ROOT,
    FIRST,
    HPPC_FILE,
    LAST,
    REPOSITORY,
    REST_CURRENT_A,
    banner,
    c20_discharge,
)

from celltwin import DigitalTwin, EKFNoise
from celltwin.data import CyclingData
from celltwin.data.adapters import STANFORD_M50T_CITATION, load_stanford_test
from celltwin.exceptions import CellTwinWarning
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style

STRUCTURES = {
    "hysteresis": ["R0", "R1", "C1", "M", "GAMMA", "I0"],  # fixed before the aged runs
    "no hysteresis": ["R0", "R1", "C1", "I0"],  # follow-up
}
SOC_BREAKPOINTS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
PULSE_CURRENT_A = 1.0  # smallest current counted as a pulse
LOAD_CURRENT_A = 0.5  # samples "under load" for the second error measure
INITIAL_SOC_STD = 0.01  # each record starts rested after a full charge


def pulse_test(data: CyclingData) -> CyclingData:
    """From the rest before the first pulse to the end (drops the initial charge)."""
    first = int(np.flatnonzero(data.current_a > PULSE_CURRENT_A)[0])
    start = first - 1
    while start > 0 and abs(data.current_a[start - 1]) <= REST_CURRENT_A:
        start -= 1
    return data.slice_time(float(data.time_s[start]), None)


def pulse_resistances(data: CyclingData) -> pd.DataFrame:
    """Resistance read from each rest-to-current step, about 1 s and 10 s after it."""
    t, i, v = data.time_s, data.current_a, data.voltage_v
    rows = []
    for k in range(1, len(t)):
        if abs(i[k - 1]) > REST_CURRENT_A or abs(i[k]) <= PULSE_CURRENT_A:
            continue
        j = k
        while j + 1 < len(t) and t[j + 1] - t[k - 1] <= 10.5 and abs(i[j + 1] - i[k]) < 0.1:
            j += 1
        rows.append(
            {
                "current_a": float(i[k]),
                "first_s": float(t[k] - t[k - 1]),
                "last_s": float(t[j] - t[k - 1]),
                "r_1s_ohm": float((v[k - 1] - v[k]) / (i[k] - i[k - 1])),
                "r_10s_ohm": float((v[k - 1] - v[j]) / (i[j] - i[k - 1])),
            }
        )
    return pd.DataFrame(rows)


def calibrate(
    data: CyclingData, ocv: Any, structure: list[str]
) -> tuple[DigitalTwin, EKFNoise, float, list[str]]:
    """Model of the new cell, filter noise, calibration RMSE [V] and fit warnings."""
    cell = DigitalTwin(nominal_capacity_ah=ocv.discharge_capacity_ah, name="G1 new")
    cell.set_ocv_curve(ocv.curve)
    constant = cell.fit(data, parameters=structure, initial_soc=1.0, initial_hysteresis=1.0)
    fit = cell.fit(
        data,
        model="thevenin_soc",
        soc_breakpoints=SOC_BREAKPOINTS,
        parameters=["R0"],
        initial_soc=1.0,
        initial_hysteresis=1.0,
    )
    evaluation = cell.evaluate(data, initial_soc=1.0, initial_hysteresis=1.0, on_limit="ignore")
    noise = EKFNoise.from_residuals([(evaluation.simulation.time_s, evaluation.residuals_v)])
    return cell, noise, float(fit.metrics.rmse_v), list(constant.diagnostics.warnings)


def track(cell: DigitalTwin, noise: EKFNoise, data: CyclingData) -> dict[str, float]:
    tracker = cell.parameter_tracker(noise, initial_hysteresis=1.0)
    result = tracker.run(
        data.time_s,
        data.current_a,
        data.voltage_v,
        1.0,
        INITIAL_SOC_STD,
        temperature_c=data.temperature_c,
        initial_hysteresis=1.0,
    )
    return {
        "factor": float(result.resistance_scale[-1]),
        "factor_std": float(result.resistance_scale_std[-1]),
        "updates": result.n_resistance_updates,
        "capacity_ah": float(result.capacity_ah[-1]),
    }


def prediction_error(
    cell: DigitalTwin,
    noise: EKFNoise,
    data: CyclingData,
    capacity_scale: float,
    resistance_scale: float,
) -> dict[str, float]:
    """Open-loop voltage error with the given corrections."""
    ekf = cell.state_estimator(noise)
    ekf.set_parameter_corrections(capacity_scale=capacity_scale, resistance_scale=resistance_scale)
    result = ekf.run(
        data.time_s,
        data.current_a,
        np.full(len(data), np.nan),  # no measurement updates
        1.0,
        INITIAL_SOC_STD,
        temperature_c=data.temperature_c,
        initial_hysteresis=1.0,
    )
    error = 1000.0 * (result.predicted_voltage_v - data.voltage_v)
    load = np.abs(data.current_a) > LOAD_CURRENT_A
    return {
        "rmse_mv": float(np.sqrt(np.mean(error**2))),
        "load_rmse_mv": float(np.sqrt(np.mean(error[load] ** 2))),
        "outside_ocv": int(result.n_soc_outside_ocv_domain),
    }


def plot(table: pd.DataFrame, prediction: pd.DataFrame, path: Path) -> None:
    """The run fixed beforehand (model with hysteresis)."""
    with plot_style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6))
        series = (
            ("ratio_1s", "o-", COLORS["measured"], "pulses, 1 s"),
            ("ratio_10s", "^-", COLORS["auxiliary"], "pulses, 10 s"),
            ("ratio_estimated", "s-", COLORS["simulated"], "estimator"),
        )
        for column, style, color, label in series:
            left.plot(table.cycle, table[column], style, markersize=6, color=color, label=label)
        left.set_ylabel("Resistance / first check-up [-]")
        left.set_title("Resistance change")
        left.legend(loc="best")

        names = (
            ("none", "o--", COLORS["muted"], "no update"),
            ("capacity", "^-", SERIES_COLORS[3], "capacity"),
            ("capacity + resistance", "s-", SERIES_COLORS[6], "capacity + resistance"),
        )
        for name, style, color, label in names:
            part = prediction[prediction["update"] == name]
            right.plot(part.cycle, part.rmse_mv, style, markersize=6, color=color, label=label)
        right.set_ylabel("Voltage RMSE [mV]")
        right.set_title("Prediction of the next check-up")
        right.set_ylim(bottom=0.0)
        right.legend(loc="best")
        for axis in (left, right):
            axis.set_xlabel("Ageing cycle")
        fig.savefig(path)
    plt.close(fig)


def run_model(
    name: str,
    structure: list[str],
    records: dict[int, CyclingData],
    pulses: dict[int, pd.DataFrame],
    ocv: Any,
    capacities: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    banner(f"Model: {name}. 1. Calibration on the first check-up")
    cell, noise, rmse, notes = calibrate(records[FIRST], ocv, structure)
    parameters = cell.parameters
    for note in notes:
        print(f"  fit warning (constant-parameter stage): {note}")
    print(f"  calibration RMSE {1e3 * rmse:.1f} mV; capacity {ocv.discharge_capacity_ah:.3f} Ah")
    print(
        "  R0 [mOhm] at SOC 0.2, 0.5, 0.8: "
        + ", ".join(f"{1e3 * float(parameters.at_soc(z).r0_ohm):.1f}" for z in (0.2, 0.5, 0.8))
    )
    print(
        f"  filter noise: {1e3 * noise.voltage_std_v:.1f} mV, "
        f"correlation time {noise.voltage_correlation_time_s:.0f} s"
    )

    banner(f"Model: {name}. 2. Resistance factor and pulse resistances")
    tracked = {k: track(cell, noise, data) for k, data in records.items()}
    new = pulses[FIRST]
    rows = []
    for k in records:
        own = pulses[k]
        n = min(len(own), len(new))
        same = np.isclose(own.current_a[:n], new.current_a[:n], atol=0.1)
        if not same.all():
            warnings.warn(
                f"Diag_{k}: pulse order differs; unmatched pulses left out.", stacklevel=1
            )
        ratio_1s = (own.r_1s_ohm[:n] / new.r_1s_ohm[:n])[same]
        ratio_10s = (own.r_10s_ohm[:n] / new.r_10s_ohm[:n])[same]
        rows.append(
            {
                "checkup": k,
                "cycle": CYCLES[k],
                "pulses": int(same.sum()),
                "temperature_c": float(np.median(records[k].temperature_c)),
                "r_1s_mohm": 1e3 * float(own.r_1s_ohm.median()),
                "r_10s_mohm": 1e3 * float(own.r_10s_ohm.median()),
                **tracked[k],
                "ratio_estimated": tracked[k]["factor"] / tracked[FIRST]["factor"],
                "ratio_1s": float(ratio_1s.median()),
                "ratio_10s": float(ratio_10s.median()),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table["capacity_error_pct"] = [
        100.0 * (tracked[k]["capacity_ah"] / capacities[k] - 1.0) for k in records
    ]
    unchanged_capacity = [100.0 * (capacities[FIRST] / capacities[k] - 1.0) for k in records]
    print("  tracker capacity error [%]:", table.capacity_error_pct.round(1).tolist())
    print("  no update capacity error [%]:", np.round(unchanged_capacity, 1).tolist())
    aged = table[table.checkup != FIRST]
    for reference in ("ratio_1s", "ratio_10s"):
        r = np.corrcoef(aged.ratio_estimated, aged[reference])[0, 1]
        rest = aged[aged.checkup != 3]
        r_rest = np.corrcoef(rest.ratio_estimated, rest[reference])[0, 1]
        print(f"  correlation with {reference}: {r:.2f} ({r_rest:.2f} without Diag_3)")
    for reference in ("ratio_1s", "ratio_10s"):
        error = 100.0 * (aged.ratio_estimated / aged[reference] - 1.0)
        unchanged = 100.0 * (1.0 / aged[reference] - 1.0)
        for label, values in (("estimator", error), ("no update", unchanged)):
            print(
                f"  against {reference}, {label:9s}: mean error {values.mean():+.1f} %, "
                f"mean absolute {values.abs().mean():.1f} %, "
                f"worst {values.loc[values.abs().idxmax()]:+.1f} %"
            )

    banner(f"Model: {name}. 3. Prediction of each check-up from the one before")
    rows = []
    for previous, k in itertools.pairwise(records):
        capacity = tracked[previous]["capacity_ah"] / ocv.discharge_capacity_ah
        resistance = tracked[previous]["factor"] / tracked[FIRST]["factor"]
        for name, scales in (
            ("none", (1.0, 1.0)),
            ("capacity", (capacity, 1.0)),
            ("capacity + resistance", (capacity, resistance)),
        ):
            rows.append(
                {
                    "checkup": k,
                    "cycle": CYCLES[k],
                    "updated_from": previous,
                    "update": name,
                    **prediction_error(cell, noise, records[k], *scales),
                }
            )
    prediction = pd.DataFrame(rows)
    for column in ("rmse_mv", "load_rmse_mv"):
        print(f"\n  {column}")
        wide = prediction.pivot(index="checkup", columns="update", values=column)
        print(wide.to_string(float_format=lambda v: f"{v:.1f}"))
        print("  mean:", {k: round(float(v), 1) for k, v in wide.mean().items()})
    outside = prediction.groupby("update").outside_ocv.sum().to_dict()
    print(f"\n  samples outside the OCV range: {outside}")
    return table, prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "stanford_aged_resistance",
    )
    args = parser.parse_args()
    diagnostics = args.data_dir / "diagnostic_tests"
    available = [
        k
        for k in CYCLES
        if all((diagnostics / f"Diag_{k}" / f).is_file() for f in (CAPACITY_FILE, HPPC_FILE))
    ]
    if FIRST not in available or LAST not in available:
        sys.exit(f"Files missing under {diagnostics} (see docs/datasets/stanford_m50t.md).")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)

    banner("Stanford INR21700-M50T, cell G1: resistance (experimental data, CC BY 4.0)")
    print(f"  citation: {STANFORD_M50T_CITATION}")
    c20 = {
        k: c20_discharge(load_stanford_test(diagnostics / f"Diag_{k}" / CAPACITY_FILE))
        for k in available
    }
    ocv = c20[FIRST]
    capacities = {k: result.discharge_capacity_ah for k, result in c20.items()}
    records = {
        k: pulse_test(load_stanford_test(diagnostics / f"Diag_{k}" / HPPC_FILE)) for k in available
    }

    pulses = {k: pulse_resistances(data) for k, data in records.items()}
    pd.concat([p.assign(checkup=k) for k, p in pulses.items()]).to_csv(
        args.output_dir / "pulses.csv", index=False
    )
    outputs = {
        name: run_model(name, structure, records, pulses, ocv, capacities)
        for name, structure in STRUCTURES.items()
    }
    for position, filename in enumerate(("resistance.csv", "prediction.csv")):
        pd.concat([o[position].assign(model=n) for n, o in outputs.items()]).to_csv(
            args.output_dir / filename, index=False
        )
    table, prediction = outputs["hysteresis"]

    figure = args.output_dir / "stanford_aged_resistance.png"
    plot(table, prediction, figure)
    print(f"\n  figure: {figure}")


if __name__ == "__main__":
    main()
