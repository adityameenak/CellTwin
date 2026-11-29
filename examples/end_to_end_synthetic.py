"""End-to-end CellTwin workflow on SYNTHETIC data with known parameters.

Steps
-----
1. Generate (if missing) the reference synthetic datasets in ``datasets/synthetic``.
2. Load the calibration CSV and inspect the validation report.
3. Compute cycle statistics on a synthetic constant-current cycling record.
4. Calibrate R0, R1, C1 on an HPPC-style pulse test (initial SOC from rest voltage).
5. Repeat with the initial SOC estimated jointly.
6. Predict an independent dynamic profile and report the error metrics.
7. Show the identifiability warnings for data that cannot resolve the RC dynamics.
8. Save figures.

Because the data come from the same model structure that is fitted, this example
verifies the implementation. It says nothing about how well a 1RC model describes a
real cell.

Run from the repository root::

    python examples/end_to_end_synthetic.py
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from celltwin import DigitalTwin, OCVCurve, fit_thevenin, load_csv
from celltwin.data import cycle_statistics
from celltwin.data.synthetic import REFERENCE_PARAMETERS, write_reference_datasets
from celltwin.exceptions import IdentifiabilityWarning
from celltwin.visualization import (
    plot_capacity_vs_cycle,
    plot_ocv_curve,
    plot_residuals,
    plot_simulation,
    plot_time_series,
    plot_voltage_comparison,
)

REPOSITORY = Path(__file__).resolve().parents[1]


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=REPOSITORY / "datasets" / "synthetic")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY / "examples" / "output")
    parser.add_argument("--regenerate", action="store_true", help="rewrite the synthetic CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. data ---------------------------------------------------------------------
    calibration_csv = args.data_dir / "synthetic_hppc_calibration.csv"
    if args.regenerate or not calibration_csv.exists():
        banner("1. Generating synthetic reference datasets")
        for key, path in write_reference_datasets(args.data_dir).items():
            print(f"  {key:<20} -> {path.relative_to(REPOSITORY)}")
    else:
        banner("1. Using existing synthetic reference datasets")
        print(f"  {args.data_dir.relative_to(REPOSITORY)}")

    # 2. load ---------------------------------------------------------------------
    banner("2. Loading calibration data (SYNTHETIC)")
    calibration = load_csv(calibration_csv, nominal_capacity_ah=3.0)
    print(calibration.summary())
    print(calibration.validation.summary())
    ocv = OCVCurve.from_csv(
        args.data_dir / "synthetic_ocv_curve.csv", name="Synthetic OCV (analytical, not measured)"
    )
    print(f"  {ocv!r}")

    # 3. cycle statistics --------------------------------------------------------------
    banner("3. Cycle statistics of synthetic constant-current cycling")
    cycling = load_csv(args.data_dir / "synthetic_cc_cycling.csv", nominal_capacity_ah=3.0)
    stats = cycle_statistics(cycling)
    columns = [
        "cycle_number",
        "discharge_capacity_ah",
        "charge_capacity_ah",
        "coulombic_efficiency",
        "energy_efficiency",
    ]
    print(stats[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("  (cycle 1 starts at SOC 0.98 and charging is CC-only, so efficiencies differ)")

    # 4. calibrate ----------------------------------------------------------------
    banner("4. Calibrating R0, R1, C1 (capacity and OCV known)")
    cell = DigitalTwin(nominal_capacity_ah=3.0, chemistry="NMC", name="synthetic-cell")
    cell.load_data(calibration)
    cell.set_ocv_curve(ocv)
    fit = cell.fit(parameters=["R0", "R1", "C1"])
    print(fit.summary())
    print("\n  comparison with the true (generating) parameters:")
    truth = {
        "R0": REFERENCE_PARAMETERS.r0_ohm,
        "R1": REFERENCE_PARAMETERS.r1_ohm,
        "C1": REFERENCE_PARAMETERS.c1_farad,
    }
    for name, true_value in truth.items():
        estimate = fit.estimates[name]
        z = (estimate.value - true_value) / estimate.standard_error
        print(
            f"    {name}: true {true_value:<8g} estimated {estimate.value:<10.5g} "
            f"error {100 * (estimate.value / true_value - 1):+6.2f} %  ({z:+.1f} SE)"
        )

    # 5. joint SOC0 -----------------------------------------------------------------
    banner("5. Calibrating R0, R1, C1 and initial SOC jointly")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IdentifiabilityWarning)
        joint = fit_thevenin(
            calibration.time_s,
            calibration.current_a,
            calibration.voltage_v,
            ocv,
            3.0,
            parameters=("R0", "R1", "C1", "SOC0"),
        )
    for name, estimate in joint.estimates.items():
        print(
            f"    {name}: {estimate.value:.6g} +/- {estimate.standard_error:.2g} {estimate.unit}"
        )
    for warning in caught:
        print(f"  IdentifiabilityWarning: {warning.message}")
    print("  (expected: the true SOC0 = 1.0 is the physical upper limit of SOC)")
    print("  Note: in step 4 the initial SOC was fixed at the rest-voltage estimate, whose own")
    print("  uncertainty is not propagated into the standard errors; that is why R1 deviates")
    print("  by several SE there. Fixed inputs (SOC0, OCV, capacity) are treated as exact.")

    # 6. validate -------------------------------------------------------------------
    banner("6. Predicting an independent dynamic profile (SYNTHETIC validation data)")
    evaluation = cell.evaluate(args.data_dir / "synthetic_dynamic_validation.csv")
    print(evaluation.summary())
    print("  injected measurement noise: 1.000 mV RMS")

    # 7. identifiability -----------------------------------------------------------
    banner("7. Identifiability check: constant-current discharge sampled every 60 s")
    first_discharge = cycling.select_cycles(1).slice_time(0.0, 6000.0)
    every_60_s = np.arange(0, len(first_discharge), 6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IdentifiabilityWarning)
        poor = fit_thevenin(
            first_discharge.time_s[every_60_s],
            first_discharge.current_a[every_60_s],
            first_discharge.voltage_v[every_60_s],
            ocv,
            3.0,
            initial_soc=0.98,
        )
    print(
        f"  C1 = {poor.parameters.c1_farad:.4g} F, relative SE "
        f"{poor.estimates['C1'].relative_standard_error:.0%}"
    )
    for warning in caught:
        print(f"  IdentifiabilityWarning: {warning.message}")

    # 8. figures --------------------------------------------------------------------
    banner("8. Saving figures")
    sim = fit.simulation
    figures = {
        "calibration_data.png": plot_time_series(calibration),
        "ocv_curve.png": plot_ocv_curve(ocv),
        "calibration_fit.png": plot_voltage_comparison(
            sim.time_s,
            fit.measured_voltage_v,
            sim.terminal_voltage_v,
            title="Calibration (synthetic HPPC): measured vs fitted voltage",
        ),
        "calibration_states.png": plot_simulation(sim, title="Fitted model states (calibration)"),
        "validation_prediction.png": plot_voltage_comparison(
            evaluation.simulation.time_s,
            evaluation.measured_voltage_v,
            evaluation.simulation.terminal_voltage_v,
            title="Validation (synthetic dynamic profile): measured vs predicted",
        ),
        "validation_residuals.png": plot_residuals(
            evaluation.simulation.time_s,
            evaluation.measured_voltage_v,
            evaluation.simulation.terminal_voltage_v,
            title="Validation residuals (simulated - measured)",
        ),
        "capacity_vs_cycle.png": plot_capacity_vs_cycle(
            stats, title="Capacity vs cycle (synthetic; no degradation modelled)"
        ),
    }
    for filename, figure in figures.items():
        path = args.output_dir / filename
        figure.savefig(path)
        print(f"  {path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path}")
    plt.close("all")

    banner("Summary")
    print(cell.summary())


if __name__ == "__main__":
    main()
