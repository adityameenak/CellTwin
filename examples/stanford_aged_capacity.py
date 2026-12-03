"""Capacity estimation as a cell ages: Stanford INR21700-M50T, cell G1.

Cell G1 was aged with a driving profile and characterized eleven times, from cycle 0
(``Diag_1``) to cycle 212 (``Diag_11``). Each check-up has a C/20 discharge, taken as
the reference capacity, and an HPPC pulse test with one-hour rests, from which
:class:`~celltwin.CapacityEstimator` estimates the capacity.

* The OCV curve is the **first** check-up's C/20 discharge, for every check-up: a twin
  of an aged cell would only have the curve measured when the cell was new.
* The prior is the 4.85 Ah rating with a 1 Ah standard deviation, and the estimator
  settings are the library defaults. Each check-up is estimated on its own. The other
  settings printed are a sensitivity check, not a choice among results.
* The estimate is compared with doing nothing: keeping the new cell's measured
  capacity.
* At the first check-up the OCV curve and the reference come from the same test, so
  that row is a consistency check and is left out of the summary statistics.

The estimator here has no hysteresis correction. With a calibrated hysteresis model, as
:meth:`~celltwin.DigitalTwin.parameter_tracker` uses, the same records read high instead
of low: see ``stanford_aged_resistance.py``.

This is one cell. It does not test resistance or state-of-charge tracking.

Needs the files listed in ``docs/datasets/stanford_m50t.md``. The first and last
check-ups are required; any others present are included. If the first ageing record is
also present, the estimator is run on it too. Run from the repository root (under a
minute, mostly reading the workbooks)::

    python examples/stanford_aged_capacity.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from celltwin import CapacityEstimator, TheveninParameters
from celltwin.data import CyclingData
from celltwin.data.adapters import (
    STANFORD_M50T_CITATION,
    STANFORD_M50T_NOMINAL_CAPACITY_AH,
    load_stanford_test,
)
from celltwin.estimation import PseudoOCVResult, pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning
from celltwin.models.ocv import OCVCurve
from celltwin.visualization import COLORS, plot_style

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPOSITORY / "datasets" / "external" / "stanford_m50t"
# ageing cycle of each check-up, from the dataset's README.xlsx
CYCLES = {1: 0, 2: 25, 3: 30, 4: 37, 5: 62, 6: 87, 7: 112, 8: 137, 9: 162, 10: 187, 11: 212}
FIRST, LAST = 1, 11
CAPACITY_FILE = "Capacity_test/INR21700_M50T_T23_Aging_0_05C_G1_Channel_3.xlsx"
HPPC_FILE = "HPPC_test/INR21700_M50T_T23_Aging_HPPC_G1_Channel_3.xlsx"
AGEING_RECORD = (
    "cycling_tests/Cycling_1/G1/"
    "INR21700_M50T_T23_Aging_UDDS_SOC20_80_CC_3C_N25_G1_Channel_3.1.xlsx"
)
NOMINAL_AH = STANFORD_M50T_NOMINAL_CAPACITY_AH
PRIOR_STD_AH = 1.0
REST_CURRENT_A = NOMINAL_AH / 100.0  # the estimator's default rest threshold
MIN_REST_S = 600.0
VARIANTS: dict[str, dict[str, float]] = {
    "defaults": {},
    "min SOC change 0.2": {"min_soc_change": 0.2},
    "rest voltage std 30 mV": {"rest_voltage_std_v": 0.03},
}


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def c20_discharge(data: CyclingData) -> PseudoOCVResult:
    return pseudo_ocv_from_low_rate_test(
        data.time_s, data.current_a, data.voltage_v, method="discharge"
    )


def estimate_capacity(data: CyclingData, curve: OCVCurve, **settings: Any) -> CapacityEstimator:
    # only the capacity of these parameters is used; R and C are placeholders
    parameters = TheveninParameters(0.03, 0.02, 1500.0, NOMINAL_AH)
    estimator = CapacityEstimator(parameters, curve, prior_std_ah=PRIOR_STD_AH, **settings)
    for t, i, v in zip(data.time_s, data.current_a, data.voltage_v, strict=True):
        estimator.step(float(t), float(i), float(v))
    estimator.finalize()
    return estimator


def rests(data: CyclingData) -> list[tuple[int, int]]:
    """``(first, last)`` sample index of every period without current."""
    idle = np.abs(data.current_a) <= REST_CURRENT_A
    edges = np.flatnonzero(np.diff(np.concatenate(([False], idle, [False])).astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def rest_offsets(data: CyclingData, curve: OCVCurve, capacity_ah: float) -> pd.DataFrame:
    """Rested voltage minus the OCV curve at the SOC counted with the reference capacity.

    SOC 1 is taken at the first long rest, which follows a full charge.
    """
    t, i = data.time_s, data.current_a
    drawn = np.concatenate(([0.0], np.cumsum(i[:-1] * np.diff(t)))) / 3600.0
    long = [(a, b) for a, b in rests(data) if t[b] - t[a] >= MIN_REST_S]
    soc = np.array([1.0 - (drawn[b] - drawn[long[0][1]]) / capacity_ah for _, b in long])
    voltage = np.array([data.voltage_v[b] for _, b in long])
    inside = (soc >= 0.0) & (soc <= 1.0 + 1e-6)
    return pd.DataFrame(
        {
            "soc": soc[inside],
            "rest_voltage_v": voltage[inside],
            "offset_mv": 1000.0 * (voltage[inside] - curve(np.clip(soc[inside], 0.0, 1.0))),
        }
    )


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Error statistics over the aged check-ups, for each way of estimating."""
    aged = runs[runs.checkup != FIRST]
    rows = []
    for (curve_of, label), group in aged.groupby(["ocv_curve", "settings"], sort=False):
        distance = (group.estimate_ah - group.reference_ah).abs()
        slope = np.polyfit(group.cycle, group.error_pct, 1)[0] if len(group) > 2 else np.nan
        rows.append(
            {
                "ocv_curve": curve_of,
                "settings": label,
                "check_ups": len(group),
                "mean_error_pct": group.error_pct.mean(),
                "rms_error_pct": float(np.sqrt(np.mean(group.error_pct**2))),
                "worst_error_pct": group.error_pct.loc[group.error_pct.abs().idxmax()],
                "within_1_std": int((distance <= group.std_ah).sum()),
                "within_2_std": int((distance <= 2 * group.std_ah).sum()),
                "error_slope_pct_per_100_cycles": 100 * slope,
            }
        )
    reference = aged[(aged.ocv_curve == "new") & (aged.settings == "defaults")]
    unchanged = 100.0 * (
        runs.reference_ah[runs.checkup == FIRST].iloc[0] / reference.reference_ah - 1
    )
    rows.append(
        {
            "ocv_curve": "-",
            "settings": "no update (keep new capacity)",
            "check_ups": len(reference),
            "mean_error_pct": unchanged.mean(),
            "rms_error_pct": float(np.sqrt(np.mean(unchanged**2))),
            "worst_error_pct": unchanged.loc[unchanged.abs().idxmax()],
        }
    )
    return pd.DataFrame(rows)


def plot(runs: pd.DataFrame, path: Path) -> None:
    primary = runs[(runs.settings == "defaults") & (runs.ocv_curve == "new")]
    unchanged = primary.reference_ah.iloc[0]
    with plot_style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6))
        left.errorbar(
            primary.cycle,
            primary.estimate_ah,
            yerr=primary.std_ah,
            fmt="s",
            markersize=6,
            capsize=3,
            color=COLORS["simulated"],
            label="estimated (±1 std)",
        )
        left.plot(
            primary.cycle,
            primary.reference_ah,
            "o-",
            markersize=6,
            color=COLORS["measured"],
            label="measured (C/20)",
        )
        left.set_ylabel("Capacity [Ah]")
        left.set_title("Capacity")
        left.legend(loc="best")

        right.axhline(0.0, color=COLORS["muted"], linewidth=0.8)
        right.plot(
            primary.cycle,
            primary.error_pct,
            "s-",
            markersize=6,
            color=COLORS["simulated"],
            label="estimator",
        )
        right.plot(
            primary.cycle,
            100.0 * (unchanged / primary.reference_ah - 1.0),
            "^--",
            markersize=6,
            color=COLORS["muted"],
            label="no update",
        )
        right.set_ylabel("Error [%]")
        right.set_title("Error against measured capacity")
        right.legend(loc="best")
        for axis in (left, right):
            axis.set_xlabel("Ageing cycle")
        fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY / "examples" / "output" / "stanford_aged_capacity",
    )
    args = parser.parse_args()
    diagnostics = args.data_dir / "diagnostic_tests"
    available = {}
    for checkup in CYCLES:
        pair = (
            diagnostics / f"Diag_{checkup}" / CAPACITY_FILE,
            diagnostics / f"Diag_{checkup}" / HPPC_FILE,
        )
        if all(path.is_file() for path in pair):
            available[checkup] = pair
    if FIRST not in available or LAST not in available:
        sys.exit(
            f"The capacity and HPPC files of Diag_{FIRST} and Diag_{LAST} are needed "
            f"under {diagnostics} (see docs/datasets/stanford_m50t.md)."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)

    banner("Stanford INR21700-M50T, cell G1, 23 degC (experimental data, CC BY 4.0)")
    print(f"  citation: {STANFORD_M50T_CITATION}")
    print(f"  check-ups found: {len(available)} of {len(CYCLES)}")
    ocv = {k: c20_discharge(load_stanford_test(files[0])) for k, files in available.items()}
    hppc = {k: load_stanford_test(files[1]) for k, files in available.items()}
    new = ocv[FIRST]

    banner("1. Reference: C/20 discharge of each check-up")
    soc = np.linspace(0.05, 0.99, 95)
    for k, result in ocv.items():
        change = 1000.0 * (result.curve(soc) - new.curve(soc))
        print(
            f"  Diag_{k:<2d} cycle {CYCLES[k]:3d}: {result.discharge_capacity_ah:.3f} Ah "
            f"({100 * (result.discharge_capacity_ah / new.discharge_capacity_ah - 1):+.1f} %), "
            f"curve minus new: median {np.median(change):+.1f} mV, "
            f"range {change.min():+.1f} to {change.max():+.1f}"
        )

    banner("2. Capacity estimated from each pulse test")
    plans = [("new", label) for label in VARIANTS]
    plans.append(("own", "defaults"))  # diagnostic: a deployed twin would not have it
    rows = []
    for curve_of, label in plans:
        for k in available:
            curve = new.curve if curve_of == "new" else ocv[k].curve
            estimator = estimate_capacity(hppc[k], curve, **VARIANTS[label])
            estimate = estimator.estimate()
            reference = ocv[k].discharge_capacity_ah
            rows.append(
                {
                    "ocv_curve": curve_of,
                    "settings": label,
                    "checkup": k,
                    "cycle": CYCLES[k],
                    "segments": estimate.n_segments,
                    "rejected_rests": estimator.n_rejected_rests,
                    "at_search_bound": estimate.at_search_bound,
                    "reference_ah": reference,
                    "estimate_ah": estimate.capacity_ah,
                    "std_ah": estimate.std_ah,
                    "error_pct": 100.0 * (estimate.capacity_ah / reference - 1.0),
                }
            )
    runs = pd.DataFrame(rows)
    runs.to_csv(args.output_dir / "capacity_estimates.csv", index=False)
    print(runs.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    banner("3. Summary over the aged check-ups (the first is left out)")
    summary = summarize(runs)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    banner("4. How well a one-hour rest reads the OCV curve (new cell's C/20 discharge)")
    offsets = pd.concat(
        [
            rest_offsets(hppc[k], new.curve, ocv[k].discharge_capacity_ah).assign(checkup=k)
            for k in available
        ]
    )
    offsets.to_csv(args.output_dir / "rest_offsets.csv", index=False)
    for k, group in offsets.groupby("checkup"):
        middle = group[(group.soc > 0.2) & (group.soc < 0.95)].offset_mv
        low = group[group.soc <= 0.2].offset_mv
        print(
            f"  Diag_{k:<2d} rest minus curve [mV]: SOC 0.2-0.95 {middle.min():.0f} to "
            f"{middle.max():.0f}; below 0.2 up to {low.max():.0f}"
        )

    record = args.data_dir / AGEING_RECORD
    banner("5. The ageing (driving) record")
    if not record.is_file():
        print(f"  skipped: {record} not downloaded")
    else:
        driving = load_stanford_test(record)
        durations = sorted(
            (driving.time_s[b] - driving.time_s[a] for a, b in rests(driving)), reverse=True
        )
        long = [d for d in durations if d >= MIN_REST_S]
        shorter = max((d for d in durations if d < MIN_REST_S), default=0.0)
        estimator = estimate_capacity(driving, new.curve)
        print(f"  rests of {MIN_REST_S:.0f} s or more: {len(long)}")
        print(f"  longest other pause: {shorter:.0f} s")
        print(
            f"  capacity segments {len(estimator.segments)}, rests outside the OCV range "
            f"{estimator.n_rejected_rests}: no capacity estimate without a second long rest"
        )

    figure = args.output_dir / "stanford_aged_capacity.png"
    plot(runs, figure)
    print(f"\n  figure: {figure}")


if __name__ == "__main__":
    main()
