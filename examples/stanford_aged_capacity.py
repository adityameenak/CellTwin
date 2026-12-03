"""Capacity estimation on a new and an aged cell: Stanford INR21700-M50T, cell G1.

Cell G1 was aged with a driving profile and characterized at intervals. This example
uses the first check-up (``Diag_1``, cycle 0) and the eleventh (``Diag_11``, cycle 212).
Each has a C/20 discharge, taken as the reference capacity, and an HPPC pulse test with
one-hour rests, from which :class:`~celltwin.CapacityEstimator` estimates the capacity.

* The OCV curve is the **first** check-up's C/20 discharge, for both check-ups: a twin
  of the aged cell would only have the curve measured when the cell was new.
* The prior is the 4.85 Ah rating with a 1 Ah standard deviation, and the estimator
  settings are the library defaults, fixed before the aged data were looked at. The
  other settings printed are a sensitivity check, not a choice among results.
* For the new cell the OCV curve and the reference come from the same check-up, so
  that row is a consistency check. The aged row is the test.

This is one cell, one aged check-up and two rest-to-rest segments. It does not test
resistance or state-of-charge tracking on an aged cell.

Needs the files listed in ``docs/datasets/stanford_m50t.md``. If the first ageing
record is also present, the estimator is run on it too. Run from the repository root
(under a minute, mostly reading the workbooks)::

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
CHECKUPS = {"new": ("Diag_1", 0), "aged": ("Diag_11", 212)}  # cycles from README.xlsx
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


def plot(table: pd.DataFrame, new: PseudoOCVResult, aged: PseudoOCVResult, path: Path) -> None:
    primary = table[(table.settings == "defaults") & (table.ocv_curve == "new")]
    with plot_style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6))
        x = np.arange(len(primary))
        left.errorbar(
            x + 0.08,
            primary.estimate_ah,
            yerr=primary.std_ah,
            fmt="s",
            markersize=8,
            capsize=4,
            color=COLORS["simulated"],
            label="estimated from pulse test (±1 std)",
        )
        left.plot(
            x - 0.08,
            primary.reference_ah,
            "o",
            markersize=8,
            color=COLORS["measured"],
            label="measured by C/20 discharge",
        )
        left.set_xticks(x, [f"{c} (cycle {CHECKUPS[c][1]})" for c in primary.checkup])
        left.set_xlim(-0.5, len(primary) - 0.5)
        left.set_ylim(4.2, 5.3)
        left.set_ylabel("Capacity [Ah]")
        left.set_title("Capacity")
        left.legend(loc="upper right")

        soc = np.linspace(0.05, 1.0, 191)
        right.axhline(0.0, color=COLORS["muted"], linewidth=0.8)
        right.plot(soc, 1000.0 * (aged.curve(soc) - new.curve(soc)), color=COLORS["ink"])
        right.set_xlabel("State of charge [-]")
        right.set_ylabel("Aged minus new [mV]")
        right.set_title("Change of the C/20 discharge curve")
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
    files = {
        (checkup, kind): args.data_dir / "diagnostic_tests" / folder / name
        for checkup, (folder, _) in CHECKUPS.items()
        for kind, name in (("capacity", CAPACITY_FILE), ("hppc", HPPC_FILE))
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        sys.exit("Missing files (see docs/datasets/stanford_m50t.md):\n  " + "\n  ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)

    banner("Stanford INR21700-M50T, cell G1, 23 degC (experimental data, CC BY 4.0)")
    print(f"  citation: {STANFORD_M50T_CITATION}")
    data = {key: load_stanford_test(path) for key, path in files.items()}

    banner("1. Reference: C/20 discharge")
    ocv = {checkup: c20_discharge(data[checkup, "capacity"]) for checkup in CHECKUPS}
    new, aged = ocv["new"], ocv["aged"]
    for checkup, result in ocv.items():
        folder, cycle = CHECKUPS[checkup]
        print(
            f"  {checkup:5s} {folder:8s} cycle {cycle:3d}: {result.discharge_capacity_ah:.3f} Ah"
        )
    ratio = aged.discharge_capacity_ah / new.discharge_capacity_ah
    print(f"  capacity fade {100 * (1 - ratio):.1f} %")
    soc = np.linspace(0.05, 0.99, 95)
    change = 1000.0 * (aged.curve(soc) - new.curve(soc))
    print(
        f"  aged minus new curve over SOC 0.05-0.99 [mV]: median {np.median(change):+.1f}, "
        f"range {change.min():+.1f} to {change.max():+.1f}"
    )

    banner("2. Capacity estimated from the pulse tests")
    rows = []
    segments = {}
    runs = [(checkup, "new", label) for label in VARIANTS for checkup in CHECKUPS]
    runs.append(("aged", "aged", "defaults"))  # diagnostic: not available to a real twin
    for checkup, curve_of, label in runs:
        estimator = estimate_capacity(
            data[checkup, "hppc"], ocv[curve_of].curve, **VARIANTS[label]
        )
        estimate = estimator.estimate()
        reference = ocv[checkup].discharge_capacity_ah
        rows.append(
            {
                "checkup": checkup,
                "ocv_curve": curve_of,
                "settings": label,
                "segments": estimate.n_segments,
                "rejected_rests": estimator.n_rejected_rests,
                "reference_ah": reference,
                "estimate_ah": estimate.capacity_ah,
                "std_ah": estimate.std_ah,
                "error_pct": 100.0 * (estimate.capacity_ah / reference - 1.0),
            }
        )
        if label == "defaults" and curve_of == "new":
            segments[checkup] = [s.charge_ah / s.soc_change for s in estimator.segments]
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "capacity_estimates.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for checkup, values in segments.items():
        print(f"  {checkup} segments [Ah]: " + ", ".join(f"{v:.3f}" for v in values))
    primary = table[(table.settings == "defaults") & (table.ocv_curve == "new")].set_index(
        "checkup"
    )
    estimated_ratio = primary.estimate_ah["aged"] / primary.estimate_ah["new"]
    print(
        f"  aged/new capacity: estimated {estimated_ratio:.4f}, measured {ratio:.4f} "
        f"(fade {100 * (1 - estimated_ratio):.1f} % against {100 * (1 - ratio):.1f} %)"
    )

    banner("3. How well a one-hour rest reads the OCV curve (new cell's C/20 discharge)")
    offsets = pd.concat(
        [
            rest_offsets(data[c, "hppc"], new.curve, ocv[c].discharge_capacity_ah).assign(
                checkup=c
            )
            for c in CHECKUPS
        ]
    )
    offsets.to_csv(args.output_dir / "rest_offsets.csv", index=False)
    print(offsets.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    record = args.data_dir / AGEING_RECORD
    banner("4. The ageing (driving) record")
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
    plot(table, new, aged, figure)
    print(f"\n  figure: {figure}")


if __name__ == "__main__":
    main()
