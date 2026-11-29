"""First experimental check of CellTwin on the NASA PCoE Li-ion Battery Data Set.

What this checks
----------------
1. **Data pipeline (loader, sign conversion, Coulomb counting) on real data.** NASA's
   ``Capacity`` field is an independent, NASA-computed value. CellTwin's integration of
   the imported current up to the first loaded sample below 2.7 V must reproduce it.
2. **Capacity fade** of batteries 5, 6, 7 and 18 at room temperature, plus the effect
   of the capacity definition (2.7 V vs each cell's actual cut-off).
3. **Impedance evolution** (NASA's EIS-derived Re and Rct) as an independent ageing
   indicator.
4. **Suitability for equivalent-circuit calibration.** No ECM fit is attempted: the
   dataset has no OCV characterization, and its ~9-19 s sampling cannot resolve RC time
   constants. The script quantifies the sampling limitation instead.

Data
----
Download and extract the dataset as described in ``docs/datasets/nasa.md``; it is not
redistributed with CellTwin. Citation: B. Saha and K. Goebel (2007). "Battery Data
Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

Run from the repository root::

    python examples/nasa_validation.py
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

from celltwin.data import cumulative_throughput_ah
from celltwin.data.adapters import NASA_CITATION, load_nasa_battery
from celltwin.exceptions import DataQualityWarning
from celltwin.visualization import COLORS, SEQUENTIAL_BLUES, SERIES_COLORS, plot_style

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPOSITORY / "datasets" / "external" / "nasa" / "raw"
ROOM_TEMPERATURE_CELLS = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}
"""Battery -> end-of-discharge voltage [V] stated in the dataset README."""


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--nasa-dir",
        type=Path,
        default=DEFAULT_DIR,
        help="folder containing the extracted FY08Q4 (and optionally 25-44) data",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY / "examples" / "output" / "nasa"
    )
    args = parser.parse_args()
    fy08 = args.nasa_dir / "FY08Q4"
    if not (fy08 / "B0005.mat").is_file():
        sys.exit(f"NASA data not found in {fy08}. See docs/datasets/nasa.md for download steps.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    banner("NASA PCoE Battery Data Set (experimental data)")
    print(f"  citation: {NASA_CITATION}")
    records, summaries = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        for battery in ROOM_TEMPERATURE_CELLS:
            records[battery] = load_nasa_battery(fy08 / f"{battery}.mat")
            summaries[battery] = records[battery].discharge_summary()
            print(f"  {battery}: {records[battery].counts()}")

    # 1. pipeline check -------------------------------------------------------------
    banner("1. Integrated capacity (CellTwin) vs NASA 'Capacity' field, to 2.7 V")
    print(
        f"  {'cell':<6}{'n':>5}{'median |rel diff|':>20}{'max |rel diff|':>17}"
        f"{'median dt [s]':>15}"
    )
    for battery, summary in summaries.items():
        valid = summary[summary.reported_capacity_ah > 0]
        rel = (valid.capacity_to_cutoff_ah / valid.reported_capacity_ah - 1).abs()
        print(
            f"  {battery:<6}{len(valid):>5}{rel.median():>20.2e}{rel.max():>17.2e}"
            f"{summary.median_interval_s.median():>15.1f}"
        )
    print("  Agreement at the 1e-5 level means CellTwin's import (units, charge-positive ->")
    print("  discharge-positive sign conversion) and trapezoidal integration reproduce NASA's")
    print("  own capacity computation from the same samples.")

    # 2. capacity fade ---------------------------------------------------------------
    banner("2. Capacity fade (room temperature, 2 A constant-current discharge)")
    for battery, summary in summaries.items():
        cap = summary.reported_capacity_ah.to_numpy()
        end_v = ROOM_TEMPERATURE_CELLS[battery]
        below_eol = np.flatnonzero(cap < 1.4)
        eol = f"discharge {below_eol[0] + 1}" if below_eol.size else "not reached"
        extra = 100 * (summary.total_discharge_ah / summary.capacity_to_cutoff_ah - 1)
        print(
            f"  {battery}: {cap[0]:.3f} -> {cap[-1]:.3f} Ah "
            f"({100 * (cap[-1] / cap[0] - 1):+.1f} %), first discharge below 1.4 Ah: {eol}"
        )
        print(
            f"         full record (cut-off {end_v} V) holds {extra.median():+.2f} % more charge "
            "than the 2.7 V 'Capacity' (median)"
        )

    # 3. impedance -------------------------------------------------------------------
    banner("3. EIS-derived resistances (NASA estimates), battery B0005")
    impedance = records["B0005"].impedance_summary()
    valid_imp = impedance.dropna(subset=["re_ohm", "rct_ohm"])
    print(f"  {len(valid_imp)}/{len(impedance)} impedance tests with real-valued Re, Rct")
    for name in ("re_ohm", "rct_ohm"):
        values = valid_imp[name].to_numpy()
        print(
            f"  {name}: first {1e3 * values[0]:.1f} mOhm, last {1e3 * values[-1]:.1f} mOhm, "
            f"range {1e3 * values.min():.1f}-{1e3 * values.max():.1f} mOhm"
        )

    # 4. ECM suitability -------------------------------------------------------------
    banner("4. Suitability for equivalent-circuit calibration")
    print("  - No OCV-SOC characterization (low-rate or GITT test) is included.")
    print(
        f"  - Discharge sampling interval: median "
        f"{np.median([s.median_interval_s.median() for s in summaries.values()]):.1f} s "
        "(batteries 5-18)."
    )
    square_wave = args.nasa_dir / "BatteryAgingARC_25-44" / "B0025.mat"
    if square_wave.is_file():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataQualityWarning)
            sq = load_nasa_battery(square_wave).discharge_summary()
        print(
            f"  - B0025 0.05 Hz square wave (10 s half-period): median sampling interval "
            f"{sq.median_interval_s.median():.1f} s, i.e. ~1 sample per half-period;"
        )
        print("    RC transients and the true charge throughput are not resolved.")
    print("  Conclusion: these data validate data handling and capacity analysis, not ECM")
    print("  dynamics. ECM validation needs a dataset with OCV tests and fast sampling.")

    # figures ------------------------------------------------------------------------
    banner("Saving figures")
    paths = []
    with plot_style():
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        markers = ("o", "s", "^", "D")
        for k, (battery, summary) in enumerate(summaries.items()):
            x = summary.discharge_number.to_numpy()
            y = summary.reported_capacity_ah.to_numpy()
            ax.plot(
                x,
                y,
                color=SERIES_COLORS[k],
                marker=markers[k],
                markersize=3,
                markevery=10,
                linewidth=1.2,
                label=battery,
            )
            ax.annotate(
                battery,
                (x[-1], y[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=COLORS["ink"],
            )
        ax.axhline(1.4, color=COLORS["muted"], linestyle=":", linewidth=1.0)
        ax.text(1, 1.41, "end of life (1.4 Ah)", fontsize=8, color=COLORS["muted"], va="bottom")
        ax.set_xlabel("Discharge number")
        ax.set_ylabel("Capacity to 2.7 V [Ah]")
        ax.set_title("NASA PCoE cells at 24 °C: capacity fade (2 A discharge)")
        ax.legend(loc="upper right", ncols=2)
        paths.append(args.output_dir / "nasa_capacity_fade.png")
        fig.savefig(paths[-1])

        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        ax.plot(
            valid_imp.impedance_number,
            1e3 * valid_imp.re_ohm,
            color=SERIES_COLORS[0],
            marker="o",
            markersize=2.5,
            linestyle="none",
            label="Re (electrolyte)",
        )
        ax.plot(
            valid_imp.impedance_number,
            1e3 * valid_imp.rct_ohm,
            color=SERIES_COLORS[1],
            marker="s",
            markersize=2.5,
            linestyle="none",
            label="Rct (charge transfer)",
        )
        ax.set_xlabel("Impedance test number")
        ax.set_ylabel("Resistance [mΩ]")
        ax.set_title("B0005: EIS-derived resistances (NASA estimates)")
        ax.legend(loc="best")
        paths.append(args.output_dir / "nasa_b0005_impedance.png")
        fig.savefig(paths[-1])

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        record = records["B0005"]
        discharges = record.operations_of_type("discharge")
        picks = np.linspace(0, len(discharges) - 1, len(SEQUENTIAL_BLUES)).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataQualityWarning)
            for color, index in zip(SEQUENTIAL_BLUES, picks, strict=True):
                data = record.cycling_data(discharges[index].cycle_number)
                discharged, _ = cumulative_throughput_ah(data.time_s, data.current_a)
                loaded = data.current_a > 0.5
                ax.plot(
                    discharged[loaded],
                    data.voltage_v[loaded],
                    color=color,
                    label=f"discharge {index + 1}",
                )
        ax.set_xlabel("Discharged charge [Ah]")
        ax.set_ylabel("Terminal voltage [V]")
        ax.set_title("B0005: discharge curves with ageing (2 A, 24 °C)")
        ax.legend(loc="lower left")
        paths.append(args.output_dir / "nasa_b0005_discharge_curves.png")
        fig.savefig(paths[-1])
    plt.close("all")
    for path in paths:
        print(f"  {path.relative_to(REPOSITORY) if path.is_relative_to(REPOSITORY) else path}")


if __name__ == "__main__":
    main()
