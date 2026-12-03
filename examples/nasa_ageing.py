"""Forecasting capacity fade and impedance growth on NASA PCoE batteries 5, 6, 7, 18.

The four cells were cycled at 24 degC with 2 A constant-current discharge to different
end voltages. For each, the cycle-ageing law ``loss = k * Ah**z`` is fitted to the first
40 % or 60 % of the history and extrapolated over the rest, **with the later throughput
taken as known**. Nothing from the forecast period is used in the fit.

* **Capacity**: NASA's ``Capacity`` per discharge (to 2.7 V), as loss relative to the
  first discharge. End of life is the first discharge below 1.4 Ah.
* **Resistance**: NASA's EIS estimate Re + Rct, as growth relative to the first test.
* **Compared with** a straight line (exponent fixed at 1) and with no further change.

All four cells share one temperature and charging protocol, so calendar ageing, cycle
ageing and temperature dependence cannot be separated here: only the throughput law is
tested. Download the data as described in ``docs/datasets/nasa.md``. Citation: B. Saha
and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames
Research Center, Moffett Field, CA.

Run from the repository root (about a minute)::

    python examples/nasa_ageing.py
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

from celltwin import AgeingParameters, AgeingRecord, UsageProfile, forecast_ageing
from celltwin.data.adapters import NASA_CITATION, load_nasa_battery
from celltwin.exceptions import CellTwinWarning
from celltwin.visualization import COLORS, SERIES_COLORS, plot_style

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPOSITORY / "datasets" / "external" / "nasa" / "raw"
CELLS = ("B0005", "B0006", "B0007", "B0018")
ORIGINS = (0.4, 0.6)
END_OF_LIFE_AH = 1.4
LAWS = {
    "power law": (("K_CYC", "Z_CYC"), AgeingParameters()),
    "straight line": (("K_CYC",), AgeingParameters(cycle_exponent=1.0)),
}


def banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def histories(path):  # type: ignore[no-untyped-def]
    """Capacity and impedance histories on a common discharge-throughput axis."""
    record = load_nasa_battery(path)
    discharges = record.discharge_summary()
    usable = (discharges.reported_capacity_ah > 0) & discharges.total_discharge_ah.notna()
    dropped = int((~usable).sum())
    discharges = discharges[usable].reset_index(drop=True)
    drawn = discharges.total_discharge_ah.to_numpy()
    before = np.concatenate(([0.0], np.cumsum(drawn)[:-1]))  # Ah before each discharge
    capacity = pd.DataFrame(
        {
            "value": discharges.reported_capacity_ah,
            "ah": before,
            "time": discharges.start_time,
        }
    )
    impedance = record.impedance_summary()
    resistance = impedance.re_ohm + impedance.rct_ohm
    good = np.isfinite(resistance) & (resistance > 0)
    impedance = impedance[good]
    done = np.cumsum(drawn)
    index = np.searchsorted(discharges.cycle_number.to_numpy(), impedance.cycle_number)
    resistance = pd.DataFrame(
        {
            "value": resistance[good].to_numpy(),
            "ah": np.where(index > 0, done[np.maximum(index - 1, 0)], 0.0),
            "time": impedance.start_time.to_numpy(),
        }
    )
    return capacity, resistance, dropped


def usage_and_change(table, sign):  # type: ignore[no-untyped-def]
    """Usage intervals ending at each measurement, and the change since the first."""
    ah = table.ah.to_numpy()
    days = table.time.diff().dt.total_seconds().fillna(0.0).to_numpy() / 86400.0
    usage = UsageProfile.from_arrays(np.clip(days, 0.0, None), np.diff(ah, prepend=0.0), 24.0)
    value = table.value.to_numpy()
    return usage, sign * (value / value[0] - 1.0)


def part(usage, start, stop):  # type: ignore[no-untyped-def]
    return UsageProfile.from_arrays(
        usage.duration_days[start:stop],
        usage.throughput_ah[start:stop],
        usage.temperature_c[start:stop],
    )


def forecast(table, sign, share, threshold=None):  # type: ignore[no-untyped-def]
    """Forecasts from the first ``share`` of a history, as values and metrics."""
    usage, change = usage_and_change(table, sign)
    value = table.value.to_numpy()
    split = round(share * len(usage))
    observed = AgeingRecord.from_arrays(part(usage, 0, split), change[:split])
    future = part(usage, split, len(usage))
    truth = value[split:]
    to_value = lambda loss: value[0] * (1.0 + sign * loss)  # noqa: E731
    rows, traces = [], {}
    for law, (estimate, initial) in LAWS.items():
        result = forecast_ageing(
            observed,
            future,
            estimate=estimate,
            initial=initial,
            threshold=threshold,
            n_bootstrap=300,
        )
        median = to_value(result.trend[1])
        edges = np.sort(
            np.vstack((to_value(result.observation[0]), to_value(result.observation[2]))), axis=0
        )
        row = {
            "law": law,
            "exponent": result.fit.parameters.cycle_exponent,
            "loss_fitted": result.fit.loss_fitted,
            "rmse": float(np.sqrt(np.mean((median - truth) ** 2))),
            "inside": float(np.mean((truth >= edges[0]) & (truth <= edges[1]))),
        }
        if threshold is not None:
            crossing = result.crossing_quantiles()
            row["eol_q5"], row["eol_q50"], row["eol_q95"] = split + 1 + crossing
        rows.append(row)
        traces[law] = (split, median, edges)
    persistence = value[split - 1]
    rows.append({"law": "no change", "rmse": float(np.sqrt(np.mean((persistence - truth) ** 2)))})
    return rows, traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nasa-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=REPOSITORY / "examples" / "output" / "nasa_ageing"
    )
    args = parser.parse_args()
    folder = args.nasa_dir / "FY08Q4"
    if not (folder / "B0005.mat").is_file():
        sys.exit(f"NASA data not found in {folder}. See docs/datasets/nasa.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", CellTwinWarning)

    banner("NASA PCoE batteries 5, 6, 7, 18: ageing forecasts (experimental data)")
    print(f"  citation: {NASA_CITATION}")
    capacity_rows, resistance_rows, figures = [], [], {}
    for cell in CELLS:
        capacity, resistance, dropped = histories(folder / f"{cell}.mat")
        below = np.flatnonzero(capacity.value.to_numpy() < END_OF_LIFE_AH)
        end_of_life = int(below[0]) + 1 if below.size else None
        threshold = 1.0 - END_OF_LIFE_AH / float(capacity.value.iloc[0])
        print(
            f"  {cell}: {len(capacity)} discharges ({dropped} unusable), "
            f"{len(resistance)} impedance tests, first below {END_OF_LIFE_AH} Ah: {end_of_life}"
        )
        for share in ORIGINS:
            rows, traces = forecast(capacity, -1.0, share, threshold)
            split = round(share * len(capacity))
            for row in rows:
                capacity_rows.append(
                    {
                        "cell": cell,
                        "fitted_share": share,
                        "fitted_to": split,
                        "actual_eol": end_of_life,
                        "eol_already_passed": end_of_life is not None and end_of_life <= split,
                        **row,
                    }
                )
            figures[(cell, share)] = (capacity, traces["power law"])
            rows, _ = forecast(resistance, 1.0, share)
            resistance_rows.extend({"cell": cell, "fitted_share": share, **row} for row in rows)

    banner("Capacity forecast (rmse in Ah; inside = share of later points in the 5-95 % band)")
    table = pd.DataFrame(capacity_rows)
    table.to_csv(args.output_dir / "capacity_forecast.csv", index=False)
    print(
        table[["cell", "fitted_share", "law", "exponent", "rmse", "inside"]]
        .round(3)
        .to_string(index=False)
    )
    banner(
        f"End of life (discharge number first below {END_OF_LIFE_AH} Ah; inf = not within data)"
    )
    eol = table[(table.law != "no change") & ~table.eol_already_passed]
    print(
        eol[
            [
                "cell",
                "fitted_share",
                "law",
                "fitted_to",
                "actual_eol",
                "eol_q5",
                "eol_q50",
                "eol_q95",
            ]
        ].to_string(index=False)
    )
    banner("Resistance forecast, Re + Rct (rmse in mOhm)")
    table = pd.DataFrame(resistance_rows)
    table["rmse_mohm"] = 1e3 * table.rmse
    table.to_csv(args.output_dir / "resistance_forecast.csv", index=False)
    print(
        table[["cell", "fitted_share", "law", "exponent", "loss_fitted", "rmse_mohm", "inside"]]
        .round(3)
        .to_string(index=False)
    )

    # figure -----------------------------------------------------------------------------
    with plot_style():
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
        blue, aqua, orange = SERIES_COLORS[0], SERIES_COLORS[2], SERIES_COLORS[1]
        for ax, cell in zip(axes, CELLS, strict=True):
            capacity, (split, median, edges) = figures[(cell, 0.4)]
            number = np.arange(1, len(capacity) + 1)
            later = number[split:]
            ax.fill_between(later, edges[0], edges[1], color=aqua, alpha=0.3, label="5-95 % band")
            ax.plot(number, capacity.value, color=blue, lw=1.2, label="measured")
            ax.plot(later, median, color=orange, label="forecast")
            ax.axvline(split, color=COLORS["muted"], lw=1, ls="--")
            ax.axhline(END_OF_LIFE_AH, color=COLORS["muted"], lw=1, ls=":")
            ax.set(xlabel="Discharge number", title=f"{cell}, fitted to {split}")
        axes[0].set_ylabel("Capacity to 2.7 V [Ah]")
        axes[0].legend(loc="lower left")
        path = args.output_dir / "nasa_ageing.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(f"\n  figure: {path}")


if __name__ == "__main__":
    main()
