"""Publication-quality static figures (Matplotlib).

Every function returns a :class:`matplotlib.figure.Figure`. Pass ``style`` to override
any Matplotlib rcParam (e.g. ``{"font.family": "serif", "font.size": 8}`` for a
journal column). Axis labels always carry units. Time axes scale automatically to
s, min or h unless ``time_unit`` is given.

Color use: measured data in blue, model output in orange with a dashed line (so the
two are distinguishable without color), auxiliary quantities in aqua. This is a
colour-vision-deficiency-checked categorical order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike, NDArray

from celltwin.data.dataset import CyclingData
from celltwin.models.electrical import SimulationResult
from celltwin.models.ocv import OCVCurve

TimeUnit = Literal["auto", "s", "min", "h"]

COLORS: Mapping[str, str] = {
    "measured": "#2a78d6",  # categorical slot 1 (blue)
    "simulated": "#eb6834",  # categorical slot 2 (orange), always dashed
    "auxiliary": "#1baf7a",  # categorical slot 3 (aqua)
    "ink": "#0b0b0b",
    "muted": "#52514e",
}

SERIES_COLORS: tuple[str, ...] = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
)
"""Categorical colours in fixed order (checked for colour-vision-deficiency separation of
adjacent slots). Assign in order; never cycle beyond eight series."""

SEQUENTIAL_BLUES: tuple[str, ...] = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
"""Ordinal light-to-dark blue steps, e.g. for early-to-late ageing states."""

DEFAULT_STYLE: dict[str, Any] = {
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.grid": True,
    "grid.color": "#d9d8d4",
    "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984",
    "axes.labelcolor": COLORS["ink"],
    "xtick.color": COLORS["muted"],
    "ytick.color": COLORS["muted"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.5,
}


@contextmanager
def plot_style(overrides: Mapping[str, Any] | None = None) -> Iterator[None]:
    """Context manager applying CellTwin's default style plus ``overrides``."""
    # Matplotlib validates arbitrary rcParam string keys at runtime.
    style: Any = {**DEFAULT_STYLE, **(overrides or {})}
    with plt.rc_context(style):
        yield


def _time_axis(time_s: ArrayLike, unit: TimeUnit = "auto") -> tuple[NDArray[np.float64], str]:
    time = np.asarray(time_s, dtype=float)
    if unit == "auto":
        span = float(np.nanmax(time) - np.nanmin(time)) if time.size else 0.0
        unit = "h" if span > 3 * 3600 else "min" if span > 600 else "s"
    divisor = {"s": 1.0, "min": 60.0, "h": 3600.0}[unit]
    return time / divisor, f"Time [{unit}]"


def plot_time_series(
    data: CyclingData,
    *,
    time_unit: TimeUnit = "auto",
    title: str | None = None,
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Stacked voltage, current and (if recorded) temperature versus time."""
    time, xlabel = _time_axis(data.time_s, time_unit)
    temperature = data.temperature_c
    has_temperature = temperature is not None and np.isfinite(temperature).any()
    rows = 3 if has_temperature else 2
    with plot_style(style):
        fig, axes = plt.subplots(rows, 1, sharex=True, figsize=(7.0, 1.9 * rows + 0.6))
        axes[0].plot(time, data.voltage_v, color=COLORS["measured"])
        axes[0].set_ylabel("Voltage [V]")
        axes[1].plot(time, data.current_a, color=COLORS["measured"])
        axes[1].axhline(0.0, color=COLORS["muted"], linewidth=0.8)
        axes[1].set_ylabel("Current [A]\n(+ discharge)")
        if has_temperature:
            axes[2].plot(time, temperature, color=COLORS["measured"])
            axes[2].set_ylabel("Temperature [°C]")
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(title or _data_title(data))
    return fig


def _data_title(data: CyclingData) -> str:
    label = data.metadata.get("name") or data.source or "Cycling data"
    return f"{label} (synthetic)" if data.metadata.get("synthetic") else str(label)


def plot_simulation(
    result: SimulationResult,
    *,
    time_unit: TimeUnit = "auto",
    title: str = "Thevenin model simulation",
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Current, SOC, terminal/open-circuit voltage and polarization voltage versus time."""
    time, xlabel = _time_axis(result.time_s, time_unit)
    with plot_style(style):
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(7.0, 8.0))
        axes[0].plot(time, result.current_a, color=COLORS["measured"])
        axes[0].axhline(0.0, color=COLORS["muted"], linewidth=0.8)
        axes[0].set_ylabel("Current [A]\n(+ discharge)")
        axes[1].plot(time, result.soc, color=COLORS["measured"])
        axes[1].set_ylabel("SOC [-]")
        axes[2].plot(time, result.terminal_voltage_v, color=COLORS["measured"], label="Terminal")
        axes[2].plot(
            time, result.ocv_v, color=COLORS["simulated"], linestyle="--", label="Open-circuit"
        )
        axes[2].set_ylabel("Voltage [V]")
        axes[2].legend(loc="best")
        axes[3].plot(time, 1e3 * result.polarization_voltage_v, color=COLORS["measured"])
        axes[3].set_ylabel("Polarization\nvoltage [mV]")
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(title)
    return fig


def plot_soc(
    time_s: ArrayLike,
    soc: ArrayLike,
    *,
    time_unit: TimeUnit = "auto",
    ax: Axes | None = None,
    title: str | None = "State of charge",
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """State of charge versus time."""
    time, xlabel = _time_axis(time_s, time_unit)
    with plot_style(style):
        fig, ax = _figure_and_axes(ax, (7.0, 3.0))
        ax.plot(time, np.asarray(soc, dtype=float), color=COLORS["measured"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("SOC [-]")
        if title:
            ax.set_title(title)
    return fig


def plot_voltage_comparison(
    time_s: ArrayLike,
    measured_v: ArrayLike,
    simulated_v: ArrayLike,
    *,
    time_unit: TimeUnit = "auto",
    title: str = "Measured vs simulated terminal voltage",
    residual_panel: bool = True,
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Measured and simulated voltage, with residuals (simulated - measured) below."""
    time, xlabel = _time_axis(time_s, time_unit)
    measured = np.asarray(measured_v, dtype=float)
    simulated = np.asarray(simulated_v, dtype=float)
    with plot_style(style):
        if residual_panel:
            fig, (ax, ax_res) = plt.subplots(
                2, 1, sharex=True, figsize=(7.0, 4.8), gridspec_kw={"height_ratios": [2.2, 1]}
            )
        else:
            fig, ax = plt.subplots(figsize=(7.0, 3.4))
        ax.plot(time, measured, color=COLORS["measured"], label="Measured")
        ax.plot(time, simulated, color=COLORS["simulated"], linestyle="--", label="Simulated")
        ax.set_ylabel("Voltage [V]")
        ax.legend(loc="best")
        ax.set_title(title)
        if residual_panel:
            residual_mv = 1e3 * (simulated - measured)
            ax_res.plot(time, residual_mv, color=COLORS["measured"], linewidth=0.9)
            ax_res.axhline(0.0, color=COLORS["muted"], linewidth=0.8)
            ax_res.set_ylabel("Residual [mV]")
            ax_res.set_xlabel(xlabel)
            rmse = np.sqrt(np.nanmean(residual_mv**2))
            ax_res.text(
                0.99,
                0.95,
                f"RMSE {rmse:.2f} mV",
                transform=ax_res.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color=COLORS["ink"],
            )
        else:
            ax.set_xlabel(xlabel)
    return fig


def plot_residuals(
    time_s: ArrayLike,
    measured_v: ArrayLike,
    simulated_v: ArrayLike,
    *,
    time_unit: TimeUnit = "auto",
    bins: int = 50,
    title: str = "Voltage residuals (simulated - measured)",
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Residuals versus time and their histogram.

    Structure in the time trace (drift, spikes at current steps) points to model-form
    error; white, Gaussian-looking residuals are consistent with measurement noise.
    """
    time, xlabel = _time_axis(time_s, time_unit)
    residual_mv = 1e3 * (np.asarray(simulated_v, float) - np.asarray(measured_v, float))
    finite = residual_mv[np.isfinite(residual_mv)]
    with plot_style(style):
        fig, (ax_t, ax_h) = plt.subplots(
            1, 2, figsize=(8.0, 3.2), gridspec_kw={"width_ratios": [2.4, 1]}
        )
        ax_t.plot(time, residual_mv, color=COLORS["measured"], linewidth=0.8)
        ax_t.axhline(0.0, color=COLORS["muted"], linewidth=0.8)
        ax_t.set_xlabel(xlabel)
        ax_t.set_ylabel("Residual [mV]")
        ax_h.hist(finite, bins=bins, color=COLORS["measured"], edgecolor="white", linewidth=0.5)
        ax_h.set_xlabel("Residual [mV]")
        ax_h.set_ylabel("Count")
        fig.suptitle(title)
    return fig


def plot_capacity_vs_cycle(
    stats: pd.DataFrame,
    *,
    columns: tuple[str, ...] = ("discharge_capacity_ah", "charge_capacity_ah"),
    ax: Axes | None = None,
    title: str = "Capacity vs cycle number",
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Capacity per cycle from :func:`celltwin.data.cycle_statistics`."""
    labels = {"discharge_capacity_ah": "Discharge", "charge_capacity_ah": "Charge"}
    colors = [COLORS["measured"], COLORS["simulated"], COLORS["auxiliary"]]
    markers = ["o", "s", "^"]
    with plot_style(style):
        fig, ax = _figure_and_axes(ax, (6.0, 3.4))
        for k, column in enumerate(columns):
            if column not in stats.columns:
                raise ValueError(f"Column {column!r} not in statistics table.")
            ax.plot(
                stats["cycle_number"],
                stats[column],
                marker=markers[k % 3],
                markersize=6,
                color=colors[k % 3],
                label=labels.get(column, column),
            )
        ax.set_xlabel("Cycle number")
        ax.set_ylabel("Capacity [Ah]")
        ax.set_title(title)
        if len(columns) > 1:
            ax.legend(loc="best")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def plot_ocv_curve(
    ocv: OCVCurve,
    *,
    ax: Axes | None = None,
    show_points: bool = True,
    title: str | None = None,
    style: Mapping[str, Any] | None = None,
) -> Figure:
    """Open-circuit voltage versus SOC, with tabulated breakpoints."""
    grid = np.linspace(ocv.soc_min, ocv.soc_max, 400)
    with plot_style(style):
        fig, ax = _figure_and_axes(ax, (5.5, 3.6))
        ax.plot(
            grid, ocv(grid), color=COLORS["measured"], label=f"{ocv.interpolation} interpolant"
        )
        if show_points:
            ax.plot(
                ocv.soc,
                ocv.voltage_v,
                linestyle="none",
                marker="o",
                markersize=3.5,
                color=COLORS["simulated"],
                label="Breakpoints",
            )
            ax.legend(loc="lower right")
        ax.set_xlabel("State of charge [-]")
        ax.set_ylabel("Open-circuit voltage [V]")
        ax.set_title(title or ocv.name or "OCV-SOC curve")
    return fig


def _figure_and_axes(ax: Axes | None, size: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.get_figure(), ax  # type: ignore[return-value]
    fig, new_ax = plt.subplots(figsize=size)
    return fig, new_ax
