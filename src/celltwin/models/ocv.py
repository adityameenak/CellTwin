"""Open-circuit voltage (OCV) as a function of state of charge (SOC).

The OCV-SOC relation is the equilibrium (zero-current, fully relaxed) terminal voltage
of the cell. It is a thermodynamic property of the electrode pair and is normally
measured with a low-rate (e.g. C/20 to C/30) charge/discharge test or by
galvanostatic intermittent titration (GITT) with long rests. CellTwin treats the OCV
curve as a user-supplied input; it does not invent chemistry-specific defaults.

Interpolation
-------------
* ``"pchip"`` (default): piecewise cubic Hermite interpolation. It is shape-preserving
  (no overshoot; monotone data give a monotone curve) and has a continuous first
  derivative, which helps gradient-based parameter estimation.
* ``"linear"``: piecewise-linear interpolation.

Evaluating the curve outside the tabulated SOC range raises an error: CellTwin does
not extrapolate the OCV.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from celltwin.exceptions import CellTwinWarning, ParameterError

OCVInterpolation = Literal["pchip", "linear"]

_DOMAIN_TOLERANCE = 1e-9


class OCVCurve:
    """Tabulated open-circuit voltage versus state of charge.

    Parameters
    ----------
    soc
        State-of-charge breakpoints in [0, 1]; sorted internally, must be unique.
    voltage_v
        Open-circuit voltage [V] at each breakpoint; must be positive and finite.
    interpolation
        ``"pchip"`` (default) or ``"linear"``.
    name
        Optional label, e.g. ``"C/20 pseudo-OCV, 25 degC"``.

    Notes
    -----
    A curve that is not strictly increasing with SOC (e.g. noisy data on a flat LFP
    plateau) can still be used for simulation, but :meth:`inverse` is then unavailable
    because SOC is not a unique function of voltage.
    """

    def __init__(
        self,
        soc: ArrayLike,
        voltage_v: ArrayLike,
        *,
        interpolation: OCVInterpolation = "pchip",
        name: str | None = None,
    ) -> None:
        soc_values = np.asarray(soc, dtype=float)
        voltage_values = np.asarray(voltage_v, dtype=float)
        if soc_values.ndim != 1 or voltage_values.ndim != 1:
            raise ParameterError("soc and voltage_v must be one-dimensional.")
        if soc_values.size != voltage_values.size:
            raise ParameterError("soc and voltage_v must have the same length.")
        if soc_values.size < 2:
            raise ParameterError("An OCV curve needs at least two points.")
        if not (np.all(np.isfinite(soc_values)) and np.all(np.isfinite(voltage_values))):
            raise ParameterError("OCV curve contains non-finite values.")
        if soc_values.min() < 0.0 or soc_values.max() > 1.0:
            raise ParameterError("SOC breakpoints must lie in [0, 1].")
        if np.any(voltage_values <= 0.0):
            raise ParameterError("Open-circuit voltages must be positive.")
        order = np.argsort(soc_values, kind="stable")
        soc_values, voltage_values = soc_values[order], voltage_values[order]
        if np.any(np.diff(soc_values) <= 0.0):
            raise ParameterError("SOC breakpoints must be unique.")
        if interpolation not in ("pchip", "linear"):
            raise ParameterError("interpolation must be 'pchip' or 'linear'.")

        self._soc = soc_values
        self._voltage = voltage_values
        self.interpolation: OCVInterpolation = interpolation
        self.name = name
        self.is_monotonic = bool(np.all(np.diff(voltage_values) > 0.0))
        if not self.is_monotonic:
            warnings.warn(
                "OCV is not strictly increasing with SOC; SOC cannot be inferred from "
                "voltage (OCVCurve.inverse is unavailable).",
                CellTwinWarning,
                stacklevel=2,
            )
        self._pchip = (
            PchipInterpolator(soc_values, voltage_values, extrapolate=False)
            if interpolation == "pchip"
            else None
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_function(
        cls,
        function: Callable[[NDArray[np.float64]], ArrayLike],
        *,
        n_points: int = 101,
        soc_min: float = 0.0,
        soc_max: float = 1.0,
        interpolation: OCVInterpolation = "pchip",
        name: str | None = None,
    ) -> OCVCurve:
        """Tabulate an analytical OCV function on a uniform SOC grid."""
        grid = np.linspace(soc_min, soc_max, n_points)
        return cls(grid, function(grid), interpolation=interpolation, name=name)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        soc_column: str = "soc",
        voltage_column: str = "ocv_v",
        interpolation: OCVInterpolation = "pchip",
        name: str | None = None,
    ) -> OCVCurve:
        """Read an OCV table from a CSV file with SOC (0-1) and voltage [V] columns."""
        frame = pd.read_csv(path)
        missing = [c for c in (soc_column, voltage_column) if c not in frame.columns]
        if missing:
            raise ParameterError(f"Columns {missing} not found in {path}.")
        return cls(
            frame[soc_column].to_numpy(dtype=float),
            frame[voltage_column].to_numpy(dtype=float),
            interpolation=interpolation,
            name=name or str(path),
        )

    # ------------------------------------------------------------------ properties
    @property
    def soc(self) -> NDArray[np.float64]:
        """SOC breakpoints (copy)."""
        return self._soc.copy()

    @property
    def voltage_v(self) -> NDArray[np.float64]:
        """OCV breakpoints [V] (copy)."""
        return self._voltage.copy()

    @property
    def soc_min(self) -> float:
        """Lowest tabulated SOC."""
        return float(self._soc[0])

    @property
    def soc_max(self) -> float:
        """Highest tabulated SOC."""
        return float(self._soc[-1])

    # ------------------------------------------------------------------ evaluation
    def contains(self, soc: ArrayLike) -> NDArray[np.bool_]:
        """Boolean mask: True where ``soc`` lies inside the tabulated domain."""
        values = np.asarray(soc, dtype=float)
        return (values >= self.soc_min - _DOMAIN_TOLERANCE) & (
            values <= self.soc_max + _DOMAIN_TOLERANCE
        )

    def _evaluate(self, soc: NDArray[np.float64]) -> NDArray[np.float64]:
        clipped = np.clip(soc, self.soc_min, self.soc_max)
        if self._pchip is not None:
            return np.asarray(self._pchip(clipped), dtype=float)
        return np.interp(clipped, self._soc, self._voltage)

    def __call__(self, soc: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the OCV [V] at the given SOC value(s).

        Raises
        ------
        ValueError
            If any SOC is NaN or outside ``[soc_min, soc_max]``.
        """
        values = np.asarray(soc, dtype=float)
        if not np.all(self.contains(values)):
            raise ValueError(
                f"SOC outside the OCV domain [{self.soc_min:g}, {self.soc_max:g}] "
                f"(got range {np.nanmin(values):.6g} to {np.nanmax(values):.6g}); "
                "the OCV curve is not extrapolated."
            )
        return self._evaluate(values)

    def evaluate_or_nan(self, soc: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the OCV, returning NaN (undefined) outside the tabulated domain."""
        values = np.asarray(soc, dtype=float)
        result = np.full(values.shape, np.nan)
        inside = self.contains(values)
        result[inside] = self._evaluate(values[inside])
        return result

    def derivative(self, soc: ArrayLike) -> NDArray[np.float64]:
        """Slope dOCV/dSOC [V per unit SOC] at the given SOC value(s)."""
        values = np.asarray(soc, dtype=float)
        if not np.all(self.contains(values)):
            raise ValueError("SOC outside the OCV domain.")
        clipped = np.clip(values, self.soc_min, self.soc_max)
        if self._pchip is not None:
            slope = getattr(self, "_pchip_slope", None)
            if slope is None:  # built once; slope evaluation is on the EKF's hot path
                slope = self._pchip_slope = self._pchip.derivative()
            return np.asarray(slope(clipped), dtype=float)
        slopes = np.diff(self._voltage) / np.diff(self._soc)
        index = np.clip(np.searchsorted(self._soc, clipped, side="right") - 1, 0, slopes.size - 1)
        return slopes[index]

    def inverse(self, voltage_v: ArrayLike) -> NDArray[np.float64] | float:
        """Return the SOC whose OCV equals ``voltage_v``.

        Only meaningful for a relaxed cell (zero current, polarization decayed).

        Raises
        ------
        ValueError
            If the curve is not strictly increasing or the voltage is outside its range.
        """
        if not self.is_monotonic:
            raise ValueError("OCV curve is not strictly increasing; inverse is undefined.")
        values = np.asarray(voltage_v, dtype=float)
        v_low, v_high = float(self._voltage[0]), float(self._voltage[-1])
        if np.any(~np.isfinite(values)) or np.any((values < v_low) | (values > v_high)):
            raise ValueError(
                f"Voltage outside the OCV range [{v_low:.4f}, {v_high:.4f}] V; "
                "SOC cannot be inferred."
            )
        if self._pchip is None:
            result = np.interp(values, self._voltage, self._soc)
        else:
            flat = values.ravel()
            result = np.array(
                [
                    brentq(
                        lambda s, target=target: float(self._evaluate(np.asarray(s))) - target,
                        self.soc_min,
                        self.soc_max,
                        xtol=1e-12,
                    )
                    if v_low < target < v_high
                    else (self.soc_min if target <= v_low else self.soc_max)
                    for target in flat
                ]
            ).reshape(values.shape)
        return float(result) if result.ndim == 0 else result

    def to_frame(self) -> pd.DataFrame:
        """Breakpoints as a DataFrame with columns ``soc`` and ``ocv_v``."""
        return pd.DataFrame({"soc": self._soc, "ocv_v": self._voltage})

    def __repr__(self) -> str:
        label = f", name={self.name!r}" if self.name else ""
        return (
            f"OCVCurve({self._soc.size} points, SOC {self.soc_min:g}-{self.soc_max:g}, "
            f"{self._voltage[0]:.4f}-{self._voltage[-1]:.4f} V, {self.interpolation}{label})"
        )
