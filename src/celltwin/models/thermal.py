r"""Lumped thermal model and coupled electrothermal simulation.

The cell is one body at temperature :math:`T` with heat capacity :math:`C_{th}`,
exchanging heat with surroundings at :math:`T_{amb}` through a thermal resistance
:math:`R_{th}`:

.. math:: C_{th}\,\frac{dT}{dt} = q + \frac{T_{amb} - T}{R_{th}}

Heat generation follows the general energy balance of Bernardi, Pawlikowski and
Newman, *J. Electrochem. Soc.* 132(1), 5-12, 1985, doi:10.1149/1.2113792, without its
mixing and phase-change terms. With positive current on discharge,

.. math:: q = I\,(U(z) - V) - I\,T_K\,\frac{\partial U}{\partial T}

where :math:`U(z)` is the open-circuit voltage at the present SOC, :math:`V` the terminal
voltage and :math:`T_K` the absolute temperature. The first term is the irreversible
heat of all overpotentials (including hysteresis); the second is the reversible
(entropic) heat. The entropy coefficient :math:`\partial U/\partial T` is zero unless
given: CellTwin has no data to supply one.

The heat balance has the form of an RC branch, so it is integrated with the same exact
discrete-time solution as the electrical model.

Limitations: one temperature for the whole cell (no core-to-surface gradient),
constant :math:`C_{th}` and :math:`R_{th}` (the latter depends on the cooling
arrangement), and no heat from side reactions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import ParameterError
from celltwin.models.electrical import (
    CurrentInterpolation,
    LimitAction,
    SimulationResult,
    TheveninModel,
    integrate_polarization,
)
from celltwin.utils.arrays import validate_time_current
from celltwin.utils.units import KELVIN_OFFSET


@dataclass(frozen=True)
class ThermalParameters:
    """Lumped thermal parameters of a cell in a given cooling arrangement.

    Attributes
    ----------
    heat_capacity_j_per_k
        Heat capacity of the cell, :math:`C_{th}` [J/K].
    thermal_resistance_k_per_w
        Resistance to the surroundings, :math:`R_{th}` [K/W].
    entropy_coefficient_v_per_k
        :math:`dU/dT` [V/K]: a number, or one value per entry of
        ``entropy_soc_breakpoints`` (interpolated linearly, held beyond the ends).
    entropy_soc_breakpoints
        SOC values of a tabulated entropy coefficient.
    """

    heat_capacity_j_per_k: float
    thermal_resistance_k_per_w: float
    entropy_coefficient_v_per_k: float | tuple[float, ...] = 0.0
    entropy_soc_breakpoints: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("heat_capacity_j_per_k", "thermal_resistance_k_per_w"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0.0):
                raise ParameterError(f"{name} must be positive and finite; got {value!r}.")
        entropy = np.asarray(self.entropy_coefficient_v_per_k, dtype=float)
        if not np.all(np.isfinite(entropy)):
            raise ParameterError("entropy_coefficient_v_per_k must be finite.")
        if self.entropy_soc_breakpoints is None:
            if entropy.ndim != 0:
                raise ParameterError(
                    "A tabulated entropy coefficient needs entropy_soc_breakpoints."
                )
        else:
            points = np.asarray(self.entropy_soc_breakpoints, dtype=float)
            if points.ndim != 1 or points.size < 2 or entropy.shape != points.shape:
                raise ParameterError(
                    "entropy_soc_breakpoints and the entropy coefficient must be equally "
                    "long 1-D sequences with at least two values."
                )
            if not (np.all(np.isfinite(points)) and np.all(np.diff(points) > 0)):
                raise ParameterError("entropy_soc_breakpoints must be strictly increasing.")
            object.__setattr__(self, "entropy_soc_breakpoints", tuple(points.tolist()))
            object.__setattr__(self, "entropy_coefficient_v_per_k", tuple(entropy.tolist()))

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save as versioned JSON; refuses to overwrite unless asked."""
        from celltwin.core.persistence import save_values  # core imports the models

        return save_values(self, "celltwin.thermal", path, overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> ThermalParameters:
        """Read parameters written by :meth:`save`."""
        from celltwin.core.persistence import load_values

        return load_values(cls, "celltwin.thermal", path)

    @property
    def time_constant_s(self) -> float:
        """Thermal time constant :math:`R_{th} C_{th}` [s]."""
        return self.heat_capacity_j_per_k * self.thermal_resistance_k_per_w

    def entropy_at(self, soc: ArrayLike) -> NDArray[np.float64]:
        """Entropy coefficient [V/K] at the given SOC."""
        z = np.asarray(soc, dtype=float)
        if self.entropy_soc_breakpoints is None:
            return np.full(z.shape, float(self.entropy_coefficient_v_per_k))  # type: ignore[arg-type]
        return np.asarray(
            np.interp(z, self.entropy_soc_breakpoints, self.entropy_coefficient_v_per_k),
            dtype=float,
        )


def heat_generation_w(
    current_a: ArrayLike,
    voltage_v: ArrayLike,
    ocv_v: ArrayLike,
    *,
    temperature_c: ArrayLike | None = None,
    entropy_coefficient_v_per_k: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Heat generation rate [W] from current, terminal voltage and open-circuit voltage.

    ``temperature_c`` is needed only for a non-zero entropy coefficient. NaN inputs give
    NaN heat.
    """
    current = np.asarray(current_a, dtype=float)
    heat = current * (np.asarray(ocv_v, dtype=float) - np.asarray(voltage_v, dtype=float))
    entropy = np.asarray(entropy_coefficient_v_per_k, dtype=float)
    if np.any(entropy != 0.0):
        if temperature_c is None:
            raise ParameterError("temperature_c is required for the entropic heat term.")
        kelvin = np.asarray(temperature_c, dtype=float) + KELVIN_OFFSET
        heat = heat - current * kelvin * entropy
    return np.asarray(heat, dtype=float)


def _per_sample_ambient(ambient_c: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Ambient temperature as one finite value per sample."""
    given = np.asarray(ambient_c, dtype=float)
    if given.ndim != 0 and given.shape != shape:
        raise ParameterError("ambient_c must be a number or one value per sample.")
    if not np.all(np.isfinite(given)):
        raise ParameterError("ambient_c contains non-finite values.")
    return np.array(np.broadcast_to(given, shape))


def simulate_temperature(
    time_s: ArrayLike,
    heat_w: ArrayLike,
    parameters: ThermalParameters,
    *,
    ambient_c: ArrayLike,
    initial_temperature_c: float | None = None,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """Cell temperature [degC] for a given heat input.

    Parameters
    ----------
    time_s, heat_w
        Sample times [s] and heat generation rate [W] at each sample.
    parameters
        Thermal parameters.
    ambient_c
        Surrounding temperature [degC], a number or one value per sample.
    initial_temperature_c
        Cell temperature at the first sample; defaults to the first ambient value.
    interpolation
        ``"zoh"`` holds heat and ambient over each interval; ``"linear"`` ramps them.
    """
    time, heat = validate_time_current(time_s, heat_w, min_samples=1)
    ambient = _per_sample_ambient(ambient_c, time.shape)
    start = float(ambient[0] if initial_temperature_c is None else initial_temperature_c)
    if not np.isfinite(start):
        raise ParameterError("initial_temperature_c must be finite.")
    resistance = parameters.thermal_resistance_k_per_w
    # C dT/dt = q + Tamb/R - T/R: the RC-branch equation with T as the "voltage"
    return integrate_polarization(
        time,
        heat + ambient / resistance,
        resistance,
        parameters.heat_capacity_j_per_k,
        start,
        interpolation,
    )


@dataclass
class ElectroThermalResult:
    """Output of :meth:`ElectroThermalModel.simulate`.

    ``electrical`` was simulated with ``temperature_c``, and ``temperature_c`` follows
    from its voltage to within the solver tolerance.
    """

    electrical: SimulationResult
    temperature_c: NDArray[np.float64]
    heat_w: NDArray[np.float64]
    iterations: int

    def to_frame(self) -> pd.DataFrame:
        """Time series of the electrical result with temperature and heat."""
        frame = self.electrical.to_frame()
        frame["temperature_c"] = self.temperature_c
        frame["heat_w"] = self.heat_w
        return frame


class ElectroThermalModel:
    """Equivalent-circuit model and thermal model solved together.

    Parameters
    ----------
    electrical
        The circuit model. Temperature affects it if its parameters are
        temperature-dependent or contain a Butler-Volmer or concentration term.
    thermal
        The thermal parameters.

    Notes
    -----
    The coupled solution is found by iteration: simulate the circuit with a temperature
    profile, compute the heat and the temperature it causes, and repeat until the profile
    stops changing. The capacity of temperature-dependent parameters is taken at the
    initial temperature, as in :class:`~celltwin.models.TheveninModel`.
    """

    def __init__(self, electrical: TheveninModel, thermal: ThermalParameters) -> None:
        self.electrical = electrical
        self.thermal = thermal

    def simulate(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        initial_soc: float,
        *,
        ambient_c: ArrayLike,
        initial_temperature_c: float | None = None,
        initial_polarization_v: float | ArrayLike = 0.0,
        initial_hysteresis: float = 0.0,
        on_limit: LimitAction = "warn",
        tolerance_c: float = 1e-3,
        max_iterations: int = 50,
    ) -> ElectroThermalResult:
        """Predict voltage and temperature for a current profile.

        ``tolerance_c`` is the largest temperature change between the last two
        iterations. ``on_limit`` acts on the converged solution; ``"stop"`` is not
        supported. Raises ``ParameterError`` if SOC leaves the OCV curve (no heat can be
        computed there) or the iteration does not converge.
        """
        if on_limit == "stop":
            raise ParameterError("on_limit='stop' is not supported for coupled simulation.")
        if not tolerance_c > 0.0 or max_iterations < 1:
            raise ParameterError("tolerance_c and max_iterations must be positive.")
        time, current = validate_time_current(time_s, current_a, min_samples=1)
        ambient = _per_sample_ambient(ambient_c, time.shape)
        start = float(ambient[0] if initial_temperature_c is None else initial_temperature_c)
        temperature = np.full(time.size, start)
        interpolation = self.electrical.current_interpolation
        keywords: dict[str, Any] = {
            "initial_polarization_v": initial_polarization_v,
            "initial_hysteresis": initial_hysteresis,
        }
        for iteration in range(1, max_iterations + 1):
            result = self.electrical.simulate(
                time,
                current,
                initial_soc,
                on_limit="ignore",
                temperature_c=temperature,
                **keywords,
            )
            if not np.all(np.isfinite(result.terminal_voltage_v)):
                raise ParameterError(
                    "The voltage is undefined for part of the profile (SOC outside the OCV "
                    "curve, or the limiting current sustained); no heat can be computed."
                )
            heat = heat_generation_w(
                current,
                result.terminal_voltage_v,
                result.ocv_v,
                temperature_c=temperature,
                entropy_coefficient_v_per_k=self.thermal.entropy_at(result.soc),
            )
            updated = simulate_temperature(
                time,
                heat,
                self.thermal,
                ambient_c=ambient,
                initial_temperature_c=start,
                interpolation=interpolation,
            )
            change = float(np.max(np.abs(updated - temperature)))
            if change <= tolerance_c:
                if on_limit != "ignore":
                    result = self.electrical.simulate(
                        time,
                        current,
                        initial_soc,
                        on_limit=on_limit,
                        temperature_c=temperature,
                        **keywords,
                    )
                return ElectroThermalResult(result, temperature, heat, iteration)
            temperature = updated
        raise ParameterError(
            f"The electrothermal iteration did not converge in {max_iterations} iterations "
            f"(last change {change:.3g} K)."
        )
