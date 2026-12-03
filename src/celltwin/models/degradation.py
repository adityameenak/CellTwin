r"""Semi-empirical ageing model: capacity fade or resistance growth.

A fraction :math:`L` (capacity lost, or relative resistance increase) is the sum of a
**calendar** part driven by time and a **cycle** part driven by charge throughput. Under
constant conditions each part is a power law,

.. math:: L_{cal} = k_{cal}\,t^{z_{cal}}, \qquad L_{cyc} = k_{cyc}\,A^{z_{cyc}}

with :math:`t` in days and :math:`A` the discharge throughput in Ah. The rates depend on
temperature (Arrhenius), and optionally on SOC (calendar) and C-rate (cycle):

.. math::

   k_{cal} = k_{cal}^{ref}\exp\!\left[-\frac{E_{cal}}{R}\left(\frac1T-\frac1{T_{ref}}\right)
             + \alpha\,(z - 0.5)\right], \quad
   k_{cyc} = k_{cyc}^{ref}\exp\!\left[-\frac{E_{cyc}}{R}\left(\frac1T-\frac1{T_{ref}}\right)
             + \beta\,(c - 1)\right]

When conditions change, the loss already accumulated is carried over: each part obeys
:math:`L^{1/z} = \sum_i k_i^{1/z}\,\Delta x_i`, which reduces to the power law under
constant conditions.

Origin of the forms: :math:`t^{1/2}` calendar fade is the usual description of
diffusion-limited film growth (see e.g. M. Broussely et al., "Aging mechanism in Li ion
cells and calendar life predictions", *J. Power Sources* 97-98, 13-21, 2001); a power
law in throughput with Arrhenius temperature dependence has been widely used since
J. Wang et al., "Cycle-life model for graphite-LiFePO4 cells", *J. Power Sources*
196(8), 3942-3948, 2011, doi:10.1016/j.jpowsour.2010.11.134.

These are **empirical** laws, not mechanisms. They have no knee, no recovery after rest,
and nothing that predicts a change of regime; parameters apply to the cell type and
conditions they were fitted on.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import ParameterError
from celltwin.models.electrical import CircuitParameters, SOCDependentParameters
from celltwin.models.temperature import GAS_CONSTANT, TemperatureDependentParameters
from celltwin.utils.units import KELVIN_OFFSET


@dataclass(frozen=True)
class AgeingParameters:
    """Parameters of the ageing law; a rate of zero switches that part off.

    Attributes
    ----------
    calendar_rate, cycle_rate
        Loss fraction after one day, or one Ah of throughput, at reference conditions.
    calendar_exponent, cycle_exponent
        Power-law exponents.
    calendar_activation_energy_kj_per_mol, cycle_activation_energy_kj_per_mol
        Arrhenius activation energies.
    calendar_soc_coefficient
        :math:`\\alpha`, per unit SOC.
    cycle_c_rate_coefficient
        :math:`\\beta`, per unit C-rate.
    reference_temperature_c
        Temperature at which the rates are given.
    """

    calendar_rate: float = 0.0
    calendar_exponent: float = 0.5
    calendar_activation_energy_kj_per_mol: float = 0.0
    calendar_soc_coefficient: float = 0.0
    cycle_rate: float = 0.0
    cycle_exponent: float = 0.5
    cycle_activation_energy_kj_per_mol: float = 0.0
    cycle_c_rate_coefficient: float = 0.0
    reference_temperature_c: float = 25.0

    def __post_init__(self) -> None:
        for f in fields(self):
            if not np.isfinite(getattr(self, f.name)):
                raise ParameterError(f"{f.name} must be finite.")
        for name in ("calendar_rate", "cycle_rate"):
            if getattr(self, name) < 0.0:
                raise ParameterError(f"{name} must not be negative.")
        for name in ("calendar_exponent", "cycle_exponent"):
            if not getattr(self, name) > 0.0:
                raise ParameterError(f"{name} must be positive.")
        if not self.reference_temperature_c > -KELVIN_OFFSET:
            raise ParameterError("reference_temperature_c must be above 0 K.")

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save as versioned JSON; refuses to overwrite unless asked."""
        from celltwin.core.persistence import save_values  # core imports the models

        return save_values(self, "celltwin.ageing", path, overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> AgeingParameters:
        """Read parameters written by :meth:`save`."""
        from celltwin.core.persistence import load_values

        return load_values(cls, "celltwin.ageing", path)

    def with_values(self, **changes: float) -> AgeingParameters:
        """Copy with some values replaced."""
        return replace(self, **changes)


@dataclass(frozen=True)
class UsageProfile:
    """What a cell did, as consecutive intervals.

    Attributes
    ----------
    duration_days
        Length of each interval.
    throughput_ah
        Discharge throughput in each interval [Ah].
    temperature_c
        Representative cell temperature of each interval [degC].
    soc
        Representative SOC; needed if the model has a SOC coefficient.
    c_rate
        Representative discharge C-rate; needed if the model has a C-rate coefficient.
    """

    duration_days: NDArray[np.float64]
    throughput_ah: NDArray[np.float64]
    temperature_c: NDArray[np.float64]
    soc: NDArray[np.float64] | None = None
    c_rate: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        given = {f.name: getattr(self, f.name) for f in fields(self)}
        arrays = {
            name: np.atleast_1d(np.asarray(value, dtype=float))
            for name, value in given.items()
            if value is not None
        }
        try:
            broadcast = np.broadcast_arrays(*arrays.values())
        except ValueError as error:
            raise ParameterError("Usage columns must have equal length.") from error
        columns = {name: np.array(v) for name, v in zip(arrays, broadcast, strict=True)}
        for name, values in columns.items():
            if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
                raise ParameterError(f"{name} must be a non-empty finite 1-D sequence.")
        for name in ("duration_days", "throughput_ah", "c_rate"):
            if name in columns and np.any(columns[name] < 0.0):
                raise ParameterError(f"{name} must not be negative.")
        if np.any(columns["temperature_c"] <= -KELVIN_OFFSET):
            raise ParameterError("temperature_c must be above 0 K.")
        if "soc" in columns and np.any((columns["soc"] < 0.0) | (columns["soc"] > 1.0)):
            raise ParameterError("soc must lie in [0, 1].")
        for name, values in columns.items():
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @classmethod
    def from_arrays(
        cls,
        duration_days: ArrayLike,
        throughput_ah: ArrayLike,
        temperature_c: ArrayLike,
        *,
        soc: ArrayLike | None = None,
        c_rate: ArrayLike | None = None,
    ) -> UsageProfile:
        """Build and validate a profile; scalars are repeated to the common length."""
        return cls(
            duration_days,  # type: ignore[arg-type]  # converted by __post_init__
            throughput_ah,  # type: ignore[arg-type]
            temperature_c,  # type: ignore[arg-type]
            soc=soc,  # type: ignore[arg-type]
            c_rate=c_rate,  # type: ignore[arg-type]
        )

    def __len__(self) -> int:
        return int(self.duration_days.size)

    def append(self, other: UsageProfile) -> UsageProfile:
        """This profile followed by ``other``."""

        def join(
            first: NDArray[np.float64] | None, second: NDArray[np.float64] | None, name: str
        ) -> NDArray[np.float64] | None:
            if (first is None) != (second is None):
                raise ParameterError(f"Both profiles or neither must give {name}.")
            if first is None or second is None:
                return None
            return np.concatenate((first, second))

        return UsageProfile.from_arrays(
            np.concatenate((self.duration_days, other.duration_days)),
            np.concatenate((self.throughput_ah, other.throughput_ah)),
            np.concatenate((self.temperature_c, other.temperature_c)),
            soc=join(self.soc, other.soc, "soc"),
            c_rate=join(self.c_rate, other.c_rate, "c_rate"),
        )


@dataclass(frozen=True)
class AgeingTrajectory:
    """Loss fraction at the end of each usage interval."""

    calendar: NDArray[np.float64]
    cycle: NDArray[np.float64]

    @property
    def total(self) -> NDArray[np.float64]:
        """Sum of both parts."""
        return self.calendar + self.cycle

    def to_frame(self) -> pd.DataFrame:
        """Calendar, cycle and total loss per interval."""
        return pd.DataFrame({"calendar": self.calendar, "cycle": self.cycle, "total": self.total})


def _accumulate(
    rate: NDArray[np.float64], exponent: float, step: NDArray[np.float64], initial: float
) -> NDArray[np.float64]:
    """Loss with ``L**(1/z)`` growing by ``rate**(1/z) * step`` per interval."""
    inverse = 1.0 / exponent
    return np.asarray((initial**inverse + np.cumsum(rate**inverse * step)) ** exponent)


def simulate_ageing(
    parameters: AgeingParameters,
    usage: UsageProfile,
    *,
    initial_calendar_loss: float = 0.0,
    initial_cycle_loss: float = 0.0,
) -> AgeingTrajectory:
    """Loss accumulated over a usage profile."""
    for value in (initial_calendar_loss, initial_cycle_loss):
        if not (np.isfinite(value) and value >= 0.0):
            raise ParameterError("Initial losses must be non-negative and finite.")
    kelvin = usage.temperature_c + KELVIN_OFFSET
    shift = 1.0 / kelvin - 1.0 / (parameters.reference_temperature_c + KELVIN_OFFSET)

    def arrhenius(energy_kj_per_mol: float) -> NDArray[np.float64]:
        return np.asarray(np.exp(-1000.0 * energy_kj_per_mol / GAS_CONSTANT * shift))

    calendar_rate = parameters.calendar_rate * arrhenius(
        parameters.calendar_activation_energy_kj_per_mol
    )
    cycle_rate = parameters.cycle_rate * arrhenius(parameters.cycle_activation_energy_kj_per_mol)
    if parameters.calendar_soc_coefficient != 0.0 and parameters.calendar_rate > 0.0:
        if usage.soc is None:
            raise ParameterError("The model depends on SOC; the usage profile gives none.")
        calendar_rate = calendar_rate * np.exp(
            parameters.calendar_soc_coefficient * (usage.soc - 0.5)
        )
    if parameters.cycle_c_rate_coefficient != 0.0 and parameters.cycle_rate > 0.0:
        if usage.c_rate is None:
            raise ParameterError("The model depends on C-rate; the usage profile gives none.")
        factor = np.exp(parameters.cycle_c_rate_coefficient * (usage.c_rate - 1.0))
        cycle_rate = cycle_rate * factor
    return AgeingTrajectory(
        _accumulate(
            calendar_rate,
            parameters.calendar_exponent,
            usage.duration_days,
            initial_calendar_loss,
        ),
        _accumulate(
            cycle_rate, parameters.cycle_exponent, usage.throughput_ah, initial_cycle_loss
        ),
    )


def aged_parameters(
    parameters: CircuitParameters | TemperatureDependentParameters,
    *,
    capacity_loss: float = 0.0,
    resistance_growth: float = 0.0,
) -> CircuitParameters | TemperatureDependentParameters:
    """Circuit parameters of an aged cell, for what-if simulation.

    Capacity is multiplied by ``1 - capacity_loss``. All resistances are multiplied by
    ``1 + resistance_growth`` and the RC capacitances divided by it, keeping the time
    constants; the Butler-Volmer exchange current is divided by it.

    Scaling every resistance alike while time constants and the OCV curve stay fixed is
    an **assumption**, not something the ageing model establishes.
    """
    if not (np.isfinite(capacity_loss) and 0.0 <= capacity_loss < 1.0):
        raise ParameterError("capacity_loss must lie in [0, 1).")
    if not (np.isfinite(resistance_growth) and resistance_growth > -1.0):
        raise ParameterError("resistance_growth must be greater than -1.")
    if isinstance(parameters, TemperatureDependentParameters):
        sets = [
            aged_parameters(p, capacity_loss=capacity_loss, resistance_growth=resistance_growth)
            for p in parameters.parameter_sets
        ]
        return TemperatureDependentParameters(parameters.temperatures_c, sets)  # type: ignore[arg-type]
    factor = 1.0 + resistance_growth
    changes: dict[str, object] = {"capacity_ah": parameters.capacity_ah * (1.0 - capacity_loss)}
    tabulated = isinstance(parameters, SOCDependentParameters)
    for name, scale in (
        ("r0_ohm", factor),
        ("r1_ohm", factor),
        ("r2_ohm", factor),
        ("c1_farad", 1.0 / factor),
        ("c2_farad", 1.0 / factor),
        ("exchange_current_a", 1.0 / factor),
    ):
        value = getattr(parameters, name)
        if value is not None:
            changes[name] = np.asarray(value) * scale if tabulated else float(value) * scale
    return parameters.with_values(**changes)  # type: ignore[arg-type]
