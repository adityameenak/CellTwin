r"""Temperature-dependent Thevenin parameters.

Representation
--------------
:class:`TemperatureDependentParameters` holds one calibrated parameter set per
temperature: :class:`~celltwin.models.TheveninParameters` or
:class:`~celltwin.models.SOCDependentParameters`, all with the same structure (number
of RC branches, hysteresis, and SOC breakpoints). Between calibration temperatures,
every positive parameter is interpolated **linearly in ln(p) versus 1/T** (T in kelvin):

.. math::

    \ln p(T) = (1 - w)\,\ln p_i + w\,\ln p_{i+1}, \qquad
    w = \frac{1/T - 1/T_i}{1/T_{i+1} - 1/T_i}

This is piecewise **Arrhenius** interpolation. It reproduces the calibrated values
exactly, and between neighbouring temperatures it follows
:math:`p \propto \exp(E_a / (R T))` with the local activation energy implied by the
two neighbours, which is the expected form for thermally activated processes such as
charge transfer and ionic conduction. Outside the calibrated range the end values are
held (no extrapolation).

Use in simulation
-----------------
:meth:`celltwin.models.TheveninModel.simulate` takes the measured cell temperature
``temperature_c`` (one value per sample) when the parameters are temperature
dependent. Circuit elements and hysteresis parameters then follow the instantaneous
temperature: R0 at each sample, R/C branches and the hysteresis rate at each interval
midpoint. That captures self-heating within a test. The capacity, which defines the
SOC scale, is interpolated linearly in temperature at the **first** sample and held
for the whole simulation. The OCV curve passed to the model applies unchanged, so pass
the curve measured at (or interpolated to) the test's ambient temperature.

This is a temperature-*scheduled* electrical model: temperature is an input, not a
state. A thermal model that predicts temperature is a separate roadmap item.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import ParameterError
from celltwin.models.electrical import (
    PARAMETER_ATTRIBUTES,
    CircuitParameters,
    SOCDependentParameters,
    TheveninParameters,
)
from celltwin.utils.units import KELVIN_OFFSET

GAS_CONSTANT = 8.314462618
"""Molar gas constant [J mol^-1 K^-1]."""


@dataclass(frozen=True)
class TemperatureValues:
    """Parameter values at given SOC/temperature points (arrays, or None if absent)."""

    r0_ohm: NDArray[np.float64]
    r1_ohm: NDArray[np.float64]
    c1_farad: NDArray[np.float64]
    r2_ohm: NDArray[np.float64] | None
    c2_farad: NDArray[np.float64] | None
    hysteresis_v: NDArray[np.float64] | None
    hysteresis_rate: NDArray[np.float64] | None
    exchange_current_a: NDArray[np.float64] | None = None
    limiting_current_a: NDArray[np.float64] | None = None
    diffusion_time_s: NDArray[np.float64] | None = None


def _structure(parameters: CircuitParameters) -> tuple[Any, ...]:
    breakpoints = (
        tuple(parameters.soc_breakpoints.tolist())
        if isinstance(parameters, SOCDependentParameters)
        else None
    )
    return (
        type(parameters).__name__,
        parameters.n_rc,
        parameters.has_hysteresis,
        parameters.has_charge_transfer,
        parameters.has_concentration,
        breakpoints,
    )


class TemperatureDependentParameters:
    """Thevenin parameters calibrated at several temperatures (Arrhenius interpolation).

    Parameters
    ----------
    temperatures_c
        Calibration temperatures [degC], strictly increasing (at least two). Use the
        *cell* temperature during calibration (e.g. its mean over the calibration test)
        rather than the chamber set point where they differ.
    parameters
        One parameter set per temperature, all of the same type and structure.

    Notes
    -----
    Capacities may differ between temperatures (low-temperature capacity is usually
    lower). They are interpolated linearly in temperature and evaluated once per
    simulation, at the initial temperature.
    """

    def __init__(self, temperatures_c: ArrayLike, parameters: Sequence[CircuitParameters]) -> None:
        temperatures = np.asarray(temperatures_c, dtype=float)
        if temperatures.ndim != 1 or temperatures.size < 2:
            raise ParameterError("At least two calibration temperatures are required.")
        if not np.all(np.isfinite(temperatures)) or np.any(temperatures <= -KELVIN_OFFSET):
            raise ParameterError("Calibration temperatures must be finite and above 0 K.")
        if np.any(np.diff(temperatures) <= 0):
            raise ParameterError("Calibration temperatures must be strictly increasing.")
        sets = list(parameters)
        if len(sets) != temperatures.size:
            raise ParameterError(
                f"{len(sets)} parameter sets for {temperatures.size} temperatures."
            )
        if not all(isinstance(p, TheveninParameters | SOCDependentParameters) for p in sets):
            raise ParameterError("Each set must be TheveninParameters or SOCDependentParameters.")
        reference = _structure(sets[0])
        if any(_structure(p) != reference for p in sets[1:]):
            raise ParameterError(
                "All parameter sets must share type, number of RC branches, optional terms and "
                "SOC breakpoints."
            )
        self.temperatures_c = temperatures
        self.temperatures_c.setflags(write=False)
        self.parameter_sets: tuple[CircuitParameters, ...] = tuple(sets)
        self._inverse_kelvin = 1.0 / (temperatures + KELVIN_OFFSET)

    # ------------------------------------------------------------------ structure
    @property
    def n_rc(self) -> int:
        """Number of RC branches (1 or 2)."""
        return self.parameter_sets[0].n_rc

    @property
    def has_hysteresis(self) -> bool:
        """True if the hysteresis model is active."""
        return self.parameter_sets[0].has_hysteresis

    @property
    def has_charge_transfer(self) -> bool:
        """True if the Butler-Volmer charge-transfer term is active."""
        return self.parameter_sets[0].has_charge_transfer

    @property
    def has_concentration(self) -> bool:
        """True if the concentration overpotential is active."""
        return self.parameter_sets[0].has_concentration

    @property
    def needs_temperature(self) -> bool:
        """Always True: temperature-dependent parameters follow the cell temperature."""
        return True

    @property
    def symbols(self) -> tuple[str, ...]:
        """Symbols of the parameters present."""
        return self.parameter_sets[0].symbols

    @property
    def capacities_ah(self) -> NDArray[np.float64]:
        """Capacity of each calibration set [Ah]."""
        return np.array([p.capacity_ah for p in self.parameter_sets])

    # ------------------------------------------------------------------ evaluation
    def _weights(
        self, temperature_c: NDArray[np.float64]
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Neighbour index and weight in 1/T (ascending temperature order), end values held."""
        x = 1.0 / (
            np.clip(temperature_c, self.temperatures_c[0], self.temperatures_c[-1]) + KELVIN_OFFSET
        )
        # 1/T decreases with T: index in ascending-temperature order
        index = np.clip(
            np.searchsorted(-self._inverse_kelvin, -x, side="right") - 1,
            0,
            self.temperatures_c.size - 2,
        )
        x0, x1 = self._inverse_kelvin[index], self._inverse_kelvin[index + 1]
        return index, np.clip((x - x0) / (x1 - x0), 0.0, 1.0)

    def capacity_at(self, temperature_c: float) -> float:
        """Capacity [Ah] interpolated linearly in temperature (end values held)."""
        return float(np.interp(temperature_c, self.temperatures_c, self.capacities_ah))

    def evaluate(self, soc: ArrayLike, temperature_c: ArrayLike) -> TemperatureValues:
        """Parameter values at paired SOC and temperature points (same shape)."""
        s = np.asarray(soc, dtype=float)
        t = np.broadcast_to(np.asarray(temperature_c, dtype=float), s.shape)
        if not np.all(np.isfinite(t)):
            raise ParameterError("Temperature contains non-finite values.")
        index, weight = self._weights(t)
        per_set = [p.at_soc(s) for p in self.parameter_sets]

        def combine(get) -> NDArray[np.float64] | None:  # type: ignore[no-untyped-def]
            stack = [get(i) for i in range(len(self.parameter_sets))]
            if stack[0] is None:
                return None
            logs = np.log(np.stack([np.broadcast_to(v, s.shape) for v in stack]))
            low = np.take_along_axis(logs, index[None, ...], axis=0)[0]
            high = np.take_along_axis(logs, (index + 1)[None, ...], axis=0)[0]
            return np.exp((1.0 - weight) * low + weight * high)

        def scalar(name: str):  # type: ignore[no-untyped-def]
            return lambda i: (
                None
                if getattr(self.parameter_sets[i], name) is None
                else np.full(s.shape, getattr(self.parameter_sets[i], name))
            )

        return TemperatureValues(
            r0_ohm=combine(lambda i: per_set[i].r0_ohm),  # type: ignore[arg-type]
            r1_ohm=combine(lambda i: per_set[i].r1_ohm),  # type: ignore[arg-type]
            c1_farad=combine(lambda i: per_set[i].c1_farad),  # type: ignore[arg-type]
            r2_ohm=combine(lambda i: per_set[i].r2_ohm),
            c2_farad=combine(lambda i: per_set[i].c2_farad),
            hysteresis_v=combine(scalar("hysteresis_v")),
            hysteresis_rate=combine(scalar("hysteresis_rate")),
            exchange_current_a=combine(scalar("exchange_current_a")),
            limiting_current_a=combine(scalar("limiting_current_a")),
            diffusion_time_s=combine(scalar("diffusion_time_s")),
        )

    def at_temperature(self, temperature_c: float) -> CircuitParameters:
        """Isothermal parameter set at one temperature (same type as the calibration sets)."""
        first = self.parameter_sets[0]
        capacity = self.capacity_at(temperature_c)
        if isinstance(first, SOCDependentParameters):
            soc = first.soc_breakpoints
            values = self.evaluate(soc, np.full(soc.shape, temperature_c))
            return SOCDependentParameters(
                soc,
                values.r0_ohm,
                values.r1_ohm,
                values.c1_farad,
                capacity_ah=capacity,
                r2_ohm=values.r2_ohm,
                c2_farad=values.c2_farad,
                hysteresis_v=None
                if values.hysteresis_v is None
                else float(values.hysteresis_v[0]),
                hysteresis_rate=(
                    None if values.hysteresis_rate is None else float(values.hysteresis_rate[0])
                ),
                exchange_current_a=(
                    None
                    if values.exchange_current_a is None
                    else float(values.exchange_current_a[0])
                ),
                limiting_current_a=(
                    None
                    if values.limiting_current_a is None
                    else float(values.limiting_current_a[0])
                ),
                diffusion_time_s=(
                    None if values.diffusion_time_s is None else float(values.diffusion_time_s[0])
                ),
            )
        values = self.evaluate(np.zeros(1), np.full(1, temperature_c))

        def one(array: NDArray[np.float64] | None) -> float | None:
            return None if array is None else float(array[0])

        return TheveninParameters(
            r0_ohm=one(values.r0_ohm),  # type: ignore[arg-type]
            r1_ohm=one(values.r1_ohm),  # type: ignore[arg-type]
            c1_farad=one(values.c1_farad),  # type: ignore[arg-type]
            capacity_ah=capacity,
            r2_ohm=one(values.r2_ohm),
            c2_farad=one(values.c2_farad),
            hysteresis_v=one(values.hysteresis_v),
            hysteresis_rate=one(values.hysteresis_rate),
            exchange_current_a=one(values.exchange_current_a),
            limiting_current_a=one(values.limiting_current_a),
            diffusion_time_s=one(values.diffusion_time_s),
        )

    def without(self, temperature_c: float) -> TemperatureDependentParameters:
        """Copy with the calibration at ``temperature_c`` removed (for leave-one-out tests)."""
        keep = ~np.isclose(self.temperatures_c, temperature_c)
        if keep.all():
            raise ParameterError(f"No calibration at {temperature_c} degC.")
        return TemperatureDependentParameters(
            self.temperatures_c[keep],
            [p for p, k in zip(self.parameter_sets, keep, strict=True) if k],
        )

    def table(self) -> pd.DataFrame:
        """Scalar parameters per calibration temperature (SOC tables shown as their mean)."""
        rows = []
        for temperature, p in zip(self.temperatures_c, self.parameter_sets, strict=True):
            row: dict[str, float] = {
                "temperature_c": float(temperature),
                "capacity_ah": p.capacity_ah,
            }
            for attribute in PARAMETER_ATTRIBUTES.values():
                value = getattr(p, attribute)
                if value is not None:
                    row[attribute] = float(np.mean(value))
            rows.append(row)
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        kind = type(self.parameter_sets[0]).__name__
        return (
            f"TemperatureDependentParameters({self.temperatures_c.size} temperatures "
            f"{self.temperatures_c[0]:g} to {self.temperatures_c[-1]:g} degC, {kind}, "
            f"{self.n_rc}RC{' + hysteresis' if self.has_hysteresis else ''})"
        )
