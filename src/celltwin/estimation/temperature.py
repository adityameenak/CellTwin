r"""Arrhenius analysis of parameters calibrated at several temperatures.

For thermally activated processes, such as charge transfer or ionic conduction in the
electrolyte, resistances follow

.. math::

    p(T) = p_\mathrm{ref}\,\exp\!\left[\frac{E_a}{R}\left(\frac{1}{T} -
    \frac{1}{T_\mathrm{ref}}\right)\right]

so :math:`\ln p` is linear in :math:`1/T`. :func:`fit_arrhenius` estimates
:math:`p_\mathrm{ref}` and the apparent activation energy :math:`E_a` by linear least
squares on :math:`\ln p`, and reports :math:`R^2` and residuals so that departures from
Arrhenius behaviour are visible.

A positive :math:`E_a` means the parameter decreases with temperature, as expected for
resistances. Parameters that increase with temperature (often capacitances) give a
negative apparent :math:`E_a`. For parameters without an Arrhenius mechanism (e.g. a
lumped capacitance or a hysteresis magnitude), :math:`E_a` is only an empirical
temperature coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import ParameterError
from celltwin.models.temperature import GAS_CONSTANT
from celltwin.utils.units import KELVIN_OFFSET


@dataclass(frozen=True)
class ArrheniusFit:
    """Arrhenius law fitted to a parameter at several temperatures.

    Attributes
    ----------
    reference_value
        Fitted value at the reference temperature (same unit as the input values).
    activation_energy_j_per_mol
        Apparent activation energy :math:`E_a` [J/mol].
    reference_temperature_c
        Reference temperature [degC].
    r_squared
        Coefficient of determination of the fit in ln-space.
    temperatures_c, values
        Data used.
    """

    reference_value: float
    activation_energy_j_per_mol: float
    reference_temperature_c: float
    r_squared: float
    temperatures_c: NDArray[np.float64]
    values: NDArray[np.float64]

    @property
    def activation_energy_kj_per_mol(self) -> float:
        """Apparent activation energy [kJ/mol]."""
        return self.activation_energy_j_per_mol / 1000.0

    def predict(self, temperature_c: ArrayLike) -> NDArray[np.float64]:
        """Arrhenius-law value at the given temperature(s)."""
        inverse = 1.0 / (np.asarray(temperature_c, dtype=float) + KELVIN_OFFSET)
        reference = 1.0 / (self.reference_temperature_c + KELVIN_OFFSET)
        return self.reference_value * np.exp(
            self.activation_energy_j_per_mol / GAS_CONSTANT * (inverse - reference)
        )

    @property
    def relative_residuals(self) -> NDArray[np.float64]:
        """``values / predicted - 1`` at the data temperatures."""
        return self.values / self.predict(self.temperatures_c) - 1.0


def fit_arrhenius(
    temperatures_c: ArrayLike, values: ArrayLike, reference_temperature_c: float = 25.0
) -> ArrheniusFit:
    """Fit an Arrhenius law to positive values measured at several temperatures.

    Parameters
    ----------
    temperatures_c
        Temperatures [degC] (at least two distinct values).
    values
        Positive parameter values at those temperatures.
    reference_temperature_c
        Temperature at which ``reference_value`` is reported [degC].

    Returns
    -------
    ArrheniusFit
    """
    temperature = np.asarray(temperatures_c, dtype=float)
    value = np.asarray(values, dtype=float)
    if temperature.shape != value.shape or temperature.ndim != 1:
        raise ParameterError("temperatures_c and values must be 1-D arrays of equal length.")
    if np.unique(temperature).size < 2:
        raise ParameterError("At least two distinct temperatures are required.")
    if not (np.all(np.isfinite(value)) and np.all(value > 0)):
        raise ParameterError("Arrhenius fitting requires positive, finite values.")
    x = 1.0 / (temperature + KELVIN_OFFSET) - 1.0 / (reference_temperature_c + KELVIN_OFFSET)
    y = np.log(value)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum((y - fitted) ** 2)) / total if total > 0 else 1.0
    return ArrheniusFit(
        reference_value=float(np.exp(intercept)),
        activation_energy_j_per_mol=float(slope * GAS_CONSTANT),
        reference_temperature_c=float(reference_temperature_c),
        r_squared=r_squared,
        temperatures_c=temperature,
        values=value,
    )
