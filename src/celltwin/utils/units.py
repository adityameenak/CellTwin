"""Conversion of experimental quantities to CellTwin's canonical units.

Canonical units
---------------
CellTwin stores every quantity in one fixed unit. Most are SI; three follow battery
engineering convention and are explicitly *not* SI:

=============  =========  ===================================================
Quantity       Unit       Note
=============  =========  ===================================================
time           s          SI
current        A          SI
voltage        V          SI
resistance     Ohm        SI
capacitance    F          SI
charge         Ah         Not SI (SI unit is the coulomb); 1 Ah = 3600 C
energy         Wh         Not SI (SI unit is the joule); 1 Wh = 3600 J
temperature    degC       Not SI (SI unit is the kelvin); T[K] = T[degC] + 273.15
=============  =========  ===================================================

Column names in :class:`celltwin.data.CyclingData` carry the unit as a suffix
(``time_s``, ``current_a``, ``charge_capacity_ah``, ``temperature_c``).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

CANONICAL_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "time": "s",
        "current": "A",
        "voltage": "V",
        "charge": "Ah",
        "energy": "Wh",
        "temperature": "degC",
    }
)

SECONDS_PER_HOUR = 3600.0
"""Seconds per hour; converts A*s to Ah."""

KELVIN_OFFSET = 273.15
"""Offset between kelvin and degrees Celsius."""

_SCALE_FACTORS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "time": {"s": 1.0, "ms": 1e-3, "min": 60.0, "h": 3600.0},
        "current": {"A": 1.0, "mA": 1e-3, "uA": 1e-6},
        "voltage": {"V": 1.0, "mV": 1e-3},
        "charge": {"Ah": 1.0, "mAh": 1e-3, "C": 1.0 / SECONDS_PER_HOUR},
        "energy": {"Wh": 1.0, "mWh": 1e-3, "kWh": 1e3, "J": 1.0 / SECONDS_PER_HOUR},
    }
)
_TEMPERATURE_UNITS = ("degC", "K", "degF")


def supported_units(quantity: str) -> tuple[str, ...]:
    """Return the units accepted for a physical quantity.

    Parameters
    ----------
    quantity
        One of ``"time"``, ``"current"``, ``"voltage"``, ``"charge"``, ``"energy"``,
        ``"temperature"``.

    Returns
    -------
    tuple of str
        Accepted unit strings.
    """
    if quantity == "temperature":
        return _TEMPERATURE_UNITS
    if quantity not in _SCALE_FACTORS:
        raise ValueError(
            f"Unknown quantity {quantity!r}; expected one of "
            f"{sorted([*_SCALE_FACTORS, 'temperature'])}."
        )
    return tuple(_SCALE_FACTORS[quantity])


def to_canonical(values: ArrayLike, quantity: str, unit: str) -> NDArray[np.float64]:
    """Convert values from ``unit`` to the canonical unit of ``quantity``.

    Parameters
    ----------
    values
        Numeric values. NaN entries are preserved, never filled.
    quantity
        Physical quantity (see :func:`supported_units`).
    unit
        Unit of ``values``.

    Returns
    -------
    numpy.ndarray
        A new float array in the canonical unit (see :data:`CANONICAL_UNITS`).

    Examples
    --------
    >>> to_canonical([1500.0], "current", "mA")
    array([1.5])
    >>> to_canonical([298.15], "temperature", "K")
    array([25.])
    """
    array = np.asarray(values, dtype=float)
    if unit not in supported_units(quantity):
        raise ValueError(
            f"Unsupported {quantity} unit {unit!r}; expected one of {supported_units(quantity)}."
        )
    if quantity == "temperature":
        if unit == "degC":
            return array.copy()
        if unit == "K":
            return array - KELVIN_OFFSET
        return (array - 32.0) * (5.0 / 9.0)
    return array * _SCALE_FACTORS[quantity][unit]
