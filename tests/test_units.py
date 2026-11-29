import numpy as np
import pytest

from celltwin.utils.units import supported_units, to_canonical


@pytest.mark.parametrize(
    ("quantity", "unit", "value", "expected"),
    [
        ("time", "ms", 1500.0, 1.5),
        ("time", "min", 2.0, 120.0),
        ("time", "h", 1.0, 3600.0),
        ("current", "mA", 250.0, 0.25),
        ("voltage", "mV", 3700.0, 3.7),
        ("charge", "mAh", 2500.0, 2.5),
        ("charge", "C", 3600.0, 1.0),
        ("energy", "J", 7200.0, 2.0),
        ("temperature", "K", 298.15, 25.0),
        ("temperature", "degF", 77.0, 25.0),
        ("temperature", "degC", 25.0, 25.0),
    ],
)
def test_conversion_to_canonical(quantity, unit, value, expected):
    assert to_canonical([value], quantity, unit)[0] == pytest.approx(expected)


def test_nan_is_preserved_not_filled():
    out = to_canonical([1.0, np.nan], "current", "mA")
    assert np.isnan(out[1])


def test_unknown_unit_and_quantity_raise():
    with pytest.raises(ValueError, match="Unsupported"):
        to_canonical([1.0], "current", "kA")
    with pytest.raises(ValueError, match="Unknown quantity"):
        supported_units("pressure")
