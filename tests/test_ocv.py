import numpy as np
import pytest

from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import CellTwinWarning, ParameterError
from celltwin.models import OCVCurve, TheveninModel, TheveninParameters


def test_linear_interpolation_and_derivative(linear_ocv):
    assert linear_ocv(0.5) == pytest.approx(3.6)
    np.testing.assert_allclose(linear_ocv.derivative([0.1, 0.9]), [1.2, 1.2])


def test_pchip_is_monotone_and_reproduces_breakpoints(reference_ocv):
    grid = np.linspace(0.0, 1.0, 5001)
    assert np.all(np.diff(reference_ocv(grid)) > 0)
    np.testing.assert_allclose(reference_ocv(reference_ocv.soc), reference_ocv.voltage_v)


@pytest.mark.parametrize("interpolation", ["pchip", "linear"])
def test_inverse_round_trip(reference_ocv, interpolation):
    curve = OCVCurve(reference_ocv.soc, reference_ocv.voltage_v, interpolation=interpolation)
    soc = np.array([0.0, 0.013, 0.5, 0.987, 1.0])
    np.testing.assert_allclose(curve.inverse(curve(soc)), soc, atol=1e-9)
    assert isinstance(curve.inverse(3.7), float)


def test_no_extrapolation(linear_ocv):
    with pytest.raises(ValueError, match="not extrapolated"):
        linear_ocv(1.01)
    with pytest.raises(ValueError, match="outside the OCV range"):
        linear_ocv.inverse(4.3)
    out = linear_ocv.evaluate_or_nan([-0.1, 0.5])
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(3.6)


def test_unsorted_input_is_sorted():
    curve = OCVCurve([1.0, 0.0, 0.5], [4.2, 3.0, 3.7])
    assert curve.soc_min == 0.0
    assert curve.soc_max == 1.0
    assert curve(0.5) == pytest.approx(3.7)


def test_non_monotonic_curve_warns_and_disables_inverse():
    with pytest.warns(CellTwinWarning, match="not strictly increasing"):
        curve = OCVCurve([0.0, 0.5, 1.0], [3.0, 3.4, 3.39])
    with pytest.raises(ValueError, match="inverse is undefined"):
        curve.inverse(3.2)


@pytest.mark.parametrize(
    ("soc", "voltage", "message"),
    [
        ([0.0], [3.0], "two points"),
        ([0.0, 1.2], [3.0, 4.2], r"\[0, 1\]"),
        ([0.0, 0.0, 1.0], [3.0, 3.1, 4.2], "unique"),
        ([0.0, 1.0], [3.0, np.nan], "non-finite"),
        ([0.0, 1.0], [-1.0, 4.2], "positive"),
    ],
)
def test_invalid_curves_rejected(soc, voltage, message):
    with pytest.raises(ParameterError, match=message):
        OCVCurve(soc, voltage)


def test_csv_round_trip(tmp_path, reference_ocv):
    path = tmp_path / "ocv.csv"
    reference_ocv.to_frame().to_csv(path, index=False)
    loaded = OCVCurve.from_csv(path)
    np.testing.assert_allclose(loaded.voltage_v, reference_ocv.voltage_v)


def test_hysteresis_bound_from_a_low_rate_test(reference_ocv):
    # C/20 discharge from full, then charge, on a model with known hysteresis
    capacity, current_a, m, resistance = 5.0, 0.25, 0.012, 0.030
    parameters = TheveninParameters(
        r0_ohm=0.010,
        r1_ohm=0.020,
        c1_farad=2000.0,
        capacity_ah=capacity,
        hysteresis_v=m,
        hysteresis_rate=50.0,
    )
    seconds = 0.995 * capacity * 3600.0 / current_a
    time = np.arange(0.0, 2.0 * seconds, 60.0)
    current = np.where(time < seconds, current_a, -current_a)
    voltage = (
        TheveninModel(parameters, reference_ocv)
        .simulate(time, current, 0.9975, on_limit="ignore", initial_hysteresis=1.0)
        .terminal_voltage_v
    )
    result = pseudo_ocv_from_low_rate_test(time, current, voltage)

    exact = result.hysteresis_bound_v(current_a, resistance)
    # branches are placed on SOC by their own throughput, so allow some slack
    assert exact == pytest.approx(m, abs=1e-3)
    # an underestimated resistance leaves overpotential in the bound: it errs high
    short_time = result.hysteresis_bound_v(current_a, 0.010)
    assert short_time - exact == pytest.approx(current_a * 0.020)
    assert result.hysteresis_bound_v(current_a) > short_time

    with pytest.raises(ValueError, match="no positive bound"):
        result.hysteresis_bound_v(current_a, 1.0)
    with pytest.raises(ValueError, match="current_a"):
        result.hysteresis_bound_v(0.0)
    with pytest.raises(ValueError, match="soc_range"):
        result.hysteresis_bound_v(current_a, soc_range=(0.8, 0.2))
    one_branch = pseudo_ocv_from_low_rate_test(time, current, voltage, method="discharge")
    with pytest.raises(ValueError, match="both branches"):
        one_branch.hysteresis_bound_v(current_a)
