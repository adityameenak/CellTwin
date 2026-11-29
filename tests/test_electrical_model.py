"""Thevenin model: analytical RC responses, conservation, sign conventions, limits, stability."""

import numpy as np
import pytest

from celltwin.data import cumulative_charge_ah
from celltwin.exceptions import (
    DataValidationError,
    OperatingLimitError,
    OperatingLimitWarning,
    ParameterError,
)
from celltwin.models import OperatingLimits, TheveninModel, TheveninParameters


def _irregular_time(rng, t_end=300.0, n=400):
    return np.sort(np.concatenate(([0.0, t_end], rng.uniform(0.0, t_end, n))))


@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_constant_current_step_matches_analytical_solution(params, flat_ocv, rng, interpolation):
    """Vp(t) = I R1 (1 - exp(-t/tau)), exactly, on an irregular grid."""
    time = _irregular_time(rng)
    current = np.full(time.size, 2.0)
    model = TheveninModel(params, flat_ocv, current_interpolation=interpolation)
    result = model.simulate(time, current, initial_soc=0.8)

    tau = params.r1_ohm * params.c1_farad
    vp_exact = 2.0 * params.r1_ohm * (1.0 - np.exp(-time / tau))
    np.testing.assert_allclose(result.polarization_voltage_v, vp_exact, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        result.terminal_voltage_v, 3.7 - 2.0 * params.r0_ohm - vp_exact, rtol=1e-12
    )
    soc_exact = 0.8 - 2.0 * time / (3600.0 * params.capacity_ah)
    np.testing.assert_allclose(result.soc, soc_exact, rtol=1e-12)


def test_relaxation_from_initial_polarization(params, flat_ocv, rng):
    time = _irregular_time(rng)
    result = TheveninModel(params, flat_ocv).simulate(
        time, np.zeros(time.size), initial_soc=0.5, initial_polarization_v=0.05
    )
    np.testing.assert_allclose(
        result.polarization_voltage_v, 0.05 * np.exp(-time / params.tau1_s), rtol=1e-12
    )
    np.testing.assert_allclose(result.soc, 0.5)


def test_linear_interpolation_exact_for_current_ramp(params, flat_ocv, rng):
    """For I = m t: Vp(t) = R1 m [t - tau (1 - exp(-t/tau))]."""
    time = _irregular_time(rng, t_end=200.0, n=50)
    slope = 0.02
    result = TheveninModel(params, flat_ocv, current_interpolation="linear").simulate(
        time, slope * time, initial_soc=0.9
    )
    tau = params.tau1_s
    exact = params.r1_ohm * slope * (time - tau * (1.0 - np.exp(-time / tau)))
    np.testing.assert_allclose(result.polarization_voltage_v, exact, rtol=1e-10, atol=1e-14)
    soc_exact = 0.9 - slope * time**2 / 2.0 / (3600.0 * params.capacity_ah)
    np.testing.assert_allclose(result.soc, soc_exact, rtol=1e-12)


def test_linear_interpolation_small_step_series_branch(params, flat_ocv):
    """Steps with dt/tau < 1e-4 use a series expansion; results must stay accurate."""
    time = np.linspace(0.0, 1e-3, 11)  # dt/tau = 1e-4 / 15 s
    slope = 5.0
    result = TheveninModel(params, flat_ocv, current_interpolation="linear").simulate(
        time, slope * time, initial_soc=0.9
    )
    tau = params.tau1_s
    exact = params.r1_ohm * slope * (time - tau * -np.expm1(-time / tau))
    np.testing.assert_allclose(result.polarization_voltage_v, exact, rtol=1e-8, atol=1e-18)


def test_soc_conservation_for_zero_net_charge(params, linear_ocv, rng):
    durations = rng.uniform(1.0, 50.0, 40)
    currents = rng.uniform(-3.0, 3.0, 40)
    # append a segment that returns exactly the net charge
    net_as = float(np.sum(durations * currents))
    durations = np.append(durations, 100.0)
    currents = np.append(currents, -net_as / 100.0)
    time = np.concatenate(([0.0], np.cumsum(durations)))
    current = np.append(currents, 0.0)
    result = TheveninModel(params, linear_ocv).simulate(time, current, initial_soc=0.5)
    assert result.soc[-1] == pytest.approx(0.5, abs=1e-12)
    # SOC agrees with independent Coulomb counting
    expected = 0.5 - cumulative_charge_ah(time, current, "zoh") / params.capacity_ah
    np.testing.assert_allclose(result.soc, expected, rtol=0, atol=1e-13)


def test_sign_convention_discharge_and_charge(params, linear_ocv):
    time = np.arange(0.0, 61.0)
    model = TheveninModel(params, linear_ocv)
    discharge = model.simulate(time, np.full(time.size, 2.0), initial_soc=0.5)
    charge = model.simulate(time, np.full(time.size, -2.0), initial_soc=0.5)
    assert discharge.soc[-1] < 0.5 < charge.soc[-1]
    assert np.all(discharge.terminal_voltage_v < discharge.ocv_v)
    assert np.all(charge.terminal_voltage_v > charge.ocv_v)
    assert discharge.polarization_voltage_v[-1] > 0 > charge.polarization_voltage_v[-1]


def test_zero_current_keeps_equilibrium(params, linear_ocv):
    time = np.linspace(0.0, 1000.0, 7)
    result = TheveninModel(params, linear_ocv).simulate(time, np.zeros(7), initial_soc=0.25)
    np.testing.assert_allclose(result.terminal_voltage_v, linear_ocv(0.25))


def test_instantaneous_ohmic_step(params, flat_ocv):
    time = np.array([0.0, 10.0, 10.001])
    current = np.array([0.0, 3.0, 3.0])
    result = TheveninModel(params, flat_ocv).simulate(time, current, initial_soc=0.5)
    assert result.terminal_voltage_v[1] == pytest.approx(3.7 - 3.0 * params.r0_ohm)


@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_numerical_stability_extreme_steps(params, flat_ocv, interpolation):
    """Huge (dt >> tau) and tiny (dt << tau) steps: no overflow, correct limits."""
    time = np.array([0.0, 1e-9, 2e-9, 1e6, 2e6])
    current = np.full(5, 1e-4)
    capacity = TheveninParameters(
        r0_ohm=params.r0_ohm, r1_ohm=params.r1_ohm, c1_farad=params.c1_farad, capacity_ah=1e3
    )
    result = TheveninModel(capacity, flat_ocv, current_interpolation=interpolation).simulate(
        time, current, initial_soc=0.9
    )
    assert np.all(np.isfinite(result.polarization_voltage_v))
    assert result.polarization_voltage_v[-1] == pytest.approx(1e-4 * params.r1_ohm, rel=1e-12)


def test_polarization_bounded_by_steady_state(params, flat_ocv, rng):
    time = _irregular_time(rng, t_end=5000.0, n=3000)
    current = rng.uniform(-5.0, 5.0, time.size)
    result = TheveninModel(params, flat_ocv).simulate(time, current, initial_soc=0.5)
    assert np.max(np.abs(result.polarization_voltage_v)) <= 5.0 * params.r1_ohm + 1e-15


def test_voltage_limit_stop_truncates_before_violation(params, linear_ocv):
    time = np.arange(0.0, 7200.0, 1.0)
    current = np.full(time.size, 2.5)  # 1C discharge from SOC 0.5
    model = TheveninModel(params, linear_ocv, limits=OperatingLimits(voltage_min_v=3.2))
    result = model.simulate(time, current, initial_soc=0.5, on_limit="stop")
    assert result.truncated
    assert result.limit_event is not None
    assert result.limit_event.quantity == "voltage"
    assert result.limit_event.bound == "min"
    assert len(result) == result.limit_event.index
    assert np.all(result.terminal_voltage_v >= 3.2)


def test_limit_actions(params, linear_ocv):
    time = np.arange(0.0, 3000.0, 10.0)
    current = np.full(time.size, 2.5)
    model = TheveninModel(params, linear_ocv, limits=OperatingLimits(voltage_min_v=3.5))
    with pytest.raises(OperatingLimitError, match="voltage min"):
        model.simulate(time, current, initial_soc=0.5, on_limit="raise")
    with pytest.warns(OperatingLimitWarning):
        warned = model.simulate(time, current, initial_soc=0.5, on_limit="warn")
    assert len(warned) == time.size
    assert not warned.truncated


def test_soc_leaving_ocv_domain_gives_nan_not_extrapolation(params, linear_ocv):
    time = np.arange(0.0, 7200.0, 60.0)
    current = np.full(time.size, 2.5)
    with pytest.warns(OperatingLimitWarning) as record:
        result = TheveninModel(params, linear_ocv).simulate(time, current, initial_soc=0.5)
    assert any("undefined" in str(w.message) for w in record)
    outside = result.soc < 0.0
    assert outside.any()
    assert np.all(np.isnan(result.terminal_voltage_v[outside]))
    assert np.all(np.isfinite(result.terminal_voltage_v[~outside]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r0_ohm": -0.01},
        {"r1_ohm": 0.0},
        {"c1_farad": np.nan},
        {"capacity_ah": np.inf},
        {"r0_ohm": "abc"},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    values = {"r0_ohm": 0.01, "r1_ohm": 0.01, "c1_farad": 1000.0, "capacity_ah": 2.0, **kwargs}
    with pytest.raises(ParameterError):
        TheveninParameters(**values)


def test_invalid_simulation_inputs(params, linear_ocv):
    model = TheveninModel(params, linear_ocv)
    with pytest.raises(ParameterError, match="initial_soc"):
        model.simulate([0.0, 1.0], [1.0, 1.0], initial_soc=1.2)
    with pytest.raises(DataValidationError, match="strictly increasing"):
        model.simulate([0.0, 2.0, 1.0], [1.0, 1.0, 1.0], initial_soc=0.5)
    with pytest.raises(DataValidationError, match="non-finite"):
        model.simulate([0.0, 1.0], [1.0, np.nan], initial_soc=0.5)
    with pytest.raises(ParameterError, match="on_limit"):
        model.simulate([0.0, 1.0], [1.0, 1.0], initial_soc=0.5, on_limit="explode")  # type: ignore[arg-type]
    with pytest.raises(ParameterError):
        OperatingLimits(voltage_min_v=4.0, voltage_max_v=3.0)


def test_parameter_helpers(params):
    assert params.tau1_s == pytest.approx(15.0)
    assert TheveninParameters.from_dict(params.to_dict()) == params
    assert params.with_values(r0_ohm=0.03).r0_ohm == 0.03
    assert params.get("C1") == 1000.0
    with pytest.raises(ParameterError):
        params.get("L1")
