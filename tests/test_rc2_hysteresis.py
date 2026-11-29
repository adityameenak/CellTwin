"""Second RC branch and one-state hysteresis: parameters, solver accuracy, estimation."""

from __future__ import annotations

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    OCVCurve,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
    fit_thevenin,
    fit_thevenin_soc_dependent,
)
from celltwin.data.synthetic import (
    generate_synthetic_dataset,
    random_dynamic_segments,
    synthetic_ocv_curve,
)
from celltwin.estimation.parameter_fitting import IdentifiabilityDiagnostics, _check_branch_order
from celltwin.exceptions import CellTwinWarning, IdentifiabilityWarning, ParameterError

ALL_SYMBOLS = ["R0", "R1", "C1", "R2", "C2", "M", "GAMMA"]
TRUE = TheveninParameters(
    0.015,
    0.008,
    1250.0,
    3.0,
    r2_ohm=0.012,
    c2_farad=200.0 / 0.012,
    hysteresis_v=0.012,
    hysteresis_rate=40.0,
)  # tau1 = 10 s, tau2 = 200 s (values invented for verification)


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


@pytest.fixture(scope="module")
def dynamic_noise_free():
    segments = random_dynamic_segments(3.0, duration_s=7200.0, initial_soc=0.8, seed=5)
    return generate_synthetic_dataset(
        segments,
        parameters=TRUE,
        initial_soc=0.8,
        initial_hysteresis=1.0,
        voltage_noise_std_v=0.0,
        seed=3,
    )


# ---------------------------------------------------------------------- parameters
def test_optional_elements_and_backward_compatibility():
    one = TheveninParameters(0.015, 0.01, 2000.0, 3.0)  # positional, as before
    assert one.n_rc == 1
    assert not one.has_hysteresis
    assert one.tau2_s is None
    assert one.symbols == ("R0", "R1", "C1")
    assert TRUE.n_rc == 2
    assert TRUE.has_hysteresis
    assert TRUE.tau2_s == pytest.approx(200.0)
    assert TRUE.symbols == tuple(ALL_SYMBOLS)
    assert TheveninParameters.from_dict(TRUE.to_dict()) == TRUE
    assert TheveninParameters.from_dict(one.to_dict()) == one
    with pytest.raises(ParameterError, match="not part of this model"):
        one.get("R2")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"r2_ohm": 0.01}, "second RC branch"),
        ({"hysteresis_v": 0.01}, "hysteresis model"),
        ({"r2_ohm": 0.01, "c2_farad": -1.0}, "positive"),
        ({"hysteresis_v": 0.01, "hysteresis_rate": 0.0}, "positive"),
    ],
)
def test_invalid_optional_elements(kwargs, message):
    with pytest.raises(ParameterError, match=message):
        TheveninParameters(0.015, 0.01, 2000.0, 3.0, **kwargs)


def test_soc_tables_with_second_branch_and_hysteresis():
    table = SOCDependentParameters.from_constant(TRUE, [0.0, 0.5, 1.0])
    assert table.n_rc == 2
    assert table.hysteresis_v == pytest.approx(0.012)
    assert "tau2_s" in table.table().columns
    np.testing.assert_allclose(table.tau2_s, 200.0)
    copy = SOCDependentParameters.from_dict(table.to_dict())
    np.testing.assert_array_equal(copy.c2_farad, table.c2_farad)
    assert copy.hysteresis_rate == table.hysteresis_rate
    assert table.resampled([0.2, 0.8]).r2_ohm.shape == (2,)
    with pytest.raises(ParameterError, match="second RC branch"):
        SOCDependentParameters([0, 1], [0.01] * 2, [0.01] * 2, [1e3] * 2, 3.0, r2_ohm=[0.01] * 2)


# ---------------------------------------------------------------------- solver
def _flat_ocv():
    with pytest.warns(CellTwinWarning, match="not strictly increasing"):
        return OCVCurve([0.0, 1.0], [3.7, 3.7], interpolation="linear")


@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_two_branch_step_response_is_exact(rng, interpolation):
    params = TheveninParameters(0.02, 0.01, 500.0, 3.0, r2_ohm=0.015, c2_farad=20000.0)
    time = np.sort(np.concatenate(([0.0, 900.0], rng.uniform(0, 900, 400))))
    result = TheveninModel(params, _flat_ocv(), current_interpolation=interpolation).simulate(
        time, np.full(time.size, 2.0), initial_soc=0.8
    )
    vp1 = 2.0 * 0.01 * -np.expm1(-time / 5.0)
    vp2 = 2.0 * 0.015 * -np.expm1(-time / 300.0)
    np.testing.assert_allclose(result.rc_voltages_v[0], vp1, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.rc_voltages_v[1], vp2, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.terminal_voltage_v, 3.7 - 2.0 * 0.02 - vp1 - vp2, rtol=1e-12)
    assert {"rc1_voltage_v", "rc2_voltage_v"} <= set(result.to_frame().columns)


@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_hysteresis_under_constant_current_is_exact(rng, interpolation):
    """From h0 = +1, discharge drives h(t) = -1 + 2 exp(-gamma I t / (3600 Q))."""
    params = TheveninParameters(0.02, 0.01, 500.0, 3.0, hysteresis_v=0.015, hysteresis_rate=25.0)
    time = np.sort(np.concatenate(([0.0, 1200.0], rng.uniform(0, 1200, 200))))
    result = TheveninModel(params, _flat_ocv(), current_interpolation=interpolation).simulate(
        time, np.full(time.size, 3.0), initial_soc=0.9, initial_hysteresis=1.0
    )
    exact = -1.0 + 2.0 * np.exp(-25.0 * 3.0 * time / (3600.0 * 3.0))
    np.testing.assert_allclose(result.hysteresis_state, exact, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.hysteresis_voltage_v, 0.015 * exact, rtol=1e-12, atol=1e-15)


def test_hysteresis_direction_rest_and_bounds(ocv, rng):
    params = TheveninParameters(0.02, 0.01, 500.0, 3.0, hysteresis_v=0.02, hysteresis_rate=50.0)
    model = TheveninModel(params, ocv)
    time = np.arange(0.0, 601.0, 1.0)
    charge = model.simulate(
        time, np.full(time.size, -3.0), initial_soc=0.3, initial_hysteresis=-1.0
    )
    assert charge.hysteresis_state[-1] > 0.9  # charging drives h towards +1
    rest = model.simulate(time, np.zeros(time.size), initial_soc=0.5, initial_hysteresis=0.37)
    np.testing.assert_allclose(rest.hysteresis_state, 0.37)  # unchanged at rest
    random_time = np.sort(np.concatenate(([0.0, 5000.0], rng.uniform(0, 5000, 3000))))
    random = model.simulate(random_time, rng.uniform(-6, 6, random_time.size), initial_soc=0.5)
    assert np.all(np.abs(random.hysteresis_state) <= 1.0)


def test_initial_state_validation(ocv):
    model = TheveninModel(TRUE, ocv)
    time, current = np.arange(0.0, 10.0), np.ones(10)
    result = model.simulate(time, current, 0.5, initial_polarization_v=(0.01, 0.02))
    assert result.rc_voltages_v[:, 0].tolist() == [0.01, 0.02]
    with pytest.raises(ParameterError, match="pair"):
        model.simulate(time, current, 0.5, initial_polarization_v=0.01)
    with pytest.raises(ParameterError, match="2 finite"):
        model.simulate(time, current, 0.5, initial_polarization_v=(0.0, 0.0, 0.0))
    with pytest.raises(ParameterError, match="initial_hysteresis"):
        model.simulate(time, current, 0.5, initial_hysteresis=1.5)


def test_constant_tables_match_constant_two_branch_model(ocv, rng):
    table = SOCDependentParameters.from_constant(TRUE, [0.0, 0.4, 1.0])
    time = np.sort(np.concatenate(([0.0, 2400.0], rng.uniform(0, 2400, 300))))
    current = rng.uniform(-3.0, 6.0, time.size)
    a = TheveninModel(TRUE, ocv).simulate(time, current, 0.8, initial_hysteresis=0.5)
    b = TheveninModel(table, ocv).simulate(time, current, 0.8, initial_hysteresis=0.5)
    np.testing.assert_allclose(b.terminal_voltage_v, a.terminal_voltage_v, rtol=0, atol=1e-14)


def test_stop_truncates_all_states(ocv):
    from celltwin.models import OperatingLimits

    model = TheveninModel(TRUE, ocv, limits=OperatingLimits(voltage_min_v=3.5))
    time = np.arange(0.0, 7200.0, 5.0)
    result = model.simulate(time, np.full(time.size, 3.0), 0.9, on_limit="stop")
    assert result.truncated
    assert result.rc_voltages_v.shape == (2, len(result))
    assert result.hysteresis_state.shape == (len(result),)


# ---------------------------------------------------------------------- estimation
def test_noise_free_recovery_of_all_seven_parameters(ocv, dynamic_noise_free):
    data = dynamic_noise_free
    result = fit_thevenin(
        data.time_s,
        data.current_a,
        data.voltage_v,
        ocv,
        3.0,
        parameters=ALL_SYMBOLS,
        initial_soc=0.8,
        initial_hysteresis=1.0,
    )
    for symbol in ALL_SYMBOLS:
        assert result.estimates[symbol].value == pytest.approx(TRUE.get(symbol), rel=1e-6)
    summary = result.summary()
    assert "2RC + hysteresis" in summary
    assert "tau2 = R2*C2" in summary


def test_structure_follows_supplied_symbols(ocv, dynamic_noise_free):
    data = dynamic_noise_free
    args = (data.time_s, data.current_a, data.voltage_v, ocv, 3.0)
    with pytest.raises(ParameterError, match="C2 is not being fitted"):
        fit_thevenin(*args, parameters=["R0", "R1", "C1", "R2"], initial_soc=0.8)
    fixed = {"R2": TRUE.r2_ohm, "C2": TRUE.c2_farad, "M": 0.012, "GAMMA": 40.0}
    result = fit_thevenin(
        *args,
        parameters=["R0", "R1", "C1"],
        initial_guess=fixed,
        initial_soc=0.8,
        initial_hysteresis=1.0,
    )
    assert result.parameters.n_rc == 2
    assert result.parameters.has_hysteresis
    assert result.parameters.r1_ohm == pytest.approx(TRUE.r1_ohm, rel=1e-6)
    assert set(result.fixed_parameters) == {"R2", "C2", "M", "GAMMA"}


@pytest.mark.filterwarnings("ignore::celltwin.exceptions.IdentifiabilityWarning")
def test_richer_structure_fits_better(ocv, dynamic_noise_free):
    data = dynamic_noise_free
    args = (data.time_s, data.current_a, data.voltage_v, ocv, 3.0)
    simple = fit_thevenin(*args, initial_soc=0.8)
    full = fit_thevenin(*args, parameters=ALL_SYMBOLS, initial_soc=0.8, initial_hysteresis=1.0)
    assert full.metrics.rmse_v < 1e-3 * simple.metrics.rmse_v


def test_branch_order_note():
    diagnostics = IdentifiabilityDiagnostics((), np.eye(0), 1.0, 0, {}, [])
    _check_branch_order(500.0, 20.0, diagnostics)
    assert "slower than branch 2" in diagnostics.warnings[0]


def test_soc_dependent_fit_with_scalar_hysteresis(ocv):
    breakpoints = np.linspace(0.2, 1.0, 5)
    truth = SOCDependentParameters.from_constant(TRUE, breakpoints).with_values(
        r0_ohm=0.012 + 0.01 * (1 - breakpoints) ** 2
    )
    segments = random_dynamic_segments(3.0, duration_s=7200.0, initial_soc=0.8, seed=5)
    data = generate_synthetic_dataset(
        segments,
        parameters=truth,
        initial_soc=0.8,
        initial_hysteresis=1.0,
        voltage_noise_std_v=0.0,
        seed=3,
    )
    with pytest.warns(IdentifiabilityWarning) as record:
        result = fit_thevenin_soc_dependent(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            breakpoints,
            initial_soc=0.8,
            initial_hysteresis=1.0,
            parameters=["R0", "M", "GAMMA"],
            initial_guess=TRUE,
        )
    # SOC never exceeds 0.9 in these data, so the breakpoint at SOC 1 is unidentifiable
    assert any("rank deficient" in str(w.message) and "R0@1" in str(w.message) for w in record)
    visited = breakpoints <= 0.9
    np.testing.assert_allclose(result.parameters.r0_ohm[visited], truth.r0_ohm[visited], rtol=1e-5)
    assert result.estimates["M"].value == pytest.approx(0.012, rel=1e-5)
    assert result.estimates["GAMMA"].value == pytest.approx(40.0, rel=1e-5)
    assert "R1@0.2" in result.fixed_parameters
    assert result.parameters.n_rc == 2


def test_soc_dependent_requires_elements_in_guess(ocv, dynamic_noise_free):
    data = dynamic_noise_free
    with pytest.raises(ParameterError, match="has no value"):
        fit_thevenin_soc_dependent(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            [0.2, 0.6, 1.0],
            initial_soc=0.8,
            parameters=["R0", "R2"],
            initial_guess=TheveninParameters(0.015, 0.01, 2000.0, 3.0),
        )


@pytest.mark.filterwarnings("ignore::celltwin.exceptions.IdentifiabilityWarning")
def test_twin_workflow_with_hysteresis(ocv, dynamic_noise_free):
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    cell.fit(dynamic_noise_free, parameters=ALL_SYMBOLS, initial_soc=0.8, initial_hysteresis=1.0)
    assert "hysteresis: M = 12" in cell.summary()
    assert "(2RC)" in cell.summary()
    other = generate_synthetic_dataset(
        random_dynamic_segments(3.0, duration_s=3600.0, initial_soc=0.6, seed=9),
        parameters=TRUE,
        initial_soc=0.6,
        initial_hysteresis=-1.0,
        voltage_noise_std_v=0.0,
    )
    good = cell.evaluate(other, initial_soc=0.6, initial_hysteresis=-1.0)
    wrong = cell.evaluate(other, initial_soc=0.6, initial_hysteresis=1.0)
    assert good.metrics.rmse_v < 1e-6
    assert wrong.metrics.rmse_v > 1e-4  # the initial hysteresis state matters
