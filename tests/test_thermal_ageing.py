"""Thermal and ageing models. All data are synthetic, generated from known parameters."""

from __future__ import annotations

import numpy as np
import pytest

from celltwin import (
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.data.synthetic import synthetic_ocv_curve
from celltwin.estimation.ageing_fitting import AgeingRecord, fit_ageing, forecast_ageing
from celltwin.estimation.thermal_fitting import fit_thermal, measured_heat_w
from celltwin.exceptions import IdentifiabilityWarning, ParameterError
from celltwin.models.degradation import (
    AgeingParameters,
    UsageProfile,
    aged_parameters,
    simulate_ageing,
)
from celltwin.models.thermal import (
    ElectroThermalModel,
    ThermalParameters,
    heat_generation_w,
    simulate_temperature,
)

THERMAL = ThermalParameters(45.0, 8.0)  # invented for verification
CELL = TheveninParameters(0.03, 0.02, 1500.0, 3.0)


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


def pulses(seed=0, duration=3600.0, step=1.0):
    time = np.arange(0.0, duration + step, step)
    rng = np.random.default_rng(seed)
    current = np.repeat(rng.uniform(-2.0, 6.0, time.size // 60 + 1), 60)[: time.size]
    current[time > 0.7 * duration] = 0.0  # a rest, so cooling is observed
    return time, current


# ------------------------------------------------------------------ thermal model
@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_constant_heat_follows_the_analytical_solution(interpolation):
    time = np.array([0.0, 1.0, 5.0, 50.0, 400.0, 3000.0])
    temperature = simulate_temperature(
        time,
        np.full(time.size, 2.0),
        THERMAL,
        ambient_c=20.0,
        initial_temperature_c=25.0,
        interpolation=interpolation,
    )
    steady = 20.0 + 2.0 * THERMAL.thermal_resistance_k_per_w
    expected = steady + (25.0 - steady) * np.exp(-time / THERMAL.time_constant_s)
    np.testing.assert_allclose(temperature, expected, rtol=1e-12)


def test_ambient_ramp_is_exact_with_linear_interpolation():
    tau = THERMAL.time_constant_s
    time = np.array([0.0, 100.0, 300.0, 1000.0])
    slope = 0.01
    temperature = simulate_temperature(
        time, np.zeros(4), THERMAL, ambient_c=20.0 + slope * time, interpolation="linear"
    )
    expected = 20.0 + slope * (time - tau * (1.0 - np.exp(-time / tau)))
    np.testing.assert_allclose(temperature, expected, rtol=1e-12)


def test_heat_generation_signs_and_entropy():
    # discharge below OCV and charge above OCV both heat the cell
    np.testing.assert_allclose(heat_generation_w([2.0, -2.0], [3.5, 3.9], [3.7, 3.7]), [0.4, 0.4])
    reversible = heat_generation_w(
        [2.0, -2.0],
        [3.7, 3.7],
        [3.7, 3.7],
        temperature_c=26.85,
        entropy_coefficient_v_per_k=1e-4,
    )
    np.testing.assert_allclose(reversible, [-0.06, 0.06])
    with pytest.raises(ParameterError):
        heat_generation_w(1.0, 3.6, 3.7, entropy_coefficient_v_per_k=1e-4)


def test_entropy_table_and_validation():
    table = ThermalParameters(40.0, 5.0, (1e-4, -2e-4), (0.2, 0.8))
    np.testing.assert_allclose(table.entropy_at([0.0, 0.5, 1.0]), [1e-4, -5e-5, -2e-4])
    for arguments in (
        (0.0, 5.0),
        (40.0, -1.0),
        (40.0, 5.0, (1e-4, 2e-4)),
        (40.0, 5.0, (1e-4, 2e-4), (0.8, 0.2)),
        (40.0, 5.0, np.nan),
    ):
        with pytest.raises(ParameterError):
            ThermalParameters(*arguments)


def test_coupled_solution_is_self_consistent(ocv):
    """Strong coupling: resistance falls fivefold from 0 to 40 degC."""
    cold = CELL.with_values(r0_ohm=0.15, r1_ohm=0.1)
    parameters = TemperatureDependentParameters([0.0, 40.0], [cold, CELL])
    model = TheveninModel(parameters, ocv)
    time, current = pulses()
    result = ElectroThermalModel(model, THERMAL).simulate(time, current, 0.9, ambient_c=5.0)
    assert result.iterations > 2
    assert result.temperature_c.max() > 8.0
    again = model.simulate(time, current, 0.9, temperature_c=result.temperature_c)
    np.testing.assert_allclose(
        again.terminal_voltage_v, result.electrical.terminal_voltage_v, atol=1e-12
    )
    heat = heat_generation_w(current, again.terminal_voltage_v, again.ocv_v)
    expected = simulate_temperature(time, heat, THERMAL, ambient_c=5.0)
    np.testing.assert_allclose(result.temperature_c, expected, atol=2e-3)
    assert list(result.to_frame().columns)[-2:] == ["temperature_c", "heat_w"]
    # self-heating lowers the resistance, so voltage is higher than at ambient
    isothermal = model.simulate(time, current, 0.9, temperature_c=5.0)
    loaded = current > 1.0
    assert np.mean(result.electrical.terminal_voltage_v[loaded]) > np.mean(
        isothermal.terminal_voltage_v[loaded]
    )


def test_coupled_simulation_without_temperature_dependence(ocv):
    time, current = pulses()
    model = TheveninModel(SOCDependentParameters.from_constant(CELL, [0.0, 1.0]), ocv)
    result = ElectroThermalModel(model, THERMAL).simulate(time, current, 0.9, ambient_c=25.0)
    assert result.iterations == 2
    np.testing.assert_allclose(
        result.electrical.terminal_voltage_v,
        model.simulate(time, current, 0.9).terminal_voltage_v,
    )


def test_coupled_simulation_errors(ocv):
    model = ElectroThermalModel(TheveninModel(CELL, ocv), THERMAL)
    time = np.arange(0.0, 7200.0, 10.0)
    with pytest.raises(ParameterError, match="undefined"):
        model.simulate(time, np.full(time.size, 3.0), 0.5, ambient_c=25.0)
    short = time[:10]
    with pytest.raises(ParameterError, match="stop"):
        model.simulate(short, np.ones(10), 0.5, ambient_c=25.0, on_limit="stop")
    with pytest.raises(ParameterError, match="converge"):
        model.simulate(short, np.ones(10), 0.5, ambient_c=25.0, max_iterations=1)


# ------------------------------------------------------------------ thermal fitting
def thermal_record(ocv, noise=0.05, seed=0):
    time, current = pulses(seed)
    simulation = TheveninModel(CELL, ocv).simulate(time, current, 0.9)
    heat = measured_heat_w(
        time, current, simulation.terminal_voltage_v, ocv, capacity_ah=3.0, initial_soc=0.9
    )
    temperature = simulate_temperature(time, heat, THERMAL, ambient_c=25.0)
    noisy = temperature + np.random.default_rng(seed).normal(0.0, noise, time.size)
    noisy[0] = 25.0
    return time, heat, noisy


def test_fit_recovers_thermal_parameters(ocv):
    time, heat, temperature = thermal_record(ocv)
    temperature[100:110] = np.nan
    fit = fit_thermal(time, heat, temperature, ambient_c=25.0)
    assert fit.success
    assert fit.parameters.heat_capacity_j_per_k == pytest.approx(45.0, rel=0.03)
    assert fit.parameters.thermal_resistance_k_per_w == pytest.approx(8.0, rel=0.03)
    assert fit.rmse_k == pytest.approx(0.05, rel=0.1)
    assert fit.estimates["CTH"].unit == "J/K"
    assert fit.estimates["RTH"].standard_error > 0


def test_fit_reports_a_record_too_short_to_identify_resistance(ocv):
    time, heat, temperature = thermal_record(ocv, noise=0.02)
    short = time <= 60.0
    with pytest.warns(IdentifiabilityWarning):
        fit = fit_thermal(time[short], heat[short], temperature[short], ambient_c=25.0)
    assert fit.diagnostics.warnings


def test_thermal_fit_validation(ocv):
    time, heat, temperature = thermal_record(ocv)
    with pytest.raises(ParameterError):
        fit_thermal(time, heat, temperature[:-1], ambient_c=25.0)
    with pytest.raises(ParameterError):
        fit_thermal(time, heat, np.full(time.size, np.nan), ambient_c=25.0)
    with pytest.raises(ParameterError):
        fit_thermal(time, heat, temperature, ambient_c=25.0, initial_guess={"CTH": 1e9})
    with pytest.raises(ParameterError):
        fit_thermal(time, heat, temperature, ambient_c=25.0, bounds={"X": (1.0, 2.0)})
    with pytest.raises(ParameterError, match="Heat is undefined"):
        measured_heat_w(
            [0.0, 7200.0], [3.0, 3.0], [3.7, 3.7], ocv, capacity_ah=3.0, initial_soc=0.5
        )


# ------------------------------------------------------------------ ageing model
AGEING = AgeingParameters(
    calendar_rate=0.002,
    calendar_activation_energy_kj_per_mol=40.0,
    calendar_soc_coefficient=1.0,
    cycle_rate=0.001,
    cycle_exponent=0.7,
    cycle_activation_energy_kj_per_mol=30.0,
    cycle_c_rate_coefficient=0.3,
)


def constant_usage(n, days=1.0, ah=3.0, temperature=25.0, soc=0.5, c_rate=1.0):
    return UsageProfile.from_arrays(np.full(n, days), ah, temperature, soc=soc, c_rate=c_rate)


def test_constant_conditions_give_the_power_law():
    trajectory = simulate_ageing(AGEING, constant_usage(100))
    days = np.arange(1, 101)
    np.testing.assert_allclose(trajectory.calendar, 0.002 * days**0.5)
    np.testing.assert_allclose(trajectory.cycle, 0.001 * (3.0 * days) ** 0.7)
    np.testing.assert_allclose(trajectory.total, trajectory.calendar + trajectory.cycle)
    assert list(trajectory.to_frame().columns) == ["calendar", "cycle", "total"]


def test_stress_factors():
    base = simulate_ageing(AGEING, constant_usage(1))
    hot = simulate_ageing(AGEING, constant_usage(1, temperature=45.0))
    ratio = np.exp(-40000.0 / 8.31446261815324 * (1 / 318.15 - 1 / 298.15))
    assert hot.calendar[0] / base.calendar[0] == pytest.approx(ratio, rel=1e-9)
    full = simulate_ageing(AGEING, constant_usage(1, soc=1.0))
    assert full.calendar[0] / base.calendar[0] == pytest.approx(np.exp(0.5))
    fast = simulate_ageing(AGEING, constant_usage(1, c_rate=2.0))
    assert fast.cycle[0] / base.cycle[0] == pytest.approx(np.exp(0.3))


def test_loss_is_carried_across_changing_conditions():
    mild, hot = constant_usage(50), constant_usage(50, temperature=45.0)
    both = simulate_ageing(AGEING, mild.append(hot))
    first = simulate_ageing(AGEING, mild)
    second = simulate_ageing(
        AGEING,
        hot,
        initial_calendar_loss=first.calendar[-1],
        initial_cycle_loss=first.cycle[-1],
    )
    np.testing.assert_allclose(both.total[50:], second.total)
    assert np.all(np.diff(both.total) > 0)
    # a rest adds calendar loss only
    rest = simulate_ageing(AGEING, constant_usage(10, ah=0.0))
    assert np.all(rest.cycle == 0.0)


def test_ageing_validation():
    for changes in (
        {"calendar_rate": -1.0},
        {"cycle_exponent": 0.0},
        {"cycle_rate": np.nan},
        {"reference_temperature_c": -300.0},
    ):
        with pytest.raises(ParameterError):
            AgeingParameters(**changes)
    for arguments in (
        ([1.0, -1.0], 1.0, 25.0),
        ([1.0], 1.0, -300.0),
        ([1.0, 1.0], [1.0, 1.0, 1.0], 25.0),
        ([], 1.0, 25.0),
    ):
        with pytest.raises(ParameterError):
            UsageProfile.from_arrays(*arguments)
    bare = UsageProfile.from_arrays([1.0], 3.0, 25.0)
    with pytest.raises(ParameterError, match="SOC"):
        simulate_ageing(AGEING, bare)
    with pytest.raises(ParameterError, match="C-rate"):
        simulate_ageing(AGEING.with_values(calendar_soc_coefficient=0.0), bare)
    with pytest.raises(ParameterError):
        bare.append(constant_usage(1))
    with pytest.raises(ParameterError):
        simulate_ageing(AGEING, constant_usage(1), initial_cycle_loss=-0.1)


def test_aged_parameters_keep_time_constants(ocv):
    for parameters in (CELL, SOCDependentParameters.from_constant(CELL, [0.0, 1.0])):
        aged = aged_parameters(parameters, capacity_loss=0.2, resistance_growth=0.5)
        assert aged.capacity_ah == pytest.approx(2.4)
        np.testing.assert_allclose(aged.r0_ohm, 1.5 * np.asarray(parameters.r0_ohm))
        np.testing.assert_allclose(aged.tau1_s, parameters.tau1_s)
    table = TemperatureDependentParameters([0.0, 40.0], [CELL, CELL])
    aged = aged_parameters(table, capacity_loss=0.1)
    assert aged.capacity_at(20.0) == pytest.approx(2.7)
    for keywords in ({"capacity_loss": 1.0}, {"resistance_growth": -1.0}):
        with pytest.raises(ParameterError):
            aged_parameters(CELL, **keywords)


# ------------------------------------------------------------------ ageing fits
def observed(parameters, usage, noise=0.001, seed=0, every=1):
    loss = simulate_ageing(parameters, usage).total
    loss = loss + np.random.default_rng(seed).normal(0.0, noise, loss.size)
    loss[np.arange(loss.size) % every != every - 1] = np.nan
    return AgeingRecord.from_arrays(usage, loss)


CYCLE_ONLY = AgeingParameters(cycle_rate=0.001, cycle_exponent=0.7)


def test_fit_recovers_cycle_ageing():
    fit = fit_ageing(observed(CYCLE_ONLY, constant_usage(200), every=5))
    assert fit.success
    assert fit.parameters.cycle_rate == pytest.approx(0.001, rel=0.1)
    assert fit.parameters.cycle_exponent == pytest.approx(0.7, abs=0.03)
    assert fit.parameters.calendar_rate == 0.0
    assert fit.rmse == pytest.approx(0.001, rel=0.3)
    assert "K_CYC" in fit.summary()


def test_conditions_that_differ_identify_calendar_cycle_and_activation_energy():
    truth = AgeingParameters(
        calendar_rate=0.003,
        cycle_rate=0.001,
        cycle_exponent=0.7,
        calendar_activation_energy_kj_per_mol=40.0,
    )
    records = [
        observed(truth, constant_usage(200, ah=ah, temperature=t), noise=2e-4, seed=k)
        for k, (ah, t) in enumerate([(0.0, 25.0), (0.0, 45.0), (6.0, 25.0), (6.0, 45.0)])
    ]
    fit = fit_ageing(records, estimate=("K_CAL", "K_CYC", "Z_CYC", "EA_CAL"))
    assert fit.parameters.calendar_rate == pytest.approx(0.003, rel=0.05)
    assert fit.parameters.cycle_rate == pytest.approx(0.001, rel=0.1)
    assert fit.parameters.calendar_activation_energy_kj_per_mol == pytest.approx(40.0, rel=0.05)


def test_one_condition_cannot_identify_everything():
    record = observed(CYCLE_ONLY, constant_usage(100))
    with pytest.warns(IdentifiabilityWarning):
        fit = fit_ageing(record, estimate=("K_CAL", "K_CYC", "Z_CYC"))
    assert fit.diagnostics.warnings
    with pytest.warns(IdentifiabilityWarning, match="rank|correlated"):
        fit_ageing(record, estimate=("K_CYC", "Z_CYC", "EA_CYC"))


def test_ageing_fit_validation():
    record = observed(CYCLE_ONLY, constant_usage(20))
    for keywords in (
        {"estimate": ()},
        {"estimate": ("K_CYC", "K_CYC")},
        {"estimate": ("X",)},
        {"bounds": {"EA_CAL": (0.0, 1.0)}},
        {"bounds": {"K_CYC": (0.0, 1.0)}},
        {"initial": AgeingParameters(cycle_exponent=5.0)},
    ):
        with pytest.raises(ParameterError):
            fit_ageing(record, **keywords)
    with pytest.raises(ParameterError):
        fit_ageing([])
    with pytest.raises(ParameterError):
        AgeingRecord.from_arrays(constant_usage(3), [0.0, 0.1])
    with pytest.raises(ParameterError, match="More observed"):
        fit_ageing(AgeingRecord.from_arrays(constant_usage(3), [0.01, np.nan, 0.02]))


def test_forecast_covers_the_true_law():
    usage = constant_usage(300)
    truth = simulate_ageing(CYCLE_ONLY, usage).total
    record = observed(CYCLE_ONLY, constant_usage(120), noise=0.002)
    threshold = float(truth[250])
    forecast = forecast_ageing(
        record, constant_usage(180), threshold=threshold, n_bootstrap=100, block_length=2
    )
    future = truth[120:]
    assert np.mean((future >= forecast.trend[0]) & (future <= forecast.trend[2])) > 0.8
    assert np.all(forecast.observation[2] > forecast.trend[1])
    assert forecast.fraction_reaching_threshold() > 0.8
    low, middle, high = forecast.crossing_quantiles()
    assert low <= 130 <= high  # true crossing is interval 250 - 120
    assert middle == pytest.approx(130, abs=15)
    again = forecast_ageing(
        record, constant_usage(180), threshold=threshold, n_bootstrap=100, block_length=2
    )
    np.testing.assert_array_equal(again.observation, forecast.observation)
    assert next(iter(forecast.to_frame().columns)) == "point"


def test_forecast_validation():
    record = observed(CYCLE_ONLY, constant_usage(20))
    future = constant_usage(5)
    for keywords in (
        {"n_bootstrap": 0},
        {"quantiles": (1.5,)},
        {"block_length": 100},
        {"threshold": np.inf},
    ):
        with pytest.raises(ParameterError):
            forecast_ageing(record, future, **keywords)
    plain = forecast_ageing(record, future, n_bootstrap=5)
    with pytest.raises(ParameterError):
        plain.crossing_quantiles()
    never = forecast_ageing(record, future, n_bootstrap=5, threshold=0.9)
    assert never.fraction_reaching_threshold() == 0.0
    assert np.all(np.isinf(never.crossing_quantiles()))


def test_fit_that_predicts_no_loss_is_flagged():
    # Resistance that falls cannot be followed by a nonnegative power law. The optimiser
    # drives the rate towards zero and stops short of its bound, which must not pass silently.
    usage = UsageProfile.from_arrays(np.ones(20), np.full(20, 2.0), 25.0)
    record = AgeingRecord.from_arrays(usage, -0.05 - 0.002 * np.sin(np.arange(20)))
    with pytest.warns(IdentifiabilityWarning, match="predicts almost no loss"):
        result = fit_ageing(record)
    assert not result.loss_fitted
    rising = simulate_ageing(AgeingParameters(cycle_rate=0.01, cycle_exponent=0.6), usage)
    assert fit_ageing(AgeingRecord.from_arrays(usage, rising.total)).loss_fitted


# ------------------------------------------------------------------ input handling
def test_records_without_observations_do_not_break_the_fit():
    usage = constant_usage(20)
    seen = observed(CYCLE_ONLY, usage)
    unseen = AgeingRecord.from_arrays(usage, np.full(len(usage), np.nan))
    alone = fit_ageing(seen).parameters
    for records in ([unseen, seen], [seen, unseen]):
        assert fit_ageing(records).parameters.cycle_rate == pytest.approx(alone.cycle_rate)
    with pytest.raises(ParameterError, match="More observed losses"):
        fit_ageing(unseen)


def test_direct_construction_is_validated_like_from_arrays():
    usage = UsageProfile([1.0, 1.0], [2.0, 2.0], 25.0)  # type: ignore[arg-type]
    np.testing.assert_array_equal(usage.temperature_c, [25.0, 25.0])
    assert not usage.duration_days.flags.writeable
    with pytest.raises(ParameterError, match="negative"):
        UsageProfile([1.0], [-1.0], [25.0])  # type: ignore[arg-type]
    with pytest.raises(ParameterError, match="loss"):
        AgeingRecord(usage, np.array([0.01, 0.02, 0.03]))
    with pytest.raises(ParameterError, match="finite"):
        AgeingRecord(usage, np.array([0.01, np.inf]))


def test_narrow_thermal_bounds_do_not_need_an_initial_guess():
    time, current = pulses()
    heat = 0.03 * current**2
    temperature = simulate_temperature(time, heat, THERMAL, ambient_c=25.0)
    fit = fit_thermal(
        time, heat, temperature, ambient_c=25.0, bounds={"CTH": (20.0, 45.5), "RTH": (1.0, 9.0)}
    )
    assert fit.parameters.heat_capacity_j_per_k == pytest.approx(45.0, rel=1e-3)
    with pytest.raises(ParameterError, match="Initial CTH"):  # a guess that was given
        fit_thermal(
            time,
            heat,
            temperature,
            ambient_c=25.0,
            bounds={"CTH": (20.0, 45.5)},
            initial_guess={"CTH": 100.0},
        )


def test_ambient_of_the_wrong_length_is_a_parameter_error(ocv):
    time = np.arange(0.0, 100.0)
    ones = np.ones_like(time)
    coupled = ElectroThermalModel(TheveninModel(CELL, ocv), THERMAL)
    for call in (
        lambda: simulate_temperature(time, ones, THERMAL, ambient_c=[25.0, 25.0]),
        lambda: coupled.simulate(time, ones, 0.8, ambient_c=[25.0, 25.0]),
        lambda: fit_thermal(time, ones, 25.0 + 0.01 * time, ambient_c=[25.0, 25.0]),
    ):
        with pytest.raises(ParameterError, match="ambient_c"):
            call()


@pytest.mark.parametrize("capacity", [0.0, -3.0, np.inf, np.nan])
def test_measured_heat_rejects_a_meaningless_capacity(ocv, capacity):
    time = np.arange(0.0, 10.0)
    with pytest.raises(ParameterError, match="capacity_ah"):
        measured_heat_w(
            time,
            np.ones_like(time),
            np.full(time.size, 3.7),
            ocv,
            capacity_ah=capacity,
            initial_soc=0.5,
        )
