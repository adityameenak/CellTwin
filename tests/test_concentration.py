"""Concentration (diffusion) overpotential: first-order diffusion state, Nernstian output."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    OCVCurve,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
    fit_thevenin,
    fit_thevenin_soc_dependent,
)
from celltwin.data import CyclingData
from celltwin.data.synthetic import generate_synthetic_dataset, synthetic_ocv_curve
from celltwin.estimation.parameter_fitting import limiting_current_floor
from celltwin.exceptions import CellTwinWarning, OperatingLimitWarning, ParameterError
from celltwin.models import concentration_overpotential, integrate_diffusion_state

F = 96485.33212
R = 8.314462618
TRUE = TheveninParameters(
    0.010,
    0.010,
    2000.0,
    3.0,
    hysteresis_v=0.012,
    hysteresis_rate=30.0,
    exchange_current_a=1.5,
    limiting_current_a=20.0,
    diffusion_time_s=4.0,
)  # values invented for verification; tau1 = 20 s, tau_d = 4 s
SYMBOLS = ["R0", "R1", "C1", "M", "GAMMA", "I0", "ILIM", "TAUD"]


def multi_amplitude_segments(capacity_ah=3.0):
    """Pulse test with four discharge and charge amplitudes (up to 4C) at several SOC levels."""
    segments = [(60.0, 0.0)]
    for _ in range(6):
        for c_rate in (0.5, 1.0, 2.0, 4.0):
            segments += [
                (10.0, c_rate * capacity_ah),
                (40.0, 0.0),
                (10.0, -0.5 * c_rate * capacity_ah),
                (40.0, 0.0),
            ]
        segments += [(720.0, 0.5 * capacity_ah), (600.0, 0.0)]
    return segments


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


@pytest.fixture(scope="module")
def pulses():
    return generate_synthetic_dataset(
        multi_amplitude_segments(),
        parameters=TRUE,
        initial_soc=1.0,
        initial_hysteresis=1.0,
        voltage_noise_std_v=0.0,
        seed=3,
    )


def _flat_ocv():
    with pytest.warns(CellTwinWarning, match="not strictly increasing"):
        return OCVCurve([0.0, 1.0], [3.7, 3.7], interpolation="linear")


# ---------------------------------------------------------------------- the overpotential
def test_overpotential_limits_symmetry_and_domain():
    t = 25.0
    thermal = R * (t + 273.15) / F
    small = np.array([1e-5, -1e-5])
    np.testing.assert_allclose(
        concentration_overpotential(small, t), 2.0 * thermal * small, rtol=1e-8
    )  # linear regime: an RC branch with R = 2RT/(F I_lim)
    assert concentration_overpotential(0.5, t) == pytest.approx(thermal * np.log(3.0))
    assert concentration_overpotential(-0.7, t) == pytest.approx(
        -concentration_overpotential(0.7, t)
    )
    assert np.all(np.isnan(concentration_overpotential([1.0, -1.0, 1.5], t)))
    ratio = concentration_overpotential(0.4, 40.0) / concentration_overpotential(0.4, -20.0)
    assert ratio == pytest.approx((40.0 + 273.15) / (-20.0 + 273.15))


@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_diffusion_state_step_response(rng, interpolation):
    time = np.sort(np.concatenate(([0.0, 50.0], rng.uniform(0, 50, 200))))
    current = np.full(time.size, 6.0)
    state = integrate_diffusion_state(time, current, 20.0, 4.0, 0.0, interpolation)
    np.testing.assert_allclose(state, 0.3 * -np.expm1(-time / 4.0), rtol=1e-12, atol=1e-15)


def test_diffusion_state_stays_within_current_range(rng):
    time = np.sort(np.concatenate(([0.0, 600.0], rng.uniform(0, 600, 2000))))
    current = rng.uniform(-9.0, 12.0, time.size)
    state = integrate_diffusion_state(time, current, 12.0 * 1.001, 3.0)
    assert np.all(np.abs(state) < 1.0)
    assert state.max() <= 12.0 / (12.0 * 1.001) + 1e-15


# ---------------------------------------------------------------------- parameters and solver
def test_parameter_fields_and_structure():
    assert TRUE.has_concentration
    assert TRUE.needs_temperature
    assert {"ILIM", "TAUD"} <= set(TRUE.symbols)
    assert TheveninParameters.from_dict(TRUE.to_dict()) == TRUE
    only_conc = TheveninParameters(
        0.01, 0.01, 1e3, 3.0, limiting_current_a=10.0, diffusion_time_s=5.0
    )
    assert only_conc.needs_temperature
    assert not only_conc.has_charge_transfer
    with pytest.raises(ParameterError, match="both be given"):
        TheveninParameters(0.01, 0.01, 1e3, 3.0, limiting_current_a=10.0)
    table = SOCDependentParameters.from_constant(TRUE, [0.0, 1.0])
    assert table.get("ILIM") == pytest.approx(20.0)
    assert table.get("TAUD") == pytest.approx(4.0)
    restored = SOCDependentParameters.from_dict(table.to_dict())
    assert restored.limiting_current_a == pytest.approx(20.0)
    assert restored.resampled([0.0, 0.5, 1.0]).diffusion_time_s == pytest.approx(4.0)


def test_terminal_voltage_includes_concentration_overpotential(rng):
    params = TheveninParameters(
        0.02, 0.01, 500.0, 3.0, limiting_current_a=10.0, diffusion_time_s=8.0
    )
    time = np.sort(np.concatenate(([0.0, 300.0], rng.uniform(0, 300, 100))))
    current = np.full(time.size, 4.0)
    temperature = np.linspace(10.0, 20.0, time.size)
    result = TheveninModel(params, _flat_ocv()).simulate(
        time, current, 0.8, temperature_c=temperature
    )
    x = 0.4 * -np.expm1(-time / 8.0)
    eta = R * (temperature + 273.15) / F * np.log((1 + x) / (1 - x))
    vp = 4.0 * 0.01 * -np.expm1(-time / 5.0)
    np.testing.assert_allclose(result.terminal_voltage_v, 3.7 - 4.0 * 0.02 - vp - eta, rtol=1e-12)
    np.testing.assert_allclose(result.diffusion_state, x, rtol=1e-12, atol=1e-15)
    columns = result.to_frame().columns
    assert {"diffusion_state", "concentration_overpotential_v"} <= set(columns)


def test_sustained_limiting_current_gives_nan_and_warning():
    params = TheveninParameters(
        0.02, 0.01, 500.0, 3.0, limiting_current_a=5.0, diffusion_time_s=2.0
    )
    time = np.arange(0.0, 60.0, 0.5)
    current = np.full(time.size, 6.0)  # above the limiting current, sustained
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        ocv = _flat_ocv()
    with pytest.warns(OperatingLimitWarning, match="limiting current"):
        result = TheveninModel(params, ocv).simulate(time, current, 0.9, temperature_c=25.0)
    undefined = np.isnan(result.terminal_voltage_v)
    assert undefined.any()
    assert not undefined[0]
    np.testing.assert_array_equal(undefined, np.abs(result.diffusion_state) >= 1.0)


def test_temperature_is_required(ocv):
    params = TheveninParameters(
        0.01, 0.01, 1e3, 3.0, limiting_current_a=10.0, diffusion_time_s=5.0
    )
    with pytest.raises(ParameterError, match="concentration"):
        TheveninModel(params, ocv).simulate([0.0, 1.0], [1.0, 1.0], 0.5)


def test_temperature_dependent_concentration_parameters(ocv, rng):
    cold = TRUE.with_values(limiting_current_a=12.0, diffusion_time_s=20.0)
    warm = TRUE.with_values(limiting_current_a=30.0, diffusion_time_s=2.0)
    model = TemperatureDependentParameters([0.0, 40.0], [cold, warm])
    snapshot = model.at_temperature(20.0)
    w = (1 / 293.15 - 1 / 273.15) / (1 / 313.15 - 1 / 273.15)
    assert snapshot.limiting_current_a == pytest.approx(12.0 ** (1 - w) * 30.0**w, rel=1e-12)
    assert snapshot.diffusion_time_s == pytest.approx(20.0 ** (1 - w) * 2.0**w, rel=1e-12)
    time = np.sort(np.concatenate(([0.0, 1800.0], rng.uniform(0, 1800, 300))))
    current = rng.uniform(-3.0, 6.0, time.size)
    a = TheveninModel(model, ocv).simulate(time, current, 0.8, temperature_c=20.0)
    b = TheveninModel(snapshot, ocv).simulate(time, current, 0.8, temperature_c=20.0)
    np.testing.assert_allclose(a.terminal_voltage_v, b.terminal_voltage_v, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------- estimation
def test_noise_free_recovery_of_all_eight_parameters(ocv, pulses):
    data = pulses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        result = fit_thevenin(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            parameters=SYMBOLS,
            initial_soc=1.0,
            initial_hysteresis=1.0,
            temperature_c=data.temperature_c,
        )
    for symbol in SYMBOLS:
        assert result.estimates[symbol].value == pytest.approx(TRUE.get(symbol), rel=1e-4)
    assert "concentration" in result.summary()


def test_default_limiting_current_bound_keeps_the_model_defined(ocv, pulses):
    floor = limiting_current_floor(pulses.current_a)
    assert floor == pytest.approx(1.001 * 12.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        result = fit_thevenin(
            pulses.time_s,
            pulses.current_a,
            pulses.voltage_v,
            ocv,
            3.0,
            parameters=["R0", "R1", "C1", "ILIM", "TAUD"],
            initial_soc=1.0,
            temperature_c=pulses.temperature_c,
        )
    assert result.estimates["ILIM"].lower_bound == pytest.approx(floor)
    assert np.all(np.isfinite(result.simulation.terminal_voltage_v))


def test_fit_requires_temperature(ocv, pulses):
    with pytest.raises(ParameterError, match="temperature_c is required"):
        fit_thevenin(
            pulses.time_s,
            pulses.current_a,
            pulses.voltage_v,
            ocv,
            3.0,
            parameters=["R0", "R1", "C1", "ILIM", "TAUD"],
            initial_soc=1.0,
        )


def test_soc_dependent_fit_with_scalar_concentration_parameters(ocv):
    breakpoints = np.array([0.1, 0.4, 0.7, 1.0])
    truth = SOCDependentParameters.from_constant(TRUE, breakpoints).with_values(
        r0_ohm=0.010 + 0.006 * (1 - breakpoints) ** 2
    )
    data = generate_synthetic_dataset(
        multi_amplitude_segments(),
        parameters=truth,
        initial_soc=1.0,
        initial_hysteresis=1.0,
        voltage_noise_std_v=0.0,
        seed=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        result = fit_thevenin_soc_dependent(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            breakpoints,
            initial_soc=1.0,
            initial_hysteresis=1.0,
            parameters=["R0", "ILIM", "TAUD"],
            initial_guess=TRUE.with_values(limiting_current_a=40.0, diffusion_time_s=10.0),
            temperature_c=data.temperature_c,
        )
    visited = breakpoints >= 0.4
    np.testing.assert_allclose(result.parameters.r0_ohm[visited], truth.r0_ohm[visited], rtol=1e-4)
    assert result.estimates["ILIM"].value == pytest.approx(20.0, rel=1e-4)
    assert result.estimates["TAUD"].value == pytest.approx(4.0, rel=1e-4)


def test_global_arrhenius_fit_recovers_concentration_energies(ocv):
    from celltwin.data.synthetic import sample_segments
    from celltwin.estimation import CalibrationRecord, fit_thevenin_arrhenius

    def arrhenius(value, energy_kj, temperature_c):
        return value * np.exp(energy_kj * 1e3 / R * (1 / (temperature_c + 273.15) - 1 / 298.15))

    def at(temperature_c):
        return TRUE.with_values(
            limiting_current_a=arrhenius(25.0, -15.0, temperature_c),
            diffusion_time_s=arrhenius(4.0, 30.0, temperature_c),
        )

    grid = np.linspace(-30.0, 50.0, 17)
    truth = TemperatureDependentParameters(grid, [at(t) for t in grid])
    rng = np.random.default_rng(4)
    records = []
    for ambient in (0.0, 25.0, 40.0):
        time, current = sample_segments(multi_amplitude_segments(), jitter_fraction=0.2, rng=rng)
        temperature = np.full(time.size, ambient)
        sim = TheveninModel(truth, ocv).simulate(
            time, current, 1.0, initial_hysteresis=1.0, temperature_c=temperature
        )
        data = CyclingData.from_arrays(
            time, current, sim.terminal_voltage_v, temperature_c=temperature
        )
        records.append(CalibrationRecord(data, ocv, 3.0, 1.0, 1.0, f"{ambient:g}"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        fit = fit_thevenin_arrhenius(
            records,
            parameters=SYMBOLS,
            constant_in_temperature=["R0", "R1", "C1", "M", "GAMMA", "I0"],
            reference_temperature_c=25.0,
        )
    assert fit.activation_energies_kj_per_mol["ILIM"] == pytest.approx(-15.0, abs=1e-3)
    assert fit.activation_energies_kj_per_mol["TAUD"] == pytest.approx(30.0, abs=1e-3)
    assert fit.estimates["TAUD"].value == pytest.approx(4.0, rel=1e-5)


@pytest.mark.filterwarnings("ignore:Evaluation data are identical")
def test_twin_passes_temperature_automatically(ocv, pulses):
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        cell.fit(pulses, parameters=SYMBOLS, initial_soc=1.0, initial_hysteresis=1.0)
        evaluation = cell.evaluate(pulses, initial_soc=1.0, initial_hysteresis=1.0)
    assert cell.parameters.limiting_current_a == pytest.approx(20.0, rel=1e-4)
    assert evaluation.metrics.rmse_v < 1e-6
