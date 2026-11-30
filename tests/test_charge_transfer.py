"""Current-dependent resistance: symmetric Butler-Volmer charge-transfer overpotential."""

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
from celltwin.exceptions import CellTwinWarning, ParameterError
from celltwin.models import charge_transfer_overpotential

F = 96485.33212
R = 8.314462618
TRUE = TheveninParameters(
    0.010, 0.010, 2000.0, 3.0, hysteresis_v=0.012, hysteresis_rate=30.0, exchange_current_a=1.5
)  # values invented for verification


def multi_amplitude_segments(capacity_ah=3.0):
    """Pulse test with four discharge and charge amplitudes at several SOC levels."""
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
def pulses_noise_free():
    return generate_synthetic_dataset(
        multi_amplitude_segments(),
        parameters=TRUE,
        initial_soc=1.0,
        initial_hysteresis=1.0,
        voltage_noise_std_v=0.0,
        seed=2,
    )


def _flat_ocv():
    with pytest.warns(CellTwinWarning, match="not strictly increasing"):
        return OCVCurve([0.0, 1.0], [3.7, 3.7], interpolation="linear")


# ---------------------------------------------------------------------- the overpotential
def test_overpotential_limits_and_symmetry():
    i0, t = 2.0, 25.0
    thermal = R * (t + 273.15) / F
    small = np.array([1e-4, -1e-4])
    np.testing.assert_allclose(
        charge_transfer_overpotential(small, i0, t), small * thermal / i0, rtol=1e-6
    )  # small-signal resistance RT/(F I0)
    large = 200.0
    assert charge_transfer_overpotential(large, i0, t) == pytest.approx(
        2.0 * thermal * np.log(large / i0), rel=1e-4
    )  # Tafel (logarithmic) regime
    assert charge_transfer_overpotential(-3.0, i0, t) == pytest.approx(
        -charge_transfer_overpotential(3.0, i0, t)
    )
    ratio = charge_transfer_overpotential(5.0, i0, 40.0) / charge_transfer_overpotential(
        5.0, i0, -20.0
    )
    assert ratio == pytest.approx((40.0 + 273.15) / (-20.0 + 273.15))


def test_effective_resistance_falls_with_current():
    currents = np.array([0.5, 1.0, 3.0, 6.0, 12.0])
    resistance = charge_transfer_overpotential(currents, 1.0, 25.0) / currents
    assert np.all(np.diff(resistance) < 0)


# ---------------------------------------------------------------------- parameters and solver
def test_parameter_field_and_structure():
    assert TRUE.has_charge_transfer
    assert TRUE.needs_temperature
    assert "I0" in TRUE.symbols
    assert TheveninParameters.from_dict(TRUE.to_dict()) == TRUE
    assert not TheveninParameters(0.01, 0.01, 1e3, 3.0).needs_temperature
    table = SOCDependentParameters.from_constant(TRUE, [0.0, 1.0])
    assert table.exchange_current_a == pytest.approx(1.5)
    assert SOCDependentParameters.from_dict(table.to_dict()).exchange_current_a == pytest.approx(
        1.5
    )
    with pytest.raises(ParameterError, match="positive"):
        TheveninParameters(0.01, 0.01, 1e3, 3.0, exchange_current_a=-1.0)


def test_terminal_voltage_includes_overpotential(rng):
    params = TheveninParameters(0.02, 0.01, 500.0, 3.0, exchange_current_a=0.8)
    time = np.sort(np.concatenate(([0.0, 300.0], rng.uniform(0, 300, 100))))
    current = np.full(time.size, 4.0)
    temperature = np.linspace(10.0, 20.0, time.size)
    result = TheveninModel(params, _flat_ocv()).simulate(
        time, current, 0.8, temperature_c=temperature
    )
    eta = charge_transfer_overpotential(current, 0.8, temperature)
    vp = 4.0 * 0.01 * -np.expm1(-time / 5.0)
    np.testing.assert_allclose(result.terminal_voltage_v, 3.7 - 4.0 * 0.02 - eta - vp, rtol=1e-12)
    np.testing.assert_allclose(result.charge_transfer_overpotential_v, eta)
    assert "charge_transfer_overpotential_v" in result.to_frame().columns


def test_temperature_is_required(ocv):
    with pytest.raises(ParameterError, match="Butler-Volmer"):
        TheveninModel(TRUE, ocv).simulate([0.0, 1.0], [1.0, 1.0], 0.5)


def test_temperature_dependent_exchange_current(ocv, rng):
    cold = TRUE.with_values(exchange_current_a=0.3)
    warm = TRUE.with_values(exchange_current_a=3.0)
    model = TemperatureDependentParameters([0.0, 40.0], [cold, warm])
    snapshot = model.at_temperature(20.0)
    expected = np.exp(np.interp(1 / 293.15, [1 / 313.15, 1 / 273.15], [np.log(3.0), np.log(0.3)]))
    assert snapshot.exchange_current_a == pytest.approx(expected, rel=1e-12)
    time = np.sort(np.concatenate(([0.0, 1800.0], rng.uniform(0, 1800, 300))))
    current = rng.uniform(-3.0, 6.0, time.size)
    a = TheveninModel(model, ocv).simulate(time, current, 0.8, temperature_c=20.0)
    b = TheveninModel(snapshot, ocv).simulate(time, current, 0.8, temperature_c=20.0)
    np.testing.assert_allclose(a.terminal_voltage_v, b.terminal_voltage_v, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------- estimation
def test_noise_free_recovery_with_exchange_current(ocv, pulses_noise_free):
    data = pulses_noise_free
    symbols = ["R0", "R1", "C1", "M", "GAMMA", "I0"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        result = fit_thevenin(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            parameters=symbols,
            initial_soc=1.0,
            initial_hysteresis=1.0,
            temperature_c=data.temperature_c,
        )
    for symbol in symbols:
        assert result.estimates[symbol].value == pytest.approx(TRUE.get(symbol), rel=1e-5)
    assert "Butler-Volmer" in result.summary()


def test_fit_requires_temperature_for_exchange_current(ocv, pulses_noise_free):
    data = pulses_noise_free
    with pytest.raises(ParameterError, match="temperature_c is required"):
        fit_thevenin(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            parameters=["R0", "R1", "C1", "I0"],
            initial_soc=1.0,
        )


def test_soc_dependent_fit_with_scalar_exchange_current(ocv):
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
        seed=2,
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
            parameters=["R0", "I0"],
            initial_guess=TRUE.with_values(exchange_current_a=0.5),
            temperature_c=data.temperature_c,
        )
    visited = breakpoints >= 0.4
    np.testing.assert_allclose(result.parameters.r0_ohm[visited], truth.r0_ohm[visited], rtol=1e-4)
    assert result.estimates["I0"].value == pytest.approx(1.5, rel=1e-4)


def test_global_arrhenius_fit_recovers_exchange_current_energy(ocv):
    from celltwin.data.synthetic import sample_segments
    from celltwin.estimation import CalibrationRecord, fit_thevenin_arrhenius

    def at(temperature_c):
        factor = np.exp(-40e3 / R * (1 / (temperature_c + 273.15) - 1 / 298.15))  # I0 grows with T
        return TRUE.with_values(exchange_current_a=1.5 * factor)

    grid = np.linspace(-30.0, 50.0, 17)
    truth = TemperatureDependentParameters(grid, [at(t) for t in grid])
    rng = np.random.default_rng(1)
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
            parameters=["R0", "R1", "C1", "M", "GAMMA", "I0"],
            constant_in_temperature=["R0", "R1", "C1", "M", "GAMMA"],
            reference_temperature_c=25.0,
        )
    assert fit.activation_energies_kj_per_mol["I0"] == pytest.approx(-40.0, abs=1e-3)
    assert fit.estimates["I0"].value == pytest.approx(1.5, rel=1e-5)


@pytest.mark.filterwarnings("ignore:Evaluation data are identical")
def test_twin_passes_temperature_automatically(ocv, pulses_noise_free):
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CellTwinWarning)
        cell.fit(
            pulses_noise_free,
            parameters=["R0", "R1", "C1", "M", "GAMMA", "I0"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        evaluation = cell.evaluate(pulses_noise_free, initial_soc=1.0, initial_hysteresis=1.0)
    assert cell.parameters.exchange_current_a == pytest.approx(1.5, rel=1e-5)
    assert evaluation.metrics.rmse_v < 1e-6
    missing = CyclingData.from_arrays(
        pulses_noise_free.time_s, pulses_noise_free.current_a, pulses_noise_free.voltage_v
    )
    with pytest.raises(ParameterError, match="temperature_c column"):
        cell.evaluate(missing, initial_soc=1.0)
