"""Temperature-dependent parameters: Arrhenius interpolation, scheduling, Arrhenius fits."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
    fit_thevenin,
)
from celltwin.data import CyclingData
from celltwin.data.synthetic import (
    generate_synthetic_dataset,
    hppc_like_segments,
    random_dynamic_segments,
    synthetic_ocv_curve,
)
from celltwin.estimation import fit_arrhenius
from celltwin.exceptions import IdentifiabilityWarning, ParameterError
from celltwin.models import GAS_CONSTANT

KELVIN = 273.15


def arrhenius(reference, activation_j, temperature_c, reference_c=25.0):
    return reference * np.exp(
        activation_j
        / GAS_CONSTANT
        * (1.0 / (np.asarray(temperature_c) + KELVIN) - 1.0 / (reference_c + KELVIN))
    )


def constant_set(temperature_c, capacity=3.0):
    """Synthetic Arrhenius truth (values invented): resistances fall with temperature."""
    return TheveninParameters(
        r0_ohm=float(arrhenius(0.015, 25e3, temperature_c)),
        r1_ohm=float(arrhenius(0.010, 40e3, temperature_c)),
        c1_farad=float(arrhenius(2000.0, -5e3, temperature_c)),
        capacity_ah=capacity,
        hysteresis_v=float(arrhenius(0.015, 10e3, temperature_c)),
        hysteresis_rate=20.0,
    )


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


@pytest.fixture
def three_temperatures():
    temperatures = [-10.0, 10.0, 40.0]
    return TemperatureDependentParameters(
        temperatures,
        [constant_set(t, c) for t, c in zip(temperatures, [2.6, 2.8, 3.0], strict=True)],
    )


# ---------------------------------------------------------------------- representation
def test_exact_at_calibration_temperatures(three_temperatures):
    for temperature, expected in zip(
        three_temperatures.temperatures_c, three_temperatures.parameter_sets, strict=True
    ):
        values = three_temperatures.evaluate([0.5], [temperature])
        assert values.r0_ohm[0] == pytest.approx(expected.r0_ohm, rel=1e-12)
        assert values.r1_ohm[0] == pytest.approx(expected.r1_ohm, rel=1e-12)
        assert values.hysteresis_v[0] == pytest.approx(expected.hysteresis_v, rel=1e-12)


def test_interpolation_reproduces_arrhenius_law(three_temperatures):
    """ln p is linear in 1/T between neighbours, so a pure Arrhenius law is reproduced."""
    temperatures = np.array([-5.0, 0.0, 17.5, 25.0, 33.0])
    values = three_temperatures.evaluate(np.full(5, 0.5), temperatures)
    np.testing.assert_allclose(values.r0_ohm, arrhenius(0.015, 25e3, temperatures), rtol=1e-12)
    np.testing.assert_allclose(values.r1_ohm, arrhenius(0.010, 40e3, temperatures), rtol=1e-12)
    np.testing.assert_allclose(values.c1_farad, arrhenius(2000.0, -5e3, temperatures), rtol=1e-12)


def test_end_values_held_and_capacity_interpolated(three_temperatures):
    cold = three_temperatures.evaluate([0.5], [-30.0])
    assert cold.r0_ohm[0] == pytest.approx(three_temperatures.parameter_sets[0].r0_ohm)
    assert three_temperatures.capacity_at(0.0) == pytest.approx(2.7)
    assert three_temperatures.capacity_at(60.0) == pytest.approx(3.0)
    snapshot = three_temperatures.at_temperature(25.0)
    assert isinstance(snapshot, TheveninParameters)
    assert snapshot.r0_ohm == pytest.approx(0.015, rel=1e-12)
    assert snapshot.capacity_ah == pytest.approx(2.9)
    assert snapshot.has_hysteresis
    reduced = three_temperatures.without(10.0)
    assert reduced.temperatures_c.tolist() == [-10.0, 40.0]
    assert "temperature_c" in three_temperatures.table().columns


def test_soc_tables_across_temperature():
    breakpoints = np.array([0.0, 0.5, 1.0])
    sets = [
        SOCDependentParameters.from_constant(constant_set(t), breakpoints).with_values(
            r0_ohm=float(arrhenius(0.015, 25e3, t)) * np.array([1.5, 1.0, 1.2])
        )
        for t in (0.0, 40.0)
    ]
    model = TemperatureDependentParameters([0.0, 40.0], sets)
    values = model.evaluate([0.0, 0.25, 1.0], [20.0, 20.0, 20.0])
    r0_20 = float(arrhenius(0.015, 25e3, 20.0))
    np.testing.assert_allclose(values.r0_ohm, r0_20 * np.array([1.5, 1.25, 1.2]), rtol=1e-12)
    assert isinstance(model.at_temperature(20.0), SOCDependentParameters)


@pytest.mark.parametrize(
    ("temperatures", "sets", "message"),
    [
        ([25.0], [constant_set(25.0)], "At least two"),
        ([25.0, 10.0], [constant_set(25.0), constant_set(10.0)], "strictly increasing"),
        ([0.0, 25.0], [constant_set(0.0)], "parameter sets for"),
        (
            [0.0, 25.0],
            [constant_set(0.0), TheveninParameters(0.01, 0.01, 1000.0, 3.0)],
            "share type",
        ),
        ([-300.0, 25.0], [constant_set(0.0), constant_set(25.0)], "above 0 K"),
    ],
)
def test_invalid_temperature_sets(temperatures, sets, message):
    with pytest.raises(ParameterError, match=message):
        TemperatureDependentParameters(temperatures, sets)


# ---------------------------------------------------------------------- simulation
def test_constant_temperature_equals_isothermal_snapshot(three_temperatures, ocv, rng):
    time = np.sort(np.concatenate(([0.0, 3600.0], rng.uniform(0, 3600, 500))))
    current = rng.uniform(-3.0, 6.0, time.size)
    scheduled = TheveninModel(three_temperatures, ocv).simulate(
        time, current, 0.8, initial_hysteresis=1.0, temperature_c=5.0
    )
    snapshot = TheveninModel(three_temperatures.at_temperature(5.0), ocv).simulate(
        time, current, 0.8, initial_hysteresis=1.0
    )
    np.testing.assert_allclose(
        scheduled.terminal_voltage_v, snapshot.terminal_voltage_v, rtol=0, atol=1e-12
    )
    assert "temperature_c" in scheduled.to_frame().columns


def test_resistance_follows_instantaneous_temperature(three_temperatures, ocv):
    time = np.array([0.0, 1.0, 2.0, 3.0])
    current = np.array([0.0, 3.0, 3.0, 3.0])
    temperature = np.array([-10.0, -10.0, 40.0, 40.0])
    result = TheveninModel(three_temperatures, ocv).simulate(
        time, current, 0.8, temperature_c=temperature
    )
    params = three_temperatures.parameter_sets
    drop_cold = result.ocv_v[1] - result.terminal_voltage_v[1] - result.polarization_voltage_v[1]
    drop_hot = result.ocv_v[2] - result.terminal_voltage_v[2] - result.polarization_voltage_v[2]
    hysteresis = result.hysteresis_voltage_v
    assert drop_cold + hysteresis[1] == pytest.approx(3.0 * params[0].r0_ohm, rel=1e-9)
    assert drop_hot + hysteresis[2] == pytest.approx(3.0 * params[2].r0_ohm, rel=1e-9)


def test_temperature_input_validation(three_temperatures, ocv):
    model = TheveninModel(three_temperatures, ocv)
    with pytest.raises(ParameterError, match="temperature_c is required"):
        model.simulate([0.0, 1.0], [1.0, 1.0], 0.5)
    with pytest.raises(ParameterError, match="non-finite"):
        model.simulate([0.0, 1.0], [1.0, 1.0], 0.5, temperature_c=[25.0, np.nan])


# ---------------------------------------------------------------------- Arrhenius fit
def test_fit_arrhenius_recovers_law():
    temperatures = np.array([-20.0, -10.0, 0.0, 10.0, 25.0, 40.0])
    fit = fit_arrhenius(temperatures, arrhenius(0.02, 30e3, temperatures))
    assert fit.reference_value == pytest.approx(0.02, rel=1e-10)
    assert fit.activation_energy_kj_per_mol == pytest.approx(30.0, rel=1e-10)
    assert fit.r_squared == pytest.approx(1.0)
    np.testing.assert_allclose(fit.relative_residuals, 0.0, atol=1e-12)
    assert fit.predict(25.0) == pytest.approx(0.02)
    with pytest.raises(ParameterError, match="positive"):
        fit_arrhenius([0.0, 25.0], [0.01, -0.01])
    with pytest.raises(ParameterError, match="two distinct"):
        fit_arrhenius([25.0, 25.0], [0.01, 0.02])


# ---------------------------------------------------------------------- workflow
def test_calibrate_per_temperature_and_predict_unseen_temperature(ocv):
    """Leave-one-temperature-out on synthetic Arrhenius truth: interpolation predicts 10 degC."""

    def dataset(temperature, segments, soc0):
        data = generate_synthetic_dataset(
            segments,
            parameters=constant_set(temperature),
            initial_soc=soc0,
            initial_hysteresis=1.0,
            voltage_noise_std_v=0.0,
            seed=4,
        )
        frame = data.frame.copy()
        frame["temperature_c"] = temperature
        return CyclingData.from_arrays(
            frame.time_s, frame.current_a, frame.voltage_v, temperature_c=frame.temperature_c
        )

    calibration_temperatures = [-10.0, 25.0, 40.0]
    fitted = []
    for temperature in calibration_temperatures:
        data = dataset(temperature, hppc_like_segments(3.0), 1.0)
        fit = fit_thevenin(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            parameters=["R0", "R1", "C1", "M", "GAMMA"],
            initial_soc=1.0,
            initial_hysteresis=1.0,
        )
        fitted.append(fit.parameters)
    model = TemperatureDependentParameters(calibration_temperatures, fitted)

    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    cell.set_parameters(parameters=model)
    unseen = dataset(10.0, random_dynamic_segments(3.0, duration_s=3600.0, seed=8), 0.8)
    evaluation = cell.evaluate(unseen, initial_soc=0.8, initial_hysteresis=1.0)
    # truth is Arrhenius except for gamma (constant), so interpolation is exact
    assert evaluation.metrics.rmse_v < 1e-6
    assert evaluation.simulation.temperature_c[0] == 10.0
    assert "TemperatureDependentParameters" in cell.summary()

    no_temperature = CyclingData.from_arrays(unseen.time_s, unseen.current_a, unseen.voltage_v)
    with pytest.raises(ParameterError, match="temperature_c column"):
        cell.evaluate(no_temperature, initial_soc=0.8)


# ---------------------------------------------------------------------- global Arrhenius fit
def _arrhenius_records(ocv, truth_sets, ambient_temperatures, breakpoints=None):
    """Synthetic records with self-heating ramps, simulated from temperature-scheduled truth."""
    from celltwin.data.synthetic import sample_segments
    from celltwin.estimation import CalibrationRecord

    grid = np.linspace(-30.0, 50.0, 17)
    truth = TemperatureDependentParameters(grid, [truth_sets(t) for t in grid])
    rng = np.random.default_rng(0)
    records = []
    for ambient in ambient_temperatures:
        time, current = sample_segments(hppc_like_segments(3.0), jitter_fraction=0.2, rng=rng)
        heat = np.cumsum(np.abs(current) * np.concatenate(([0.0], np.diff(time)))) / 3600.0
        temperature = ambient + heat  # +1 degC per Ah of throughput (invented)
        sim = TheveninModel(truth, ocv).simulate(
            time, current, 1.0, initial_hysteresis=1.0, temperature_c=temperature
        )
        data = CyclingData.from_arrays(
            time, current, sim.terminal_voltage_v, temperature_c=temperature
        )
        records.append(CalibrationRecord(data, ocv, 3.0, 1.0, 1.0, f"{ambient:g} degC"))
    return records


def test_global_arrhenius_fit_recovers_laws(ocv):
    from celltwin.estimation import fit_thevenin_arrhenius

    records = _arrhenius_records(ocv, constant_set, (-10.0, 10.0, 40.0))
    # an off-centre reference couples reference values and activation energies ...
    with pytest.warns(IdentifiabilityWarning) as record:
        fit = fit_thevenin_arrhenius(records, reference_temperature_c=25.0)
    assert any("EA_R0 are strongly correlated" in str(w.message) for w in record)
    # ... the default (1/T centroid) weakens that coupling and gives the same laws
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        centred = fit_thevenin_arrhenius(records)
    assert centred.activation_energies_kj_per_mol["R1"] == pytest.approx(40.0, abs=1e-4)

    def rho(result, symbol):
        frame = result.diagnostics.correlation_frame()
        return abs(frame.loc[symbol, f"EA_{symbol}"])

    for symbol in ("R0", "R1", "C1"):
        assert rho(centred, symbol) < rho(fit, symbol)
    truth = {"R0": (0.015, 25.0), "R1": (0.010, 40.0), "C1": (2000.0, -5.0), "M": (0.015, 10.0)}
    for symbol, (reference, energy) in truth.items():
        assert fit.estimates[symbol].value == pytest.approx(reference, rel=1e-6)
        assert fit.activation_energies_kj_per_mol[symbol] == pytest.approx(energy, abs=1e-4)
    assert fit.activation_energies_kj_per_mol["GAMMA"] == pytest.approx(0.0, abs=1e-4)
    assert all(m.rmse_v < 1e-6 for m in fit.record_metrics.values())
    assert isinstance(fit.parameters, TemperatureDependentParameters)
    assert "Global Arrhenius fit over 3 records" in fit.summary()


def test_global_fit_with_r0_table_and_constant_symbol(ocv):
    from celltwin.estimation import fit_thevenin_arrhenius

    breakpoints = np.array([0.0, 0.5, 1.0])
    shape = np.array([1.4, 1.0, 1.2])

    def tabulated(t):
        base = constant_set(t)
        return SOCDependentParameters.from_constant(base, breakpoints).with_values(
            r0_ohm=base.r0_ohm * shape
        )

    records = _arrhenius_records(ocv, tabulated, (0.0, 30.0))
    with pytest.warns(IdentifiabilityWarning):
        fit = fit_thevenin_arrhenius(
            records,
            soc_breakpoints=breakpoints,
            constant_in_temperature=["GAMMA"],
            reference_temperature_c=25.0,
        )
    visited = breakpoints >= 0.1  # SOC stays above ~0.1 in these records
    table = np.array([fit.estimates[f"R0@{b:g}"].value for b in breakpoints])
    np.testing.assert_allclose(table[visited], 0.015 * shape[visited], rtol=1e-5)
    assert "EA_GAMMA" not in fit.estimates
    assert fit.estimates["GAMMA"].value == pytest.approx(20.0, rel=1e-5)


def test_global_fit_input_validation(ocv):
    from celltwin.estimation import fit_thevenin_arrhenius

    records = _arrhenius_records(ocv, constant_set, (0.0, 30.0))
    with pytest.raises(ParameterError, match="At least two"):
        fit_thevenin_arrhenius(records[:1])
    with pytest.raises(ParameterError, match="must include R0"):
        fit_thevenin_arrhenius(records, parameters=["R0", "R1"])
    with pytest.raises(ParameterError, match="pairs"):
        fit_thevenin_arrhenius(records, parameters=["R0", "R1", "C1", "M"])
