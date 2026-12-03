"""Tests of the optional PyBaMM single-particle models.

Everything here is checked against synthetic data from the same models or against exact
relations; none of it shows that a model describes a real cell.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from celltwin.exceptions import (
    IdentifiabilityWarning,
    OperatingLimitWarning,
    OptionalDependencyError,
    ParameterError,
)
from celltwin.models.electrical import integrate_soc_change
from celltwin.models.electrochemical import (
    ElectrochemicalModel,
    ElectrochemicalParameters,
    StoichiometryWindow,
    average_current,
    import_pybamm,
)
from celltwin.models.ocv import OCVCurve
from celltwin.models.thermal import ThermalParameters

CAPACITY_AH = 3.0


def test_average_current_conserves_charge():
    time = np.array([0.0, 0.3, 0.9, 1.4, 2.0, 3.5, 4.0])
    current = np.array([1.0, 3.0, -2.0, 4.0, 0.5, 2.0, 7.0])
    edges, steps = average_current(time, current, 1.0)
    charge = np.concatenate(([0.0], np.cumsum(current[:-1] * np.diff(time))))
    averaged = np.concatenate(([0.0], np.cumsum(steps * np.diff(edges))))
    np.testing.assert_allclose(averaged, np.interp(edges, time, charge), atol=1e-12)
    assert edges[0] == time[0]
    assert edges[-1] == time[-1]


def test_average_current_without_step_only_merges_equal_neighbours():
    time = np.arange(7.0)
    current = np.array([0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 9.0])
    edges, steps = average_current(time, current, None)
    np.testing.assert_array_equal(edges, [0.0, 2.0, 5.0, 6.0])
    np.testing.assert_array_equal(steps, [0.0, 2.0, 0.0])
    # a long rest stays one interval however finely it is averaged
    edges, steps = average_current(np.arange(0.0, 100.0, 0.1), np.zeros(1000), 1.0)
    assert steps.size == 1
    with pytest.raises(ParameterError):
        average_current(time, current, 0.0)


def test_validation_of_values():
    with pytest.raises(ParameterError):
        StoichiometryWindow(x0=0.5, x100=0.4, y0=0.9, y100=0.3)
    with pytest.raises(ParameterError):
        StoichiometryWindow(x0=0.0, x100=1.2, y0=0.9, y100=0.3)
    with pytest.raises(ParameterError):
        ElectrochemicalParameters(negative_diffusivity_scale=0.0)
    with pytest.raises(ParameterError):
        ElectrochemicalParameters(contact_resistance_ohm=-1.0)
    x, y = StoichiometryWindow(0.1, 0.9, 0.8, 0.2).at(0.5)
    assert float(x) == pytest.approx(0.5)
    assert float(y) == pytest.approx(0.5)


def test_missing_pybamm_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pybamm", None)
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")
    with pytest.raises(OptionalDependencyError, match=r"celltwin\[pybamm\]"):
        import_pybamm()


@pytest.mark.parametrize(("preset", "expected"), [(None, "true"), ("false", "false")])
def test_telemetry_is_off_unless_the_user_chose(monkeypatch, preset, expected):
    import os

    monkeypatch.setitem(sys.modules, "pybamm", None)  # as if not yet imported
    if preset is None:
        monkeypatch.delenv("PYBAMM_DISABLE_TELEMETRY", raising=False)
    else:
        monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", preset)
    with pytest.raises(OptionalDependencyError):
        import_pybamm()
    assert os.environ["PYBAMM_DISABLE_TELEMETRY"] == expected


# --- tests below need PyBaMM -------------------------------------------------------


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("pybamm")
    return ElectrochemicalModel(CAPACITY_AH, model="SPMe")


def pulses(step_s=10.0):
    time = np.arange(0.0, 600.0 + step_s, step_s)
    current = np.where((time >= 100) & (time < 200), 3.0, 0.0)
    return time, np.where((time >= 300) & (time < 400), -1.5, current)


def test_rest_voltage_equals_the_ocv(model):
    time = np.arange(0.0, 100.0, 10.0)
    for soc in (0.1, 0.5, 0.95):
        result = model.simulate(time, np.zeros_like(time), soc)
        assert result.completed
        np.testing.assert_allclose(result.terminal_voltage_v, model.ocv(soc), atol=1e-5)


def test_slow_discharge_follows_the_ocv_over_the_whole_capacity(model):
    # C/200 for 90 % of the capacity: the polarization is tiny, so the voltage must
    # track the OCV at the coulomb-counted SOC, which checks the capacity scaling
    current = CAPACITY_AH / 200.0
    time = np.linspace(0.0, 0.9 * 200 * 3600.0, 200)
    result = model.simulate(time, np.full_like(time, current), 0.95)
    assert result.completed
    expected = 0.95 + integrate_soc_change(time, result.current_a, CAPACITY_AH)
    np.testing.assert_allclose(result.soc, expected)
    error = result.terminal_voltage_v - model.ocv(result.soc)
    assert np.max(np.abs(error[1:])) < 0.02


def test_contact_resistance_and_sign_convention(model):
    time, current = pulses()
    plain = model.simulate(time, current, 0.5).terminal_voltage_v
    resistive = ElectrochemicalModel(
        CAPACITY_AH, parameters=ElectrochemicalParameters(contact_resistance_ohm=0.05)
    ).simulate(time, current, 0.5)
    # positive current is discharge: the voltage drops by exactly I R, at the same sample
    np.testing.assert_allclose(plain - resistive.terminal_voltage_v, 0.05 * current, atol=1e-5)
    assert plain[current > 0].max() < plain[0] < plain[current < 0].min()


def test_current_averaging(model):
    time, current = pulses()
    exact = model.simulate(time, current, 0.5).terminal_voltage_v
    # steps that coincide with the current's own changes alter nothing
    same = model.simulate(time, current, 0.5, current_step_s=10.0)
    np.testing.assert_allclose(same.terminal_voltage_v, exact, atol=1e-4)
    coarse = model.simulate(time, current, 0.5, current_step_s=200.0)
    assert coarse.completed
    assert np.max(np.abs(coarse.terminal_voltage_v - exact)) > 0.01
    np.testing.assert_array_equal(coarse.current_a, current)  # inputs are reported as given


def test_an_impossible_load_is_reported_not_filled(model):
    time = np.arange(0.0, 3600.0, 60.0)
    with pytest.warns(OperatingLimitWarning, match="stopped early"):
        result = model.simulate(time, np.full_like(time, 6 * CAPACITY_AH), 0.5)
    assert not result.completed
    assert np.isnan(result.terminal_voltage_v[-1])
    assert np.isfinite(result.terminal_voltage_v[0])


def test_spm_runs():
    pytest.importorskip("pybamm")
    time, current = pulses()
    result = ElectrochemicalModel(CAPACITY_AH, model="SPM").simulate(time, current, 0.5)
    assert result.completed
    assert np.all(np.isfinite(result.terminal_voltage_v))


def test_model_validation(model):
    with pytest.raises(ParameterError):
        ElectrochemicalModel(-1.0)
    with pytest.raises(ParameterError):
        ElectrochemicalModel(CAPACITY_AH, model="DFN")
    with pytest.raises(ParameterError, match="Unknown parameter set"):
        ElectrochemicalModel(CAPACITY_AH, parameter_set="NoSuchSet")
    with pytest.raises(ParameterError):
        model.simulate([0.0, 1.0], [0.0, 0.0], 1.5)


def test_window_fit_reproduces_an_ocv_curve(model):
    from celltwin.estimation.electrochemical_fitting import fit_stoichiometry_window

    truth = ElectrochemicalModel(
        CAPACITY_AH, window=StoichiometryWindow(x0=0.05, x100=0.85, y0=0.88, y100=0.30)
    )
    soc = np.linspace(0.0, 1.0, 101)
    curve = OCVCurve(soc, truth.ocv(soc), name="SYNTHETIC")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        fit = fit_stoichiometry_window(model, curve)
    assert fit.success
    assert fit.rmse_v < 2e-3
    assert model.window != fit.window  # the model is not changed


def test_dynamic_fit_recovers_synthetic_values():
    pytest.importorskip("pybamm")
    from celltwin.estimation.electrochemical_fitting import fit_electrochemical

    truth = ElectrochemicalParameters(contact_resistance_ohm=0.03, positive_diffusivity_scale=2.0)
    time, current = pulses(5.0)
    current = 2.0 * current
    voltage = (
        ElectrochemicalModel(CAPACITY_AH, parameters=truth)
        .simulate(time, current, 0.5)
        .terminal_voltage_v
    )
    voltage = voltage + np.random.default_rng(0).normal(0.0, 2e-4, voltage.size)
    fit = fit_electrochemical(
        ElectrochemicalModel(CAPACITY_AH),
        time,
        current,
        voltage,
        initial_soc=0.5,
        estimate=("R_CONTACT", "DS_P"),
    )
    assert fit.success
    assert fit.completed
    assert fit.parameters.contact_resistance_ohm == pytest.approx(0.03, rel=0.02)
    assert fit.parameters.positive_diffusivity_scale == pytest.approx(2.0, rel=0.05)
    assert fit.rmse_v < 5e-4
    assert "R_CONTACT" in fit.summary()


def test_dynamic_fit_validation(model):
    from celltwin.estimation.electrochemical_fitting import fit_electrochemical

    time, current = pulses()
    voltage = np.full_like(time, 3.7)
    for kwargs in (
        {"estimate": ("NOPE",)},
        {"estimate": ("DS_N", "DS_N")},
        {"bounds": {"DE": (0.5, 2.0)}},
        {"initial_guess": {"DS_N": 1e9}},
    ):
        with pytest.raises(ParameterError):
            fit_electrochemical(model, time, current, voltage, initial_soc=0.5, **kwargs)
    with pytest.raises(ParameterError, match="SPM"):
        fit_electrochemical(
            ElectrochemicalModel(CAPACITY_AH, model="SPM"),
            time,
            current,
            voltage,
            initial_soc=0.5,
            estimate=("DE",),
        )
    with pytest.raises(ParameterError):
        fit_electrochemical(model, time, current, voltage[:-1], initial_soc=0.5)


def test_electrolyte_depletion_stops_the_spme():
    # PyBaMM's SPMe carries on through zero and below zero electrolyte concentration and
    # reports success, returning meaningless voltages.
    pytest.importorskip("pybamm")
    parameters = ElectrochemicalParameters(electrolyte_diffusivity_scale=0.1)
    time = np.arange(0.0, 121.0, 2.0)
    current = np.full_like(time, 5 * CAPACITY_AH)
    with pytest.warns(OperatingLimitWarning, match="Electrolyte depleted"):
        result = ElectrochemicalModel(CAPACITY_AH, parameters=parameters).simulate(
            time, current, 0.9
        )
    assert not result.completed
    assert np.isfinite(result.terminal_voltage_v[0])
    assert np.isnan(result.terminal_voltage_v[-1])
    # the SPM has no electrolyte, so the same load runs
    spm = ElectrochemicalModel(CAPACITY_AH, model="SPM", parameters=parameters)
    assert spm.simulate(time, current, 0.9).completed


def test_narrow_resistance_bounds_do_not_need_an_initial_guess(model):
    from celltwin.estimation.electrochemical_fitting import fit_electrochemical

    time, current = pulses()
    truth = ElectrochemicalModel(
        CAPACITY_AH, parameters=ElectrochemicalParameters(contact_resistance_ohm=0.05)
    ).simulate(time, current, 0.5)
    fit = fit_electrochemical(
        model,
        time,
        current,
        truth.terminal_voltage_v,
        initial_soc=0.5,
        estimate=("R_CONTACT",),
        bounds={"R_CONTACT": (0.02, 0.1)},
    )
    assert fit.parameters.contact_resistance_ohm == pytest.approx(0.05, rel=1e-3)


def test_model_round_trip(model, tmp_path):
    from celltwin.exceptions import ModelFormatError

    adapted = ElectrochemicalModel(
        2.5,
        model="SPM",
        window=StoichiometryWindow(0.05, 0.9, 0.86, 0.27),
        parameters=ElectrochemicalParameters(
            contact_resistance_ohm=0.02, negative_diffusivity_scale=0.3
        ),
    )
    path = adapted.save(tmp_path / "e.json")
    restored = ElectrochemicalModel.load(path)
    assert (restored.capacity_ah, restored.model, restored.parameter_set) == (
        2.5,
        "SPM",
        "Chen2020",
    )
    assert restored.window == adapted.window
    assert restored.parameters == adapted.parameters
    time, current = pulses()
    np.testing.assert_array_equal(
        restored.simulate(time, current, 0.5).terminal_voltage_v,
        adapted.simulate(time, current, 0.5).terminal_voltage_v,
    )
    with pytest.raises(ModelFormatError):
        ThermalParameters.load(path)
    path.write_text(path.read_text().replace('"SPM"', '"DFN"'))
    with pytest.raises(ModelFormatError):
        ElectrochemicalModel.load(path)


def test_results_do_not_share_arrays(model):
    time, current = pulses()
    run = model.prepare(time, current, 0.5)
    first = run(model.parameters)
    first.time_s[0] = first.current_a[0] = first.soc[0] = 999.0
    second = run(model.parameters)
    assert second.time_s[0] == time[0] == 0.0
    assert second.current_a[0] == current[0] == 0.0
    assert second.soc[0] == 0.5
