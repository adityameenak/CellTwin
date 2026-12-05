"""SOC-dependent Thevenin parameters: representation, solver accuracy, estimation."""

from __future__ import annotations

import numpy as np
import pytest

from celltwin import DigitalTwin, SOCDependentParameters, TheveninModel, TheveninParameters
from celltwin.data.synthetic import (
    generate_synthetic_dataset,
    hppc_like_segments,
    synthetic_ocv_curve,
)
from celltwin.estimation import fit_thevenin_soc_dependent
from celltwin.exceptions import IdentifiabilityWarning, ParameterError

BREAKPOINTS = np.linspace(0.1, 1.0, 10)


def _true_table(breakpoints=BREAKPOINTS) -> SOCDependentParameters:
    """Synthetic SOC dependence: resistances rise towards low SOC (values invented)."""
    bp = np.asarray(breakpoints)
    return SOCDependentParameters(
        bp,
        r0_ohm=0.012 + 0.010 * (1 - bp) ** 3,
        r1_ohm=0.008 + 0.020 * (1 - bp) ** 4,
        c1_farad=1500.0 + 1000.0 * bp,
        capacity_ah=3.0,
    )


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


@pytest.fixture(scope="module")
def soc_hppc_noise_free():
    return generate_synthetic_dataset(
        hppc_like_segments(3.0),
        parameters=_true_table(),
        initial_soc=1.0,
        voltage_noise_std_v=0.0,
    )


# ---------------------------------------------------------------------- representation
def test_interpolation_and_end_hold():
    table = SOCDependentParameters([0.2, 0.8], [0.01, 0.03], [0.02, 0.02], [1000, 3000], 2.0)
    values = table.at_soc([0.0, 0.2, 0.5, 0.8, 1.0])
    np.testing.assert_allclose(values.r0_ohm, [0.01, 0.01, 0.02, 0.03, 0.03])
    np.testing.assert_allclose(values.c1_farad, [1000, 1000, 2000, 3000, 3000])
    np.testing.assert_allclose(table.tau1_s, [20.0, 60.0])
    assert list(table.table().columns) == ["soc", "r0_ohm", "r1_ohm", "c1_farad", "tau1_s"]


def test_round_trip_and_resampling():
    table = _true_table()
    copy = SOCDependentParameters.from_dict(table.to_dict())
    np.testing.assert_array_equal(copy.r1_ohm, table.r1_ohm)
    resampled = table.resampled([0.1, 0.55, 1.0])
    assert resampled.r0_ohm[1] == pytest.approx(float(table.at_soc(0.55).r0_ohm))
    constant = SOCDependentParameters.from_constant(
        TheveninParameters(0.01, 0.02, 1000.0, 2.0), [0.0, 1.0]
    )
    np.testing.assert_array_equal(constant.r1_ohm, [0.02, 0.02])
    with pytest.raises(ValueError, match="read-only"):
        table.r0_ohm[0] = 1.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"soc_breakpoints": [0.5]}, "At least two"),
        ({"soc_breakpoints": [0.5, 0.4]}, "strictly increasing"),
        ({"soc_breakpoints": [0.0, 1.2]}, r"\[0, 1\]"),
        ({"r0_ohm": [0.01, 0.01, 0.01]}, "values for 2"),
        ({"r1_ohm": [0.01, -0.01]}, "positive"),
        ({"capacity_ah": 0.0}, "capacity"),
    ],
)
def test_invalid_tables(kwargs, message):
    values = {
        "soc_breakpoints": [0.0, 1.0],
        "r0_ohm": [0.01, 0.02],
        "r1_ohm": [0.01, 0.02],
        "c1_farad": [1000.0, 2000.0],
        "capacity_ah": 2.0,
        **kwargs,
    }
    with pytest.raises(ParameterError, match=message):
        SOCDependentParameters(**values)


# ---------------------------------------------------------------------- solver
@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
def test_constant_table_matches_constant_parameters(ocv, rng, interpolation):
    constant = TheveninParameters(0.015, 0.01, 2000.0, 3.0)
    table = SOCDependentParameters.from_constant(constant, [0.0, 0.3, 1.0])
    time = np.sort(np.concatenate(([0.0, 1800.0], rng.uniform(0, 1800, 300))))
    current = rng.uniform(-3.0, 6.0, time.size)
    a = TheveninModel(constant, ocv, current_interpolation=interpolation).simulate(
        time, current, 0.8
    )
    b = TheveninModel(table, ocv, current_interpolation=interpolation).simulate(time, current, 0.8)
    np.testing.assert_allclose(b.terminal_voltage_v, a.terminal_voltage_v, rtol=0, atol=1e-14)


def test_relaxation_uses_local_parameters(ocv):
    table = _true_table()
    time = np.linspace(0.0, 300.0, 31)
    result = TheveninModel(table, ocv).simulate(
        time, np.zeros(time.size), initial_soc=0.35, initial_polarization_v=0.04
    )
    tau = float(table.at_soc(0.35).r1_ohm * table.at_soc(0.35).c1_farad)
    np.testing.assert_allclose(
        result.polarization_voltage_v, 0.04 * np.exp(-time / tau), rtol=1e-12
    )


def test_ohmic_step_depends_on_soc(ocv):
    table = _true_table()
    time = np.array([0.0, 1.0, 1.001])
    current = np.array([0.0, 3.0, 3.0])
    for soc0 in (0.9, 0.3):
        result = TheveninModel(table, ocv).simulate(time, current, initial_soc=soc0)
        r0 = float(table.at_soc(soc0).r0_ohm)
        assert result.ocv_v[1] - result.terminal_voltage_v[1] == pytest.approx(3.0 * r0, rel=1e-9)


def test_midpoint_scheme_is_second_order(ocv):
    """Strong SOC dependence and large SOC steps: halving dt cuts the error ~4x."""
    table = SOCDependentParameters(
        [0.0, 1.0],
        r0_ohm=[0.01, 0.01],
        r1_ohm=[0.05, 0.01],
        c1_farad=[400.0, 2000.0],
        capacity_ah=0.05,
    )
    model = TheveninModel(table, ocv)

    def final_polarization(dt):
        time = np.arange(0.0, 120.0 + dt / 2, dt)
        return model.simulate(
            time, np.full(time.size, 1.0), initial_soc=0.9
        ).polarization_voltage_v[-1]

    reference = final_polarization(0.005)
    errors = [abs(final_polarization(dt) - reference) for dt in (4.0, 2.0, 1.0)]
    ratios = [errors[0] / errors[1], errors[1] / errors[2]]
    assert all(3.0 < r < 5.0 for r in ratios), ratios


# ---------------------------------------------------------------------- estimation
def test_noise_free_recovery(ocv, soc_hppc_noise_free):
    data = soc_hppc_noise_free
    result = fit_thevenin_soc_dependent(
        data.time_s, data.current_a, data.voltage_v, ocv, 3.0, BREAKPOINTS, initial_soc=1.0
    )
    true = _true_table()
    np.testing.assert_allclose(result.parameters.r0_ohm, true.r0_ohm, rtol=1e-6)
    np.testing.assert_allclose(result.parameters.r1_ohm, true.r1_ohm, rtol=1e-6)
    np.testing.assert_allclose(result.parameters.c1_farad, true.c1_farad, rtol=1e-6)
    assert "R1@0.5" in result.estimates
    assert "SOC-dependent parameters (10 breakpoints)" in result.summary()
    assert "constant-parameter fit" in result.notes[0]


@pytest.mark.filterwarnings("ignore::celltwin.exceptions.IdentifiabilityWarning")
def test_noisy_recovery_and_smoothing(ocv):
    data = generate_synthetic_dataset(
        hppc_like_segments(3.0),
        parameters=_true_table(),
        initial_soc=1.0,
        voltage_noise_std_v=1e-3,
        seed=7,
    )
    args = (data.time_s, data.current_a, data.voltage_v, ocv, 3.0, BREAKPOINTS)
    plain = fit_thevenin_soc_dependent(*args, initial_soc=1.0)
    true = _true_table()
    np.testing.assert_allclose(plain.parameters.r0_ohm, true.r0_ohm, rtol=0.03)
    assert plain.metrics.rmse_v == pytest.approx(1e-3, rel=0.1)
    smooth = fit_thevenin_soc_dependent(*args, initial_soc=1.0, smoothing_v=0.05)

    def roughness(table):
        return float(np.sum(np.diff(np.log(table.r1_ohm), 2) ** 2))

    assert roughness(smooth.parameters) < roughness(plain.parameters)
    assert any("smoothness penalty" in note for note in smooth.notes)


def test_unexcited_breakpoint_is_flagged(ocv, soc_hppc_noise_free):
    data = soc_hppc_noise_free  # SOC never falls below ~0.097
    breakpoints = np.concatenate(([0.0, 0.05], BREAKPOINTS))
    with pytest.warns(IdentifiabilityWarning) as record:
        fit_thevenin_soc_dependent(
            data.time_s,
            data.current_a,
            data.voltage_v,
            ocv,
            3.0,
            breakpoints,
            initial_soc=1.0,
            initial_guess=_true_table(),
        )
    messages = [str(w.message) for w in record]
    assert any("rank deficient" in m and "R0@0" in m for m in messages)


@pytest.mark.filterwarnings("ignore::celltwin.exceptions.IdentifiabilityWarning")
def test_first_difference_penalty_holds_unexcited_breakpoints(ocv, soc_hppc_noise_free):
    data = soc_hppc_noise_free  # SOC never falls below ~0.097
    breakpoints = np.concatenate(([0.0, 0.05], BREAKPOINTS))
    # an initial guess that is badly wrong exactly where there are no data
    guess = _true_table(breakpoints)
    wrong = guess.r1_ohm.copy()
    wrong[:2] = (0.4, 0.2)
    guess = guess.with_values(r1_ohm=wrong)
    args = (data.time_s, data.current_a, data.voltage_v, ocv, 3.0, breakpoints)
    options = {"initial_soc": 1.0, "initial_guess": guess}
    plain = fit_thevenin_soc_dependent(*args, **options)
    held = fit_thevenin_soc_dependent(*args, **options, smoothing_v=1e-4, smoothing_order=1)
    # without a penalty nothing pins the value down: it ends far from its neighbours
    assert plain.parameters.r1_ohm[0] > 5 * plain.parameters.r1_ohm[2]
    np.testing.assert_allclose(held.parameters.r1_ohm[:2], held.parameters.r1_ohm[2], rtol=0.05)
    np.testing.assert_allclose(held.parameters.r1_ohm[3:], _true_table().r1_ohm[1:], rtol=0.1)
    assert any("first differences" in note for note in held.notes)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"smoothing_order": 3}, "1 or 2"),
        ({"parameters": ["SOC0"]}, "Unknown parameter"),
        ({"parameters": []}, "non-empty"),
        ({"smoothing_v": -1.0}, "non-negative"),
        ({"bounds": {"R1": (0.1, 0.01)}}, "lower < upper"),
        ({"initial_guess": TheveninParameters(5.0, 0.01, 1000.0, 3.0)}, "outside its bounds"),
        ({"initial_soc": 1.5}, "initial_soc"),
    ],
)
def test_invalid_soc_dependent_fits(ocv, soc_hppc_noise_free, kwargs, message):
    data = soc_hppc_noise_free
    kwargs.setdefault("initial_soc", 1.0)
    with pytest.raises(ParameterError, match=message):
        fit_thevenin_soc_dependent(
            data.time_s, data.current_a, data.voltage_v, ocv, 3.0, BREAKPOINTS, **kwargs
        )


def test_wrong_capacity_leaves_ocv_domain(ocv, soc_hppc_noise_free):
    data = soc_hppc_noise_free
    with pytest.raises(ParameterError, match="outside the OCV domain"):
        fit_thevenin_soc_dependent(
            data.time_s, data.current_a, data.voltage_v, ocv, 2.0, BREAKPOINTS, initial_soc=1.0
        )


# ---------------------------------------------------------------------- workflow
@pytest.mark.filterwarnings("ignore::celltwin.exceptions.IdentifiabilityWarning")
@pytest.mark.filterwarnings("ignore:Evaluation data are identical")
def test_twin_soc_dependent_workflow(ocv, soc_hppc_noise_free):
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    cell.fit(soc_hppc_noise_free, initial_soc=1.0)  # constant fit, used as warm start
    with pytest.raises(ParameterError, match="soc_breakpoints"):
        cell.fit(soc_hppc_noise_free, model="thevenin_soc", initial_soc=1.0)
    result = cell.fit(
        soc_hppc_noise_free, model="thevenin_soc", soc_breakpoints=BREAKPOINTS, initial_soc=1.0
    )
    assert isinstance(cell.parameters, SOCDependentParameters)
    assert result.metrics.rmse_v < 1e-6
    assert "SOC-dependent" in cell.summary()
    evaluation = cell.evaluate(soc_hppc_noise_free, initial_soc=1.0)
    assert evaluation.metrics.rmse_v < 1e-6

    cell.set_parameters(parameters=_true_table())
    assert cell.model.parameters is cell.parameters
    with pytest.raises(ParameterError, match="not both"):
        cell.set_parameters(r0_ohm=0.01, parameters=_true_table())
