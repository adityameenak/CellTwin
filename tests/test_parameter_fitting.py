"""Parameter recovery from synthetic data with known parameters, and identifiability checks."""

import warnings

import numpy as np
import pytest

from celltwin.data.synthetic import (
    generate_cc_cycling_dataset,
    generate_hppc_dataset,
    synthetic_ocv_curve,
)
from celltwin.estimation import compute_error_metrics, fit_thevenin, soc_from_rest_voltage
from celltwin.exceptions import DataQualityWarning, IdentifiabilityWarning, ParameterError

TRUE = {"R0": 0.015, "R1": 0.010, "C1": 2000.0}


def _fit(data, ocv, **kwargs):
    kwargs.setdefault("initial_soc", 1.0)
    return fit_thevenin(data.time_s, data.current_a, data.voltage_v, ocv, 3.0, **kwargs)


def test_noise_free_recovery_is_exact(hppc_noise_free, reference_ocv):
    result = _fit(hppc_noise_free, reference_ocv)
    assert result.success
    for name, true in TRUE.items():
        assert result.estimates[name].value == pytest.approx(true, rel=1e-6)
    assert result.metrics.rmse_v < 1e-8
    assert not result.diagnostics.warnings


def test_noise_free_recovery_with_initial_soc(hppc_noise_free, reference_ocv):
    result = _fit(
        hppc_noise_free, reference_ocv, parameters=("R0", "R1", "C1", "SOC0"), initial_soc=0.95
    )
    assert result.initial_soc == pytest.approx(1.0, abs=1e-6)
    assert result.initial_soc_source == "fitted"
    assert result.parameters.r1_ohm == pytest.approx(TRUE["R1"], rel=1e-5)


def test_noisy_recovery_within_reported_uncertainty(hppc_noisy, reference_ocv):
    result = _fit(hppc_noisy, reference_ocv)
    for name, true in TRUE.items():
        estimate = result.estimates[name]
        assert estimate.value == pytest.approx(true, rel=0.02)
        assert abs(estimate.value - true) < 4.0 * estimate.standard_error
    # residual RMS matches the injected 1 mV white noise
    assert result.metrics.rmse_v == pytest.approx(1e-3, rel=0.1)


def test_standard_errors_have_reasonable_coverage(reference_ocv):
    """Monte Carlo: ~95 % of 2-sigma intervals should contain the true value."""
    n_trials = 30
    hits = dict.fromkeys(TRUE, 0)
    for seed in range(n_trials):
        data = generate_hppc_dataset(seed=100 + seed, voltage_noise_std_v=2e-3)
        result = _fit(data, reference_ocv)
        for name, true in TRUE.items():
            estimate = result.estimates[name]
            hits[name] += abs(estimate.value - true) <= 2.0 * estimate.standard_error
    for name, count in hits.items():
        assert count / n_trials >= 0.8, f"{name}: coverage {count}/{n_trials}"


def test_fit_subset_with_fixed_parameters(hppc_noise_free, reference_ocv):
    result = _fit(
        hppc_noise_free,
        reference_ocv,
        parameters=["R0"],
        initial_guess={"R0": 0.05, "R1": TRUE["R1"], "C1": TRUE["C1"]},
    )
    assert result.parameters.r0_ohm == pytest.approx(TRUE["R0"], rel=1e-7)
    assert result.fixed_parameters == {"R1": TRUE["R1"], "C1": TRUE["C1"]}
    assert "(fixed)" in result.summary()


def test_fixed_parameters_must_be_supplied(hppc_noise_free, reference_ocv):
    with pytest.raises(ParameterError, match="must be given in initial_guess"):
        _fit(hppc_noise_free, reference_ocv, parameters=["R0"])


def test_missing_voltage_excluded_not_interpolated(hppc_noise_free, reference_ocv):
    voltage = hppc_noise_free.voltage_v.copy()
    voltage[100:150] = np.nan
    with pytest.warns(DataQualityWarning, match="excluded from the fit"):
        result = fit_thevenin(
            hppc_noise_free.time_s,
            hppc_noise_free.current_a,
            voltage,
            reference_ocv,
            3.0,
            initial_soc=1.0,
        )
    assert result.parameters.r0_ohm == pytest.approx(TRUE["R0"], rel=1e-6)
    assert result.metrics.n_excluded == 50


def test_wrong_sign_convention_is_detected(hppc_noise_free, reference_ocv):
    """Data read with the opposite sign push SOC above 1 from a full cell."""
    with pytest.raises(ParameterError, match="outside the OCV domain"):
        fit_thevenin(
            hppc_noise_free.time_s,
            -hppc_noise_free.current_a,
            hppc_noise_free.voltage_v,
            reference_ocv,
            3.0,
            initial_soc=1.0,
        )


def test_infeasible_capacity_with_fitted_soc(hppc_noise_free, reference_ocv):
    with pytest.raises(ParameterError, match="No initial SOC"):
        fit_thevenin(
            hppc_noise_free.time_s,
            hppc_noise_free.current_a,
            hppc_noise_free.voltage_v,
            reference_ocv,
            0.5,
            parameters=("R0", "R1", "C1", "SOC0"),
        )


def test_coarse_constant_current_data_trigger_identifiability_warnings(reference_ocv):
    cycling = generate_cc_cycling_dataset().select_cycles(1).slice_time(0.0, 6000.0)
    index = np.arange(0, len(cycling), 6)  # 60 s sampling vs tau1 = 20 s
    with pytest.warns(IdentifiabilityWarning) as record:
        result = fit_thevenin(
            cycling.time_s[index],
            cycling.current_a[index],
            cycling.voltage_v[index],
            reference_ocv,
            3.0,
            initial_soc=0.98,
        )
    messages = " ".join(str(w.message) for w in record)
    assert "strongly correlated" in messages
    assert "shorter than the median sampling interval" in messages
    assert result.estimates["C1"].relative_standard_error > 0.5


def test_zero_current_gives_rank_deficiency(reference_ocv, rng):
    time = np.arange(0.0, 100.0)
    voltage = reference_ocv(0.5) + rng.normal(0, 1e-3, time.size)
    with pytest.warns(IdentifiabilityWarning) as record:
        result = fit_thevenin(
            time, np.zeros(time.size), voltage, reference_ocv, 3.0, initial_soc=0.5
        )
    assert any("rank deficient" in str(w.message) for w in record)
    assert result.diagnostics.jacobian_rank == 0
    assert all(np.isinf(est.standard_error) for est in result.estimates.values())


def test_estimate_on_bound_is_flagged(hppc_noise_free, reference_ocv):
    with pytest.warns(IdentifiabilityWarning, match="upper bound"):
        result = _fit(hppc_noise_free, reference_ocv, bounds={"R0": (1e-4, 0.01)})
    assert result.estimates["R0"].at_bound


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"parameters": ["R3"]}, "Unknown parameter"),
        ({"parameters": []}, "At least one"),
        ({"parameters": ["R0", "R0"]}, "unique"),
        ({"bounds": {"C1": (10.0, 1.0)}}, "below its upper bound"),
        ({"bounds": {"R1": (0.0, 1.0)}}, "positive"),
        ({"initial_guess": {"R0": 5.0}}, "outside its bounds"),
        ({"initial_guess": {"L": 1.0}}, "Unknown parameter"),
        ({"initial_soc": None}, "initial_soc is required"),
    ],
)
def test_invalid_fit_configuration(hppc_noise_free, reference_ocv, kwargs, message):
    with pytest.raises(ParameterError, match=message):
        _fit(hppc_noise_free, reference_ocv, **kwargs)


def test_soc_from_rest_voltage_averages_rest_period(reference_ocv, rng):
    n_rest = 400
    current = np.concatenate((np.zeros(n_rest), np.full(10, 3.0)))
    voltage = np.concatenate((reference_ocv(0.6) + rng.normal(0, 1e-3, n_rest), np.full(10, 3.5)))
    soc = soc_from_rest_voltage(voltage, current, reference_ocv)
    assert soc == pytest.approx(0.6, abs=2e-4)
    assert soc_from_rest_voltage(voltage[n_rest:], current[n_rest:], reference_ocv) is None


def test_error_metrics():
    measured = np.array([3.0, 3.1, 3.2, np.nan])
    simulated = np.array([3.001, 3.098, 3.2, 3.3])
    with pytest.warns(DataQualityWarning):
        metrics = compute_error_metrics(measured, simulated)
    assert metrics.n_samples == 3
    assert metrics.n_excluded == 1
    assert metrics.rmse_v == pytest.approx(np.sqrt((1e-6 + 4e-6) / 3))
    assert metrics.mae_v == pytest.approx(1e-3)
    assert metrics.max_abs_error_v == pytest.approx(2e-3)
    assert metrics.mean_error_v == pytest.approx(-1e-3 / 3)


def test_fit_with_linear_interpolation_on_smooth_profile():
    """Smooth sinusoidal current, data generated on a fine grid, fitted on a coarse one."""
    from celltwin.models import TheveninModel, TheveninParameters

    ocv = synthetic_ocv_curve()
    true = TheveninParameters(r0_ohm=0.02, r1_ohm=0.012, c1_farad=1500.0, capacity_ah=3.0)
    fine_t = np.linspace(0.0, 1800.0, 180_001)
    fine_i = 1.5 + 1.5 * np.sin(2 * np.pi * fine_t / 120.0)
    reference = TheveninModel(true, ocv, current_interpolation="linear").simulate(
        fine_t, fine_i, initial_soc=0.9
    )
    coarse = slice(None, None, 100)  # 1 s sampling
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = fit_thevenin(
            fine_t[coarse],
            fine_i[coarse],
            reference.terminal_voltage_v[coarse],
            ocv,
            3.0,
            initial_soc=0.9,
            current_interpolation="linear",
        )
    assert result.parameters.r0_ohm == pytest.approx(0.02, rel=1e-3)
    assert result.parameters.tau1_s == pytest.approx(18.0, rel=1e-2)
