"""Extended Kalman filter for SOC and model states. All data are synthetic."""

from __future__ import annotations

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    EKFNoise,
    ExtendedKalmanFilter,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.data import CyclingData
from celltwin.data.synthetic import (
    generate_synthetic_dataset,
    random_dynamic_segments,
    sample_segments,
    synthetic_ocv_curve,
)
from celltwin.exceptions import ParameterError

BASE = TheveninParameters(0.015, 0.010, 2000.0, 3.0)  # values invented for verification
FULL = TheveninParameters(
    0.012,
    0.008,
    2500.0,
    3.0,
    r2_ohm=0.006,
    c2_farad=60000.0,
    hysteresis_v=0.015,
    hysteresis_rate=40.0,
    exchange_current_a=2.0,
    limiting_current_a=25.0,
    diffusion_time_s=5.0,
)
BREAKPOINTS = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
TABLES = SOCDependentParameters.from_constant(FULL, BREAKPOINTS).with_values(
    r0_ohm=0.012 + 0.010 * (1.0 - BREAKPOINTS) ** 2,
    r1_ohm=0.008 + 0.006 * (1.0 - BREAKPOINTS) ** 3,
    c1_farad=2500.0 - 800.0 * (1.0 - BREAKPOINTS),
)


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


@pytest.fixture(scope="module")
def profile():
    rng = np.random.default_rng(3)
    segments = random_dynamic_segments(3.0, duration_s=5400.0, initial_soc=0.9, seed=4)
    time, current = sample_segments(segments, jitter_fraction=0.2, rng=rng)
    temperature = 20.0 + 8.0 * np.sin(time / 1500.0)
    return time, current, temperature


def _temperature_model() -> TemperatureDependentParameters:
    cold = TABLES.with_values(r0_ohm=2.0 * TABLES.r0_ohm, exchange_current_a=0.8)
    return TemperatureDependentParameters([5.0, 35.0], [cold, TABLES])


MODELS = {
    "constant 1RC": BASE,
    "constant full": FULL,
    "soc tables": TABLES,
    "temperature": _temperature_model(),
}


# ---------------------------------------------------------------------- open-loop agreement
@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
@pytest.mark.parametrize("name", list(MODELS))
def test_prediction_reproduces_simulation(ocv, profile, name, interpolation):
    """Without measurements the filter mean is the model simulation, to rounding."""
    parameters = MODELS[name]
    time, current, temperature = profile
    simulation = TheveninModel(parameters, ocv, current_interpolation=interpolation).simulate(
        time, current, 0.9, initial_hysteresis=0.5, temperature_c=temperature, on_limit="ignore"
    )
    ekf = ExtendedKalmanFilter(parameters, ocv, current_interpolation=interpolation)
    result = ekf.run(
        time,
        current,
        np.full(time.size, np.nan),
        0.9,
        0.05,
        temperature_c=temperature,
        initial_hysteresis=0.5,
    )
    assert not result.updated.any()
    np.testing.assert_allclose(result.soc, simulation.soc, rtol=0, atol=1e-12)
    for k in range(parameters.n_rc):
        np.testing.assert_allclose(
            result.states[:, 1 + k], simulation.rc_voltages_v[k], rtol=0, atol=1e-12
        )
    if parameters.has_hysteresis:
        column = result.state_names.index("h")
        np.testing.assert_allclose(
            result.states[:, column], simulation.hysteresis_state, rtol=0, atol=1e-12
        )
    if parameters.has_concentration:
        column = result.state_names.index("x_d")
        np.testing.assert_allclose(
            result.states[:, column], simulation.diffusion_state, rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(
        result.predicted_voltage_v, simulation.terminal_voltage_v, rtol=0, atol=1e-10
    )
    # with no updates the SOC variance only grows
    assert np.all(np.diff(result.soc_std) >= -1e-15)


def test_exact_initial_state_gives_zero_innovation(ocv, profile):
    time, current, temperature = profile
    truth = TheveninModel(TABLES, ocv).simulate(
        time, current, 0.9, initial_hysteresis=-1.0, temperature_c=temperature
    )
    ekf = ExtendedKalmanFilter(TABLES, ocv, EKFNoise(voltage_std_v=1e-3, soc_rate=0.0))
    result = ekf.run(
        time,
        current,
        truth.terminal_voltage_v,
        0.9,
        0.0,
        temperature_c=temperature,
        initial_hysteresis=-1.0,
        polarization_std_v=0.0,
        hysteresis_std=0.0,
        diffusion_std=0.0,
    )
    assert np.max(np.abs(result.innovation_v)) < 1e-10
    np.testing.assert_allclose(result.soc, truth.soc, rtol=0, atol=1e-10)


# ---------------------------------------------------------------------- Jacobians
@pytest.mark.parametrize("current_bias", [False, True])
def test_jacobians_match_finite_differences(ocv, current_bias):
    parameters = _temperature_model()
    ekf = ExtendedKalmanFilter(parameters, ocv, current_bias=current_bias)
    ekf.reset(0.6, 0.1, initial_polarization_v=(0.01, 0.004), initial_hysteresis=0.3)
    ekf._mean[ekf.state_names.index("x_d")] = 0.2
    if current_bias:
        ekf._mean[-1] = 0.3
    mean = ekf._mean.copy()
    current, temperature = 4.0, 18.0

    _, analytic, _, _ = ekf._measurement(mean, current, temperature)
    numeric = np.empty_like(analytic)
    for j in range(mean.size):
        step = np.zeros_like(mean)
        step[j] = 1e-6
        high = ekf._measurement(mean + step, current, temperature)[0]
        low = ekf._measurement(mean - step, current, temperature)[0]
        numeric[j] = (high - low) / 2e-6
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-7)

    def predict(state):
        ekf._mean, ekf._cov = state.copy(), np.eye(state.size)
        ekf._time, ekf._current, ekf._temperature, ekf._capacity = 0.0, 3.0, 17.0, 3.0
        ekf._predict(2.5, current, temperature)
        return ekf._mean.copy()

    ekf._mean, ekf._cov = mean.copy(), np.eye(mean.size)
    ekf._time, ekf._current, ekf._temperature, ekf._capacity = 0.0, 3.0, 17.0, 3.0
    covariance_before = np.eye(mean.size)
    ekf._predict(2.5, current, temperature)
    numeric = np.empty((mean.size, mean.size))
    for j in range(mean.size):
        step = np.zeros_like(mean)
        step[j] = 1e-6
        numeric[:, j] = (predict(mean + step) - predict(mean - step)) / 2e-6
    # covariance with Q = 0 is F F^T; recover F's action through the predicted covariance
    ekf.noise = EKFNoise(
        soc_rate=0.0,
        polarization_rate_v=0.0,
        hysteresis_rate=0.0,
        diffusion_rate=0.0,
        current_bias_rate=0.0,
    )
    ekf._mean, ekf._cov = mean.copy(), covariance_before.copy()
    ekf._time, ekf._current, ekf._temperature, ekf._capacity = 0.0, 3.0, 17.0, 3.0
    ekf._predict(2.5, current, temperature)
    np.testing.assert_allclose(ekf._cov, numeric @ numeric.T, rtol=1e-5, atol=1e-10)


# ---------------------------------------------------------------------- convergence
def test_converges_from_wrong_initial_soc(ocv):
    data = generate_synthetic_dataset(
        random_dynamic_segments(3.0, duration_s=3600.0, initial_soc=0.8, seed=6),
        parameters=BASE,
        initial_soc=0.8,
        voltage_noise_std_v=2e-3,
        seed=6,
    )
    truth = TheveninModel(BASE, ocv).simulate(data.time_s, data.current_a, 0.8)
    ekf = ExtendedKalmanFilter(BASE, ocv, EKFNoise(voltage_std_v=2e-3))
    result = ekf.run(data.time_s, data.current_a, data.voltage_v, 0.5, 0.3)
    error = result.soc_error(truth.soc)
    # the first sample is at rest, so one update already removes most of the 0.3 error
    assert abs(error[0]) < 0.05
    late = result.soc_metrics(truth.soc, after_s=600.0)
    assert late["max_abs"] < 0.01
    assert late["within_3_sigma"] > 0.95
    assert 0.9 < result.nis_fraction_within_95() < 0.99  # consistent filter
    assert result.soc_std[-1] < result.soc_std[0] / 10.0


def test_corrects_current_sensor_bias(ocv):
    """Coulomb counting with a biased sensor drifts; the filter stays near the truth."""
    segments = random_dynamic_segments(3.0, duration_s=7200.0, initial_soc=0.9, seed=8)
    data = generate_synthetic_dataset(
        segments, parameters=BASE, initial_soc=0.9, voltage_noise_std_v=2e-3, seed=8
    )
    truth = TheveninModel(BASE, ocv).simulate(data.time_s, data.current_a, 0.9)
    biased = data.current_a + 0.1  # sensor reads 0.1 A too high
    counted = TheveninModel(BASE, ocv).simulate(data.time_s, biased, 0.9, on_limit="ignore")
    ekf = ExtendedKalmanFilter(
        BASE, ocv, EKFNoise(voltage_std_v=5e-3, current_std_a=0.1, soc_rate=5e-5)
    )
    result = ekf.run(data.time_s, biased, data.voltage_v, 0.9, 0.01)
    drift = abs(counted.soc[-1] - truth.soc[-1])
    assert drift > 0.06
    assert result.soc_metrics(truth.soc)["max_abs"] < drift / 3.0


def test_online_steps_equal_batch_run(ocv, profile):
    time, current, temperature = profile
    truth = TheveninModel(FULL, ocv).simulate(time, current, 0.9, temperature_c=temperature)
    voltage = truth.terminal_voltage_v + np.random.default_rng(1).normal(0, 2e-3, time.size)
    ekf = ExtendedKalmanFilter(FULL, ocv, EKFNoise(voltage_std_v=3e-3))
    batch = ekf.run(time, current, voltage, 0.7, 0.2, temperature_c=temperature)
    ekf.reset(0.7, 0.2)
    for k in range(time.size):
        estimate = ekf.step(time[k], current[k], voltage[k], temperature[k])
    np.testing.assert_allclose(estimate.mean, batch.states[-1], rtol=0, atol=1e-14)
    assert estimate.soc_std == pytest.approx(batch.soc_std[-1])
    assert estimate.time_s == time[-1]
    covariance = estimate.covariance
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-18)
    assert np.all(np.linalg.eigvalsh(covariance) > -1e-15)
    h = batch.states[:, batch.state_names.index("h")]
    assert np.all((h >= -1.0) & (h <= 1.0))


# ---------------------------------------------------------------------- data handling
def test_missing_voltage_is_predicted_not_filled(ocv, profile):
    time, current, _ = profile
    truth = TheveninModel(BASE, ocv).simulate(time, current, 0.9)
    voltage = truth.terminal_voltage_v.copy()
    gap = (time > 1000.0) & (time < 1600.0)
    voltage[gap] = np.nan
    result = ExtendedKalmanFilter(BASE, ocv).run(time, current, voltage, 0.9, 0.01)
    assert not result.updated[gap].any()
    assert result.updated[~gap].all()
    assert np.isnan(result.innovation_v[gap]).all()
    inside = np.flatnonzero(gap)
    assert result.soc_std[inside[-1]] > result.soc_std[inside[0]]
    frame = result.to_frame()
    assert {"soc", "soc_std", "vp1", "innovation_v", "updated"} <= set(frame.columns)
    assert np.isnan(frame["voltage_v"].to_numpy()[gap]).all()


def test_input_validation(ocv):
    ekf = ExtendedKalmanFilter(BASE, ocv)
    with pytest.raises(ParameterError, match="reset"):
        ekf.step(0.0, 1.0, 3.7)
    with pytest.raises(ParameterError, match="finite"):
        ekf.run([0.0, 1.0], [1.0, np.nan], [3.7, 3.7], 0.5, 0.1)
    with pytest.raises(ParameterError, match="strictly increasing"):
        ekf.run([0.0, 0.0], [1.0, 1.0], [3.7, 3.7], 0.5, 0.1)
    with pytest.raises(ParameterError, match="initial_soc"):
        ekf.reset(1.5, 0.1)
    with pytest.raises(ParameterError, match="voltage_std_v"):
        EKFNoise(voltage_std_v=0.0)
    with pytest.raises(ParameterError, match="temperature"):
        ExtendedKalmanFilter(FULL, ocv).run([0.0, 1.0], [1.0, 1.0], [3.7, 3.7], 0.5, 0.1)
    with pytest.raises(ParameterError, match="pair"):
        ExtendedKalmanFilter(FULL, ocv).reset(0.5, 0.1, initial_polarization_v=0.01)
    assert ExtendedKalmanFilter(FULL, ocv).state_names == ("soc", "vp1", "vp2", "h", "x_d")
    assert not ExtendedKalmanFilter(BASE, ocv).needs_temperature


def test_soc_outside_ocv_domain_is_counted(ocv):
    time = np.arange(0.0, 400.0, 1.0)
    current = np.full(time.size, 3.0)
    truth = TheveninModel(BASE, ocv).simulate(time, current, 0.05, on_limit="ignore")
    result = ExtendedKalmanFilter(BASE, ocv).run(
        time, current, truth.terminal_voltage_v, 0.05, 0.001
    )
    assert result.n_soc_outside_ocv_domain > 0
    assert np.all(np.isfinite(result.soc))


# ---------------------------------------------------------------------- twin integration
@pytest.mark.filterwarnings("ignore::celltwin.exceptions.CellTwinWarning")
def test_twin_estimates_states(ocv):
    data = generate_synthetic_dataset(
        random_dynamic_segments(3.0, duration_s=3600.0, initial_soc=0.8, seed=2),
        parameters=FULL,
        initial_soc=0.8,
        voltage_noise_std_v=2e-3,
        seed=2,
    )
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    cell.set_ocv_curve(ocv)
    cell.set_parameters(parameters=FULL)
    result = cell.estimate_states(
        data, initial_soc=0.6, initial_soc_std=0.2, noise=EKFNoise(voltage_std_v=3e-3)
    )
    truth = TheveninModel(FULL, ocv).simulate(
        data.time_s, data.current_a, 0.8, temperature_c=data.temperature_c
    )
    assert result.soc_metrics(truth.soc, after_s=900.0)["max_abs"] < 0.02
    assert cell.state_estimates[-1] is result
    assert result.temperature_c is not None
    online = cell.state_estimator(EKFNoise(voltage_std_v=3e-3))
    online.reset(0.6, 0.2)
    assert online.step(data.time_s[0], data.current_a[0], data.voltage_v[0], 25.0).soc > 0.6
    assert "states can be estimated online" in cell.summary()
    missing = CyclingData.from_arrays(data.time_s, data.current_a, data.voltage_v)
    with pytest.raises(ParameterError, match="temperature"):
        cell.estimate_states(missing, initial_soc=0.6, initial_soc_std=0.2)


# ---------------------------------------------------------------------- noise model
def _ar1(n: int, dt: float, tau: float, std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    decay = np.exp(-dt / tau)
    shocks = rng.normal(0.0, std * np.sqrt(1.0 - decay**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, std)
    for k in range(1, n):
        out[k] = decay * out[k - 1] + shocks[k]
    return out


def test_voltage_error_statistics_recovers_correlation_time():
    from celltwin.estimation import voltage_error_statistics

    dt, tau = 0.5, 20.0
    time = np.arange(400_000) * dt
    rms, correlation = voltage_error_statistics(time, _ar1(time.size, dt, tau, 0.02, 0))
    assert rms == pytest.approx(0.02, rel=0.05)
    assert correlation == pytest.approx(tau, rel=0.2)
    white_rms, white_time = voltage_error_statistics(
        time, np.random.default_rng(1).normal(0, 0.01, time.size)
    )
    assert white_rms == pytest.approx(0.01, rel=0.02)
    assert white_time < 2 * dt
    residual = _ar1(time.size, dt, tau, 0.02, 0)
    finite_rms = np.sqrt(np.mean(np.delete(residual, np.s_[::7]) ** 2))
    residual[::7] = np.nan  # missing samples are dropped, not filled
    assert voltage_error_statistics(time, residual)[0] == pytest.approx(finite_rms)
    with pytest.raises(ParameterError, match="does not vary"):
        voltage_error_statistics(time, np.full(time.size, 0.003))
    with pytest.raises(ParameterError, match="three"):
        voltage_error_statistics([0.0, 1.0], [0.1, np.nan])


def test_noise_from_residuals():
    dt = 1.0
    time = np.arange(50_000) * dt
    records = [
        (time, _ar1(time.size, dt, tau, std, seed))
        for tau, std, seed in ((10.0, 0.01, 0), (30.0, 0.02, 1), (60.0, 0.04, 2))
    ]
    noise = EKFNoise.from_residuals(records, soc_rate=3e-5)
    assert noise.voltage_std_v == pytest.approx(0.02, rel=0.1)
    assert noise.voltage_correlation_time_s == pytest.approx(30.0, rel=0.3)
    assert noise.soc_rate == 3e-5
    with pytest.raises(ParameterError, match="At least one"):
        EKFNoise.from_residuals([])
    with pytest.raises(ParameterError, match="non-negative"):
        EKFNoise(voltage_correlation_time_s=-1.0)


def test_correlation_time_inflates_update_variance(ocv, profile):
    time, current, _ = profile
    truth = TheveninModel(BASE, ocv).simulate(time, current, 0.9)
    white = ExtendedKalmanFilter(BASE, ocv, EKFNoise(voltage_std_v=0.01))
    colored = ExtendedKalmanFilter(
        BASE, ocv, EKFNoise(voltage_std_v=0.01, voltage_correlation_time_s=100.0)
    )
    a = white.run(time, current, truth.terminal_voltage_v, 0.6, 0.2)
    b = colored.run(time, current, truth.terminal_voltage_v, 0.6, 0.2)
    # the first update is not inflated; later ones by 2 tau / dt
    assert b.innovation_std_v[0] == pytest.approx(a.innovation_std_v[0])
    assert np.all(b.innovation_std_v[1:] > a.innovation_std_v[1:])
    # fewer effective measurements: the SOC uncertainty shrinks more slowly
    assert b.soc_std[-1] > a.soc_std[-1]


# ---------------------------------------------------------------------- current-sensor offset
def test_current_bias_state_estimates_sensor_offset(ocv):
    """A constant offset is learned; SOC then stays on the truth instead of drifting."""
    data = generate_synthetic_dataset(
        random_dynamic_segments(3.0, duration_s=7200.0, initial_soc=0.9, seed=8),
        parameters=BASE,
        initial_soc=0.9,
        voltage_noise_std_v=2e-3,
        seed=8,
    )
    truth = TheveninModel(BASE, ocv).simulate(data.time_s, data.current_a, 0.9)
    measured = data.current_a + 0.1  # sensor reads 0.1 A too high
    noise = EKFNoise(voltage_std_v=3e-3)
    plain = ExtendedKalmanFilter(BASE, ocv, noise).run(
        data.time_s, measured, data.voltage_v, 0.9, 0.01
    )
    ekf = ExtendedKalmanFilter(BASE, ocv, noise, current_bias=True)
    assert ekf.state_names == ("soc", "vp1", "i_bias")
    result = ekf.run(data.time_s, measured, data.voltage_v, 0.9, 0.01, current_bias_std_a=0.3)
    bias = result.states[:, -1]
    late = result.time_s > result.time_s[0] + 3600.0
    assert np.all(np.abs(bias[late] - 0.1) < 0.02)
    assert np.all(np.abs(bias[late] - 0.1) < 3.0 * result.state_std[late, -1])
    with_bias = result.soc_metrics(truth.soc, after_s=3600.0)["max_abs"]
    without = plain.soc_metrics(truth.soc, after_s=3600.0)["max_abs"]
    assert with_bias < 0.005
    assert with_bias < without / 2.0
    assert "i_bias" in result.to_frame().columns


def test_current_bias_state_without_offset_and_without_updates(ocv, profile):
    time, current, temperature = profile
    truth = TheveninModel(FULL, ocv).simulate(time, current, 0.9, temperature_c=temperature)
    ekf = ExtendedKalmanFilter(FULL, ocv, EKFNoise(voltage_std_v=2e-3), current_bias=True)
    result = ekf.run(time, current, truth.terminal_voltage_v, 0.9, 0.01, temperature_c=temperature)
    # no offset in the data: the estimate stays near zero and SOC on the truth
    assert abs(result.states[-1, -1]) < 0.01
    assert result.soc_metrics(truth.soc)["max_abs"] < 0.005
    # with a zero-mean offset prior and no measurements, the mean equals the simulation
    blind = ekf.run(
        time, current, np.full(time.size, np.nan), 0.9, 0.01, temperature_c=temperature
    )
    np.testing.assert_allclose(blind.soc, truth.soc, rtol=0, atol=1e-12)
    assert blind.state_std[-1, -1] == pytest.approx(
        np.hypot(0.1, 1e-6 * np.sqrt(time[-1] - time[0])), rel=1e-6
    )
    with pytest.raises(ParameterError, match="current_bias_std_a"):
        ekf.reset(0.5, 0.1, current_bias_std_a=-1.0)
