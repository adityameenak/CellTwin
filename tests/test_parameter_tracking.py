"""Online resistance and capacity estimation. All data are synthetic."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from celltwin import (
    CapacityEstimator,
    DigitalTwin,
    EKFNoise,
    ExtendedKalmanFilter,
    OCVCurve,
    ParameterTracker,
    ResistanceEstimator,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninParameters,
)
from celltwin.data.synthetic import generate_synthetic_dataset, synthetic_ocv_curve
from celltwin.estimation.capacity import CapacitySegment
from celltwin.exceptions import CellTwinWarning, ModelFormatError, ParameterError

NEW = TheveninParameters(0.020, 0.010, 2000.0, 3.0)  # values invented for verification
NOISE = EKFNoise(voltage_std_v=0.01)


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


def pulse_profile(capacity_ah, seed=0):
    """Two 40 % discharges and a 50 % charge made of random pulses, with long rests."""
    rng = np.random.default_rng(seed)
    segments = [(60.0, 0.0), (120.0, 3.0)]  # leave full charge before any regen
    for direction, depth in ((1, 0.4), (1, 0.4), (-1, 0.5)):
        moved = 0.0
        while moved < depth * capacity_ah * 3600.0:
            duration = float(rng.uniform(20, 60))
            current = direction * float(rng.uniform(0.5, 5.0))
            if rng.random() < 0.25:
                current *= -0.5
            segments.append((duration, current))
            moved += direction * duration * current
        segments.append((1200.0, 0.0))
    return segments


def aged_data(capacity_factor, resistance_factor, ocv):
    aged = NEW.with_values(
        capacity_ah=NEW.capacity_ah * capacity_factor,
        r0_ohm=NEW.r0_ohm * resistance_factor,
    )
    return generate_synthetic_dataset(
        pulse_profile(aged.capacity_ah),
        parameters=aged,
        ocv_curve=ocv,
        initial_soc=1.0,
        voltage_noise_std_v=1e-3,
        current_noise_std_a=0.005,
    )


def make_tracker(ocv, **kwargs):
    return ParameterTracker(
        ExtendedKalmanFilter(NEW, ocv, NOISE),
        resistance=ResistanceEstimator(),
        capacity=CapacityEstimator(NEW, ocv),
        **kwargs,
    )


def track(tracker, data):
    return tracker.run(
        data.time_s,
        data.current_a,
        data.voltage_v,
        1.0,
        0.01,
        initial_soc_is_reference=True,
    )


# ------------------------------------------------------------------ filter corrections
@pytest.mark.parametrize(
    "parameters",
    [
        TheveninParameters(0.015, 0.01, 2000.0, 3.0, hysteresis_v=0.01, hysteresis_rate=30.0),
        SOCDependentParameters.from_constant(NEW, [0, 0.5, 1]).with_values(
            r0_ohm=[0.03, 0.022, 0.02]
        ),
    ],
)
def test_corrections_equal_a_filter_built_with_scaled_parameters(parameters, ocv):
    scaled = parameters.with_values(
        capacity_ah=parameters.capacity_ah * 0.8,
        r0_ohm=np.asarray(parameters.r0_ohm) * 1.4
        if isinstance(parameters, SOCDependentParameters)
        else parameters.r0_ohm * 1.4,
    )
    corrected = ExtendedKalmanFilter(parameters, ocv, NOISE, current_bias=True)
    corrected.set_parameter_corrections(capacity_scale=0.8, resistance_scale=1.4)
    rebuilt = ExtendedKalmanFilter(scaled, ocv, NOISE, current_bias=True)
    time = np.arange(0.0, 200.0, 2.0)
    current = 3.0 * np.sin(time / 17.0)
    voltage = 3.8 - 0.02 * current
    first = corrected.run(time, current, voltage, 0.7, 0.1)
    second = rebuilt.run(time, current, voltage, 0.7, 0.1)
    np.testing.assert_allclose(first.states, second.states, rtol=0, atol=1e-12)
    np.testing.assert_allclose(first.state_std, second.state_std, rtol=1e-10)


@pytest.mark.parametrize("name", ["capacity_scale", "resistance_scale"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_invalid_correction_is_rejected(name, value, ocv):
    ekf = ExtendedKalmanFilter(NEW, ocv)
    with pytest.raises(ParameterError):
        ekf.set_parameter_corrections(**{name: value})


def test_checkpoint_keeps_corrections_and_reads_version_1(tmp_path, ocv):
    ekf = ExtendedKalmanFilter(NEW, ocv, NOISE)
    ekf.set_parameter_corrections(capacity_scale=0.85, resistance_scale=1.3)
    ekf.reset(0.6, 0.1)
    ekf.step(0.0, 1.0, 3.7)
    path = ekf.save_checkpoint(tmp_path / "ekf.json")
    restored = ExtendedKalmanFilter.load_checkpoint(path)
    assert (restored.capacity_scale, restored.resistance_scale) == (0.85, 1.3)
    ekf.step(10.0, -2.0, 3.75)
    restored.step(10.0, -2.0, 3.75)
    np.testing.assert_array_equal(restored.state.mean, ekf.state.mean)

    document = json.loads(path.read_text())
    del document["corrections"]
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):  # version 2 requires the corrections
        ExtendedKalmanFilter.load_checkpoint(path)
    document["schema_version"] = 1
    path.write_text(json.dumps(document))
    old = ExtendedKalmanFilter.load_checkpoint(path)
    assert (old.capacity_scale, old.resistance_scale) == (1.0, 1.0)

    document["schema_version"] = 2
    document["corrections"] = {"capacity_scale": 0.0, "resistance_scale": 1.0}
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):
        ExtendedKalmanFilter.load_checkpoint(path)


# ------------------------------------------------------------------ resistance
def test_resistance_estimator_recovers_the_factor():
    estimator = ResistanceEstimator()
    rng = np.random.default_rng(0)
    for _ in range(200):
        regressor = float(rng.uniform(-0.05, 0.05))
        estimator.predict(1.0)
        estimator.update(1.7 * regressor + float(rng.normal(0, 0.002)), regressor)
    assert estimator.scale == pytest.approx(1.7, abs=0.02)
    assert estimator.std < 0.02
    assert estimator.n_updates == 200
    before = estimator.std
    estimator.predict(3600.0)
    assert estimator.std > before
    estimator.reset()
    assert (estimator.scale, estimator.std, estimator.n_updates) == (1.0, 0.3, 0)


def test_resistance_estimator_validation():
    with pytest.raises(ParameterError):
        ResistanceEstimator(voltage_step_std_v=0.0)
    with pytest.raises(ParameterError):
        ResistanceEstimator(initial_std=-1.0)
    with pytest.raises(ParameterError):
        ResistanceEstimator().update(np.nan, 1.0)
    with pytest.raises(ParameterError):
        ResistanceEstimator().predict(-1.0)
    with pytest.raises(ParameterError):
        ResistanceEstimator(window_s=2.0, max_window_s=1.0)
    with pytest.raises(ParameterError):
        ResistanceEstimator(window_s=0.2, settle_s=0.5)


def test_constant_current_gives_no_resistance_information(ocv):
    tracker = ParameterTracker(
        ExtendedKalmanFilter(NEW, ocv, NOISE), resistance=ResistanceEstimator()
    )
    time = np.arange(0.0, 100.0)
    result = tracker.run(time, np.ones(time.size), np.full(time.size, 3.8), 0.7, 0.1)
    assert result.n_resistance_updates == 0
    assert np.all(result.resistance_scale == 1.0)
    assert np.all(np.isnan(result.capacity_ah))


# ------------------------------------------------------------------ capacity
def add_segments(estimator, charge, change, charge_std, change_std):
    estimator.segments = [
        CapacitySegment(k, k + 1, q, x, charge_std, change_std)
        for k, (q, x) in enumerate(zip(charge, change, strict=True))
    ]


def test_single_exact_segment_gives_charge_over_soc_change(ocv):
    estimator = CapacityEstimator(NEW, ocv, prior_std_ah=100.0)
    add_segments(estimator, [1.25], [0.5], 0.0, 0.01)
    estimate = estimator.estimate()
    assert estimate.capacity_ah == pytest.approx(2.5, abs=1e-3)
    assert estimate.n_segments == 1
    assert estimate.std_ah == pytest.approx(2.5 * 0.01 / 0.5, rel=0.05)
    assert not estimate.at_search_bound


def test_total_least_squares_is_not_biased_low_like_ordinary_least_squares(ocv):
    rng = np.random.default_rng(3)
    true_change = rng.uniform(0.3, 0.6, 2000)
    change = true_change + rng.normal(0, 0.12, true_change.size)
    charge = 2.5 * true_change + rng.normal(0, 0.005, true_change.size)
    estimator = CapacityEstimator(NEW, ocv, prior_std_ah=100.0)
    add_segments(estimator, charge, change, 0.005, 0.12)
    ordinary = float(np.sum(charge * change) / np.sum(change**2))
    assert ordinary < 2.4  # the errors-in-variables bias
    assert estimator.estimate().capacity_ah == pytest.approx(2.5, abs=0.03)


def test_forgetting_follows_a_fading_capacity(ocv):
    change = [0.5] * 40
    charge = [1.5] * 20 + [1.25] * 20
    results = {}
    for forgetting in (1.0, 0.7):
        estimator = CapacityEstimator(NEW, ocv, forgetting=forgetting)
        add_segments(estimator, charge, change, 0.005, 0.01)
        results[forgetting] = estimator.estimate().capacity_ah
    assert results[0.7] == pytest.approx(2.5, abs=0.02)
    assert results[1.0] > 2.65


def test_no_segments_returns_the_prior(ocv):
    estimate = CapacityEstimator(NEW, ocv).estimate()
    assert (estimate.capacity_ah, estimate.n_segments) == (3.0, 0)
    assert estimate.std_ah == pytest.approx(0.6)


def feed(estimator, samples):
    for sample in samples:
        estimator.step(*sample)
    estimator.finalize()


def rest(start, duration, ocv, soc, step=100.0):
    return [(float(t), 0.0, float(ocv(soc))) for t in np.arange(start, start + duration, step)]


def constant_current(start, duration, current, step=100.0):
    return [(float(t), current, 3.5) for t in np.arange(start, start + duration, step)]


def test_segment_from_two_rests_including_a_final_one(ocv):
    estimator = CapacityEstimator(NEW, ocv, max_gap_s=200.0)
    # 1.5 A for 3600 s = 1.5 Ah, from SOC 0.9 to 0.3 -> 2.5 Ah
    samples = rest(0, 900, ocv, 0.9) + constant_current(900, 3600, 1.5) + rest(4500, 900, ocv, 0.3)
    for sample in samples:
        assert not estimator.step(*sample)
    assert estimator.finalize()
    assert not estimator.finalize()  # the same rest is used once
    (segment,) = estimator.segments
    assert segment.charge_ah == pytest.approx(1.5)
    assert segment.soc_change == pytest.approx(0.6, abs=1e-3)
    assert estimator.estimate().capacity_ah == pytest.approx(2.5, abs=0.05)


def test_charging_segment_has_negative_charge_and_change(ocv):
    estimator = CapacityEstimator(NEW, ocv, max_gap_s=200.0)
    feed(
        estimator,
        rest(0, 900, ocv, 0.3) + constant_current(900, 3600, -1.5) + rest(4500, 900, ocv, 0.9),
    )
    (segment,) = estimator.segments
    assert segment.charge_ah == pytest.approx(-1.5)
    assert segment.soc_change == pytest.approx(-0.6, abs=1e-3)


@pytest.mark.parametrize(
    "disturbance",
    [
        [(2000.0, np.nan, 3.5)],  # missing current
        [],  # a gap while current flows (below)
    ],
)
def test_missing_current_or_gap_discards_the_open_segment(disturbance, ocv):
    estimator = CapacityEstimator(NEW, ocv, max_gap_s=200.0)
    middle = constant_current(900, 3600, 1.5)
    if disturbance:
        middle = [s for s in middle if s[0] < 2000] + disturbance
        middle += [s for s in constant_current(900, 3600, 1.5) if s[0] > 2000]
    else:
        middle = [s for s in middle if not 1500 < s[0] < 2500]
    feed(estimator, rest(0, 900, ocv, 0.9) + middle + rest(4500, 900, ocv, 0.3))
    assert estimator.segments == []
    assert estimator.n_broken_segments == 1


def test_short_rest_small_soc_change_and_out_of_range_rest(ocv):
    short = CapacityEstimator(NEW, ocv, max_gap_s=200.0)
    discharge = rest(0, 900, ocv, 0.9) + constant_current(900, 3600, 1.5)
    feed(short, discharge + rest(4500, 300, ocv, 0.3))
    assert short.segments == []

    small = CapacityEstimator(NEW, ocv, max_gap_s=200.0)
    discharge = rest(0, 900, ocv, 0.9) + constant_current(900, 600, 1.5)
    feed(small, discharge + rest(1500, 900, ocv, 0.8))
    assert small.segments == []

    outside = CapacityEstimator(NEW, ocv)
    feed(outside, [(float(t), 0.0, 5.0) for t in range(0, 900, 100)])
    assert outside.n_rejected_rests == 1


def test_known_soc_anchor_and_hysteresis_correction(ocv):
    parameters = NEW.with_values(hysteresis_v=0.02, hysteresis_rate=100.0)
    estimator = CapacityEstimator(parameters, ocv, initial_hysteresis=1.0, max_gap_s=200.0)
    estimator.set_soc_anchor(1.0, 0.005)
    # after the discharge h = -1: the rest voltage sits 20 mV below the OCV
    ending = [(t, i, v - 0.02) for t, i, v in rest(3600, 900, ocv, 0.4)]
    feed(estimator, constant_current(0, 3600, 1.5) + ending)
    (segment,) = estimator.segments
    assert segment.soc_change == pytest.approx(0.6, abs=1e-3)


def cycled(ocv, repeats):
    """Rest-discharge-rest-charge repeats of a 2.5 Ah cell with *no* rest hysteresis."""
    samples, start = rest(0, 900, ocv, 0.9), 900
    for _ in range(repeats):
        for current, soc in ((1.5, 0.3), (-1.5, 0.9)):
            samples += constant_current(start, 3600, current)
            samples += rest(start + 3600, 900, ocv, soc)
            start += 4500
    return samples


def estimate_cycled(ocv, repeats, **settings):
    parameters = NEW.with_values(hysteresis_v=0.02, hysteresis_rate=100.0)
    estimator = CapacityEstimator(
        parameters, ocv, initial_hysteresis=1.0, max_gap_s=200.0, prior_std_ah=100.0, **settings
    )
    feed(estimator, cycled(ocv, repeats))
    return estimator, estimator.estimate()


def test_wrong_hysteresis_correction_is_covered_by_the_standard_deviation(ocv):
    # the model corrects 20 mV that the rested cell does not have
    _, ignored = estimate_cycled(ocv, 3, hysteresis_uncertainty=0.0)
    _, default = estimate_cycled(ocv, 3)
    _, measured = estimate_cycled(ocv, 3, rest_hysteresis_v=0.0)
    assert default.capacity_ah == ignored.capacity_ah  # only the uncertainty differs
    error = abs(default.capacity_ah - 2.5)
    assert error > 3.0 * ignored.std_ah  # biased, and unaware of it
    assert error < 1.5 * default.std_ah
    assert measured.capacity_ah == pytest.approx(2.5, abs=0.002)


def test_common_hysteresis_error_does_not_average_out(ocv):
    few, many = (estimate_cycled(ocv, n)[1] for n in (1, 8))
    independent = [estimate_cycled(ocv, n, hysteresis_uncertainty=0.0)[1].std_ah for n in (1, 8)]
    assert independent[1] < 0.5 * independent[0]
    assert many.std_ah > 0.8 * few.std_ah


def test_common_error_of_one_segment_and_its_cancellation(ocv):
    # one exact segment: dQ/Q = d(SOC change)/(SOC change)
    estimator = CapacityEstimator(NEW, ocv, prior_std_ah=100.0)
    estimator.segments = [CapacitySegment(0.0, 1.0, 1.25, 0.5, 0.0, 0.01, 0.02)]
    independent = 2.5 * 0.01 / 0.5
    assert estimator.estimate().std_ah == pytest.approx(
        math.hypot(independent, 2.5 * 0.02 / 0.5), rel=0.05
    )
    # equal bias at both ends of a segment leaves no common error
    parameters = NEW.with_values(hysteresis_v=0.02, hysteresis_rate=100.0)
    same = CapacityEstimator(parameters, ocv, initial_hysteresis=-1.0, max_gap_s=200.0)
    first = [(t, i, v - 0.02) for t, i, v in rest(0, 900, ocv, 0.7)]
    last = [(t, i, v - 0.02) for t, i, v in rest(4500, 900, ocv, 0.3)]
    feed(same, first + constant_current(900, 3600, 1.0) + last)
    (segment,) = same.segments
    slopes = ocv.derivative(np.array([0.7, 0.3]))
    assert segment.soc_change_bias == pytest.approx(-0.02 / slopes[0] + 0.02 / slopes[1], rel=0.01)


@pytest.mark.parametrize(
    "settings",
    [{"hysteresis_uncertainty": -1.0}, {"rest_hysteresis_v": -0.01}, {"rest_hysteresis_v": 0.0}],
)
def test_hysteresis_settings_validation(settings, ocv):
    parameters = (
        NEW
        if settings == {"rest_hysteresis_v": 0.0}
        else NEW.with_values(hysteresis_v=0.02, hysteresis_rate=100.0)
    )
    with pytest.raises(ParameterError):
        CapacityEstimator(parameters, ocv, **settings)


def test_capacity_estimator_validation(ocv):
    with pytest.warns(CellTwinWarning):
        flat = OCVCurve([0, 0.5, 1], [3.0, 3.8, 3.7])
    with pytest.raises(ParameterError):
        CapacityEstimator(NEW, flat)
    for kwargs in (
        {"forgetting": 0.0},
        {"min_soc_change": 0.0},
        {"rest_voltage_std_v": 0.0},
        {"prior_std_ah": -1.0},
        {"initial_hysteresis": 2.0},
        {"min_rest_s": -1.0},
    ):
        with pytest.raises(ParameterError):
            CapacityEstimator(NEW, ocv, **kwargs)
    estimator = CapacityEstimator(NEW, ocv)
    estimator.step(0.0, 0.0, 3.8)
    with pytest.raises(ParameterError):
        estimator.step(0.0, 0.0, 3.8)
    with pytest.raises(ParameterError):
        estimator.set_soc_anchor(1.5, 0.1)


# ------------------------------------------------------------------ tracker
@pytest.mark.parametrize(("capacity_factor", "resistance_factor"), [(0.85, 1.4), (0.7, 2.0)])
def test_tracker_recovers_an_aged_cell(capacity_factor, resistance_factor, ocv):
    data = aged_data(capacity_factor, resistance_factor, ocv)
    result = track(make_tracker(ocv), data)
    assert len(result.capacity_segments) == 3
    assert result.capacity_ah[-1] == pytest.approx(3.0 * capacity_factor, rel=0.01)
    assert result.resistance_scale[-1] == pytest.approx(resistance_factor, rel=0.02)
    assert result.capacity_std_ah[-1] < 0.1
    assert list(result.to_frame().columns)[:2] == ["time_s", "soc"]


def test_apply_flags_leave_the_filter_unchanged(ocv):
    data = aged_data(0.85, 1.4, ocv)
    tracker = make_tracker(ocv, apply_resistance=False, apply_capacity=False)
    result = track(tracker, data)
    assert (tracker.estimator.capacity_scale, tracker.estimator.resistance_scale) == (1.0, 1.0)
    plain = ExtendedKalmanFilter(NEW, ocv, NOISE).run(
        data.time_s, data.current_a, data.voltage_v, 1.0, 0.01
    )
    np.testing.assert_array_equal(result.soc, plain.soc)
    assert result.resistance_scale[-1] == pytest.approx(1.4, rel=0.02)


def test_applied_corrections_and_second_run_from_scratch(ocv):
    data = aged_data(0.85, 1.4, ocv)
    tracker = make_tracker(ocv, apply_resistance=True)
    first = track(tracker, data)
    assert tracker.estimator.resistance_scale == first.resistance_scale[-1]
    assert tracker.estimator.capacity_scale == pytest.approx(first.capacity_ah[-1] / 3.0)
    second = track(tracker, data)
    np.testing.assert_array_equal(first.soc, second.soc)
    np.testing.assert_array_equal(first.capacity_ah, second.capacity_ah)


def test_online_steps_equal_batch_run_with_missing_voltage(ocv):
    data = aged_data(0.85, 1.4, ocv)
    voltage = data.voltage_v.copy()
    voltage[200:230] = np.nan
    batch = make_tracker(ocv).run(data.time_s, data.current_a, voltage, 0.9, 0.1)
    online = make_tracker(ocv)
    online.reset(0.9, 0.1)
    for t, i, v in zip(data.time_s, data.current_a, voltage, strict=True):
        sample = online.step(float(t), float(i), float(v))
    sample = online.finalize()
    assert sample.soc == batch.soc[-1]
    assert sample.resistance_scale == batch.resistance_scale[-1]
    assert sample.capacity_ah == batch.capacity_ah[-1]
    assert np.isfinite(batch.resistance_scale).all()


def test_tracker_needs_an_estimator(ocv):
    ekf = ExtendedKalmanFilter(NEW, ocv)
    with pytest.raises(ParameterError):
        ParameterTracker(ekf)
    with pytest.raises(ParameterError):
        ParameterTracker(ekf, resistance=ResistanceEstimator()).reset(
            1.0, 0.01, initial_soc_is_reference=True
        )


def test_temperature_dependent_model_and_twin_factory(ocv):
    parameters = TemperatureDependentParameters(
        [0.0, 40.0], [NEW.with_values(capacity_ah=2.6), NEW]
    )
    cell = DigitalTwin(3.0)
    cell.set_ocv_curve(ocv)
    cell.set_parameters(parameters=parameters)
    tracker = cell.parameter_tracker(NOISE)
    time = np.arange(0.0, 60.0)
    current = np.where((time // 10) % 2 == 0, 2.0, 0.0)
    result = tracker.run(time, current, np.full(time.size, 3.8), 0.7, 0.1, temperature_c=20.0)
    assert result.n_resistance_updates > 0
    assert result.capacity_ah[-1] == pytest.approx(parameters.capacity_at(20.0))
    assert cell.parameter_tracker(capacity=False).capacity is None
    assert cell.parameter_tracker(resistance=False).resistance is None


def test_resistance_correction_scales_ohmic_and_butler_volmer_drop(ocv):
    parameters = NEW.with_values(exchange_current_a=2.0)
    voltages = []
    for scale in (1.0, 1.5):
        ekf = ExtendedKalmanFilter(parameters, ocv, NOISE)
        ekf.set_parameter_corrections(resistance_scale=scale)
        result = ekf.run([0.0], [4.0], [np.nan], 0.5, 0.1, temperature_c=25.0)
        voltages.append(result.predicted_voltage_v[0])
        resistive = ekf._resistive_voltage(4.0, 25.0)
    assert resistive > 4.0 * 0.020
    assert voltages[0] - voltages[1] == pytest.approx(0.5 * resistive)


def test_slow_voltage_response_is_captured_by_the_window(ocv):
    """The voltage reaches the new ohmic level over 0.5 s; consecutive differences miss it."""
    time = np.arange(0.0, 400.0, 0.1)
    current = np.where((time // 5) % 2 == 0, 3.0, 0.0)
    kernel = np.ones(5) / 5.0
    lagged = np.convolve(current, kernel)[: time.size]
    flat = OCVCurve([0.0, 1.0], [3.8, 3.8001], interpolation="linear")
    parameters = TheveninParameters(0.02, 1e-6, 1e6, 300.0)
    voltage = 3.8 - 0.02 * lagged
    scales = {}
    for window_s in (0.1, 1.0):
        tracker = ParameterTracker(
            ExtendedKalmanFilter(parameters, flat, NOISE),
            resistance=ResistanceEstimator(
                window_s=window_s, settle_s=0.0 if window_s < 0.5 else 0.5
            ),
        )
        scales[window_s] = tracker.run(time, current, voltage, 0.5, 0.01).resistance_scale[-1]
    assert scales[1.0] == pytest.approx(1.0, abs=0.03)
    assert scales[0.1] < 0.5


def test_charge_is_taken_at_the_rest_voltage_not_at_the_next_sample(ocv):
    """With linear interpolation the step after a rest carries charge; it is not part of
    the segment that ends at that rest."""
    estimator = CapacityEstimator(NEW, ocv, max_gap_s=200.0, current_interpolation="linear")
    estimator.set_soc_anchor(0.9, 0.005)
    samples = [(0.0, 0.0, 3.9), (1.0, 1.5, 3.8), (3600.0, 1.5, 3.7), (3601.0, 0.0, 3.6)]
    for sample in samples[:2]:
        estimator.step(*sample)
    for t in np.arange(101.0, 3600.0, 100.0):
        estimator.step(float(t), 1.5, 3.7)
    for sample in samples[2:]:
        estimator.step(*sample)
    for t in np.arange(3700.0, 4500.0, 100.0):
        estimator.step(float(t), 0.0, float(ocv(0.3)))
    assert estimator.step(4600.0, 30.0, 3.4)  # a large current resumes after 200 s
    (segment,) = estimator.segments
    assert segment.charge_ah == pytest.approx(1.5, abs=1e-6)


def test_temperature_dependent_capacity_estimation_requires_temperature(ocv):
    parameters = TemperatureDependentParameters([0.0, 40.0], [NEW, NEW])
    estimator = CapacityEstimator(parameters, ocv, prior_capacity_ah=3.0)
    with pytest.raises(ParameterError, match="temperature_c"):
        estimator.step(0.0, 0.0, 3.8)


def test_estimate_at_the_search_bound_is_not_applied(ocv):
    # the real capacity is far below the search range around this prior
    tracker = ParameterTracker(
        ExtendedKalmanFilter(NEW, ocv, NOISE),
        capacity=CapacityEstimator(NEW, ocv, prior_capacity_ah=20.0, prior_std_ah=20.0),
    )
    data = aged_data(1.0, 1.0, ocv)
    track(tracker, data)
    assert tracker.capacity.estimate().at_search_bound
    assert tracker.estimator.capacity_scale == 1.0


def test_tracker_on_a_restored_filter_keeps_its_resistance_correction(tmp_path, ocv):
    ekf = ExtendedKalmanFilter(NEW, ocv, NOISE)
    ekf.set_parameter_corrections(resistance_scale=1.4)
    ekf.reset(0.7, 0.1)
    ekf.step(0.0, 0.0, 3.8)
    restored = ExtendedKalmanFilter.load_checkpoint(ekf.save_checkpoint(tmp_path / "e.json"))
    tracker = ParameterTracker(restored, resistance=ResistanceEstimator(), apply_resistance=True)
    first = tracker.step(0.5, 0.0, 3.8)  # no information yet
    assert first.resistance_scale == 1.4
    for k in range(1, 40):  # current steps after the restart
        current = 2.0 if (k // 5) % 2 else 0.0
        voltage = float(ocv(0.7)) - current * NEW.r0_ohm * 1.4
        sample = tracker.step(float(k), current, voltage)
    assert tracker.resistance.n_updates > 0
    assert sample.resistance_scale == pytest.approx(1.4, abs=0.1)


def test_resistance_is_reported_but_not_applied_by_default(ocv):
    data = aged_data(0.85, 1.4, ocv)
    tracker = make_tracker(ocv)
    result = track(tracker, data)
    assert result.resistance_scale[-1] == pytest.approx(1.4, rel=0.02)
    assert tracker.estimator.resistance_scale == 1.0
    assert tracker.estimator.capacity_scale != 1.0
