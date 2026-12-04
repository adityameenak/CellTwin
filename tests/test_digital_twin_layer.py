"""History, recalibration, resistance baseline and prediction. All data are synthetic."""

from __future__ import annotations

import json

import numpy as np
import pytest

from celltwin import (
    CellHistory,
    DigitalTwin,
    EKFNoise,
    ExtendedKalmanFilter,
    ParameterTracker,
    ResistanceEstimator,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
    predict_ahead,
)
from celltwin.data import CyclingData
from celltwin.data.synthetic import generate_synthetic_dataset, synthetic_ocv_curve
from celltwin.estimation import CapacitySegment
from celltwin.exceptions import CellTwinWarning, ModelFormatError, ParameterError

NEW = TheveninParameters(0.020, 0.010, 2000.0, 3.0)  # values invented for verification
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
TABLES = SOCDependentParameters.from_constant(FULL, [0.0, 0.5, 1.0]).with_values(
    r0_ohm=[0.02, 0.014, 0.012], r1_ohm=[0.014, 0.009, 0.008]
)
NOISE = EKFNoise(voltage_std_v=0.01)


@pytest.fixture(scope="module")
def ocv():
    return synthetic_ocv_curve()


def profile(capacity_ah, seed=0, rest=900.0):
    """One 45 % discharge of random pulses between rests."""
    rng = np.random.default_rng(seed)
    segments = [(rest, 0.0)]
    moved = 0.0
    while moved < 0.45 * capacity_ah * 3600.0:
        duration, current = float(rng.uniform(20, 60)), float(rng.uniform(0.5, 5.0))
        if rng.random() < 0.25:
            current *= -0.5
        segments.append((duration, current))
        moved += duration * current
    segments.append((rest, 0.0))
    return segments


def record(ocv, parameters, seed=0, initial_soc=0.9):
    return generate_synthetic_dataset(
        profile(parameters.capacity_ah, seed),
        parameters=parameters,
        ocv_curve=ocv,
        initial_soc=initial_soc,
        voltage_noise_std_v=1e-3,
        seed=seed,
    )


def cell_with(ocv, parameters=NEW):
    cell = DigitalTwin(NEW.capacity_ah)
    cell.set_ocv_curve(ocv)
    cell.set_parameters(parameters=parameters)
    return cell


# ------------------------------------------------------------------ resistance baseline
def test_baseline_makes_an_unchanged_cell_read_unchanged(ocv):
    """The model's resistance is 25 % high; relative to that baseline nothing changed."""
    data = record(ocv, NEW.with_values(r0_ohm=0.016))
    tracker = ParameterTracker(
        ExtendedKalmanFilter(NEW, ocv, NOISE),
        resistance=ResistanceEstimator(),
        resistance_baseline=0.8,
    )
    assert tracker.apply_resistance
    tracker.reset(0.9, 0.05)
    assert tracker.estimator.resistance_scale == 1.0  # nothing measured yet
    result = tracker.run(data.time_s, data.current_a, data.voltage_v, 0.9, 0.05)
    assert result.resistance_scale[-1] == pytest.approx(0.8, abs=0.02)
    assert tracker.estimator.resistance_scale == pytest.approx(1.0, abs=0.03)


def test_baseline_validation(ocv):
    ekf = ExtendedKalmanFilter(NEW, ocv)
    with pytest.raises(ParameterError):
        ParameterTracker(ekf, resistance=ResistanceEstimator(), resistance_baseline=0.0)
    plain = ParameterTracker(ekf, resistance=ResistanceEstimator())
    assert not plain.apply_resistance


# ------------------------------------------------------------------ history and updates
def update(cell, data, **kwargs):
    return cell.update(data, initial_soc=0.9, initial_soc_std=0.05, noise=NOISE, **kwargs)


def test_updates_accumulate_history_and_capacity_segments(ocv):
    aged = NEW.with_values(capacity_ah=2.55, r0_ohm=0.028)
    cell = cell_with(ocv)
    first, _ = update(cell, record(ocv, aged, seed=1), label="week 1", timestamp="2026-01-01")
    assert (first.new_capacity_segments, len(cell.history.capacity_segments)) == (1, 1)
    assert first.capacity_ah == pytest.approx(2.55, rel=0.03)
    assert first.resistance_factor == pytest.approx(1.4, rel=0.03)

    second, result = update(cell, record(ocv, aged, seed=2), label="week 2")
    assert (second.new_capacity_segments, len(cell.history.capacity_segments)) == (1, 2)
    assert second.capacity_std_ah < first.capacity_std_ah
    # the second session starts from the first session's resistance factor
    assert result.resistance_scale[0] == pytest.approx(first.resistance_factor)
    assert len(cell.history) == 2
    assert cell.parameters is NEW  # estimates do not rewrite the calibrated model

    cell.history.set_baseline(capacity_ah=3.0, resistance_factor=1.0)
    frame = cell.history.to_frame()
    assert frame.capacity_soh.iloc[-1] == pytest.approx(0.85, rel=0.03)
    assert frame.resistance_ratio.iloc[-1] == pytest.approx(1.4, rel=0.03)


def test_same_record_is_not_ingested_twice(ocv):
    cell = cell_with(ocv)
    data = record(ocv, NEW)
    update(cell, data)
    with pytest.raises(ParameterError, match="already"):
        update(cell, data)
    assert len(cell.history) == 1


def test_unobserved_quantities_are_none(ocv):
    time = np.arange(0.0, 100.0)
    data = CyclingData.from_arrays(time, np.ones(time.size), np.full(time.size, 3.8))
    cell = cell_with(ocv)
    entry, _ = update(cell, data)
    assert entry.capacity_ah is None
    assert entry.resistance_factor is None
    assert entry.mean_temperature_c is None
    assert entry.discharge_throughput_ah == pytest.approx(99 / 3600)
    assert cell.history.latest("capacity_ah") is None


def test_history_round_trip_and_continuation(tmp_path, ocv):
    aged = NEW.with_values(capacity_ah=2.55)
    cell = cell_with(ocv)
    update(cell, record(ocv, aged, seed=1))
    cell.history.set_baseline(capacity_ah=3.0)
    path = cell.history.save(tmp_path / "history.json")
    restored = cell_with(ocv)
    restored.history = CellHistory.load(path)
    assert restored.history == cell.history
    data = record(ocv, aged, seed=2)
    assert update(restored, data)[0] == update(cell, data)[0]
    with pytest.raises(FileExistsError):
        cell.history.save(path)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(schema_version=3),
        lambda d: d.update(schema_version=1),  # version 1 has no bias field
        lambda d: d["capacity_segments"][0].pop("soc_change_bias"),
        lambda d: d.update(format="celltwin.model"),
        lambda d: d.update(extra=1),
        lambda d: d["baseline"].update(capacity_ah=-1.0),
        lambda d: d["records"][0].update(capacity_ah="2"),
        lambda d: d["records"][0].update(duration_s=None),
        lambda d: d["records"][0].update(label=3),
        lambda d: d["capacity_segments"][0].update(soc_change_std=0.0),
        lambda d: d["capacity_segments"][0].pop("charge_ah"),
    ],
)
def test_malformed_history_is_rejected(mutation, tmp_path, ocv):
    cell = cell_with(ocv)
    update(cell, record(ocv, NEW))
    path = cell.history.save(tmp_path / "history.json")
    document = json.loads(path.read_text())
    mutation(document)
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):
        CellHistory.load(path)


def test_version_1_history_is_still_read(tmp_path, ocv):
    cell = cell_with(ocv)
    update(cell, record(ocv, NEW))
    path = cell.history.save(tmp_path / "history.json")
    document = json.loads(path.read_text())
    document["schema_version"] = 1
    for segment in document["capacity_segments"]:
        del segment["soc_change_bias"]
    path.write_text(json.dumps(document))
    restored = CellHistory.load(path)
    assert restored.capacity_segments
    assert all(s.soc_change_bias == 0.0 for s in restored.capacity_segments)
    assert restored.records == cell.history.records


def test_empty_history(tmp_path):
    history = CellHistory()
    assert history.to_frame().empty
    assert CellHistory.load(history.save(tmp_path / "h.json")) == history
    with pytest.raises(ParameterError):
        history.set_baseline(capacity_ah=0.0)


# ------------------------------------------------------------------ recalibration
@pytest.mark.parametrize("tabulated", [False, True])
def test_recalibration_adopts_a_better_model_and_rolls_back(tabulated, ocv):
    start = SOCDependentParameters.from_constant(NEW, [0.0, 0.5, 1.0]) if tabulated else NEW
    aged = NEW.with_values(r0_ohm=0.030)
    cell = cell_with(ocv, start)
    report = cell.recalibrate(
        record(ocv, aged, seed=1),
        record(ocv, aged, seed=2),
        initial_soc=0.9,
        validation_initial_soc=0.9,
    )
    assert report.adopted
    assert report.improvement > 0.5
    np.testing.assert_allclose(np.asarray(cell.parameters.r0_ohm)[()].mean(), 0.030, rtol=0.05)
    assert len(cell.model_versions) == 1
    cell.rollback()
    assert cell.parameters is start
    with pytest.raises(ParameterError):
        cell.rollback()


def test_recalibration_keeps_the_model_when_validation_does_not_improve(ocv):
    cell = cell_with(ocv)
    aged = NEW.with_values(r0_ohm=0.030)
    # fitted on a changed cell, validated on the unchanged one: must be refused
    report = cell.recalibrate(
        record(ocv, aged, seed=1),
        record(ocv, NEW, seed=2),
        initial_soc=0.9,
        validation_initial_soc=0.9,
    )
    assert not report.adopted
    assert report.improvement < 0
    assert cell.parameters is NEW
    assert cell.model_versions == []


def test_recalibration_refuses_identical_data_and_temperature_tables(ocv):
    data = record(ocv, NEW)
    arguments = {"initial_soc": 0.9, "validation_initial_soc": 0.9}
    with pytest.raises(ParameterError, match="differ"):
        cell_with(ocv).recalibrate(data, data, **arguments)
    tables = TemperatureDependentParameters([0.0, 40.0], [NEW, NEW])
    cell = DigitalTwin(3.0)
    cell.set_ocv_curve(ocv)
    cell.set_parameters(parameters=tables)
    with pytest.raises(ParameterError, match=r"[Tt]emperature"):
        cell.recalibrate(data, record(ocv, NEW, seed=2), **arguments)


# ------------------------------------------------------------------ prediction
@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
@pytest.mark.parametrize("parameters", [NEW, FULL, TABLES])
def test_prediction_without_uncertainty_equals_the_simulator(parameters, interpolation, ocv):
    time = np.concatenate(([0.0], np.cumsum(np.tile([0.5, 2.0, 7.0, 20.0], 12))))
    current = 3.0 * np.sin(time / 31.0) + 1.0
    current[0] = 0.0
    ekf = ExtendedKalmanFilter(parameters, ocv, current_interpolation=interpolation)
    ekf.reset(
        0.8,
        0.0,
        polarization_std_v=0.0,
        hysteresis_std=0.0,
        diffusion_std=0.0,
    )
    ekf.step(0.0, 0.0, np.nan, 25.0)
    prediction = predict_ahead(
        ekf, time, current, temperature_c=25.0, n_samples=3, voltage_error_std_v=0.0
    )
    simulation = TheveninModel(parameters, ocv, current_interpolation=interpolation).simulate(
        time, current, 0.8, temperature_c=25.0
    )
    for quantile in prediction.voltage_v:
        np.testing.assert_allclose(quantile, simulation.terminal_voltage_v, rtol=0, atol=1e-10)
    np.testing.assert_allclose(prediction.soc[1], simulation.soc, rtol=0, atol=1e-12)


def ready_filter(ocv, soc_std=0.02, noise=None):
    ekf = ExtendedKalmanFilter(NEW, ocv, noise or EKFNoise(voltage_std_v=0.01))
    ekf.reset(0.8, soc_std)
    ekf.step(10.0, 0.0, np.nan)
    return ekf


def test_prediction_bands_widen_and_are_reproducible(ocv):
    ekf = ready_filter(ocv)
    before = ekf.state
    time = np.arange(10.0, 1811.0, 10.0)
    current = np.full(time.size, 3.0)
    kwargs = {"capacity_scale_std": 0.05, "resistance_scale_std": 0.1}
    first = predict_ahead(ekf, time, current, **kwargs)
    second = predict_ahead(ekf, time, current, **kwargs)
    np.testing.assert_array_equal(first.voltage_v, second.voltage_v)
    assert np.all(np.diff(first.voltage_v, axis=0) > 0)
    width = first.soc[2] - first.soc[0]
    assert width[-1] > width[0]
    np.testing.assert_array_equal(ekf.state.mean, before.mean)  # filter untouched
    assert list(first.to_frame().columns)[:3] == ["time_s", "voltage_v_q5", "soc_q5"]


def test_prediction_interval_covers_data_drawn_from_the_same_model(ocv):
    sigma = 0.01
    ekf = ready_filter(ocv, soc_std=0.0, noise=EKFNoise(voltage_std_v=sigma))
    time = np.arange(10.0, 2011.0, 1.0)
    current = np.full(time.size, 2.0)
    prediction = predict_ahead(ekf, time, current, n_samples=2000)
    truth = TheveninModel(NEW, ocv).simulate(time, current, 0.8).terminal_voltage_v
    measured = truth + np.random.default_rng(5).normal(0.0, sigma, time.size)
    inside = (measured >= prediction.voltage_v[0]) & (measured <= prediction.voltage_v[2])
    assert inside[1:].mean() == pytest.approx(0.9, abs=0.03)


def test_cutoff_time_distribution(ocv):
    ekf = ready_filter(ocv, soc_std=0.0)
    time = np.arange(10.0, 3611.0, 10.0)
    current = np.full(time.size, 3.0)
    exact = predict_ahead(
        ekf, time, current, n_samples=5, voltage_error_std_v=0.0, cutoff_voltage_v=3.6
    )
    simulated = TheveninModel(NEW, ocv).simulate(time, current, 0.8, on_limit="ignore")
    expected = time[np.argmax(simulated.terminal_voltage_v <= 3.6)]
    np.testing.assert_array_equal(exact.cutoff_time_quantiles(), [expected] * 3)
    assert exact.fraction_reaching_cutoff() == 1.0
    never = predict_ahead(ekf, time[:3], current[:3], cutoff_voltage_v=1.0)
    assert never.fraction_reaching_cutoff() == 0.0
    assert np.all(np.isinf(never.cutoff_time_quantiles()))
    with pytest.raises(ParameterError):
        predict_ahead(ekf, time, current).cutoff_time_quantiles()


def test_leaving_the_ocv_domain_is_reported_as_undefined(ocv):
    ekf = ready_filter(ocv, soc_std=0.0)
    time = np.arange(10.0, 7211.0, 60.0)
    result = predict_ahead(ekf, time, np.full(time.size, 3.0), voltage_error_std_v=0.0)
    assert result.n_undefined > 0
    assert np.isnan(result.voltage_v[:, -1]).all()
    assert np.isfinite(result.voltage_v[:, 0]).all()


def test_prediction_validation(ocv):
    fresh = ExtendedKalmanFilter(NEW, ocv)
    fresh.reset(0.5, 0.1)
    with pytest.raises(ParameterError, match="at least one sample"):
        predict_ahead(fresh, [0.0], [0.0])
    ekf = ready_filter(ocv)
    for arguments, kwargs in (
        (([0.0, 1.0], [0.0, 0.0]), {}),
        (([10.0], [0.0]), {"n_samples": 0}),
        (([10.0], [0.0]), {"capacity_scale_std": -1.0}),
        (([10.0], [0.0]), {"quantiles": (0.0,)}),
    ):
        with pytest.raises(ParameterError):
            predict_ahead(ekf, *arguments, **kwargs)
    thermal = ExtendedKalmanFilter(FULL, ocv)
    thermal.reset(0.5, 0.1)
    thermal.step(0.0, 0.0, 3.7, 25.0)
    with pytest.raises(ParameterError, match="temperature"):
        predict_ahead(thermal, [0.0], [0.0])


# ------------------------------------------------------------------ review findings
def recalibrate(cell, aged, **kwargs):
    return cell.recalibrate(
        record(cell.ocv_curve, aged, seed=11),
        record(cell.ocv_curve, aged, seed=12),
        initial_soc=0.9,
        validation_initial_soc=0.9,
        **kwargs,
    )


def test_resistance_history_belongs_to_the_model_it_was_measured_against(tmp_path, ocv):
    aged = NEW.with_values(r0_ohm=0.030)
    cell = cell_with(ocv)
    first, _ = update(cell, record(ocv, aged, seed=1))
    cell.history.set_baseline(resistance_factor=1.0)
    assert cell.history.baseline_model_hash == first.model_hash == cell.parameter_hash
    recalibrate(cell, aged)
    assert cell.parameter_hash != first.model_hash

    # the new model already contains the higher R0: the old factor must not be reused
    with pytest.warns(CellTwinWarning, match="baseline"):
        second, result = update(cell, record(ocv, aged, seed=2))
    assert result.resistance_scale[0] == 1.0
    assert second.resistance_factor == pytest.approx(1.0, abs=0.03)
    ratio = cell.history.to_frame().resistance_ratio
    assert ratio.iloc[0] == pytest.approx(first.resistance_factor)
    assert np.isnan(ratio.iloc[1])
    path = cell.history.save(tmp_path / "history.json")
    assert CellHistory.load(path) == cell.history

    cell.rollback()
    third, result = update(cell, record(ocv, aged, seed=3))
    assert result.resistance_scale[0] == pytest.approx(first.resistance_factor)
    assert third.model_hash == first.model_hash


def test_resistance_baseline_needs_a_model(ocv):
    with pytest.raises(ParameterError, match="model_hash"):
        CellHistory().set_baseline(resistance_factor=1.0)
    history = CellHistory()
    history.set_baseline(resistance_factor=0.9, model_hash="abc")
    assert history.baseline_model_hash == "abc"
    assert cell_with(ocv).parameter_hash == cell_with(ocv).parameter_hash


def test_rollback_restores_the_earlier_fit(ocv):
    cell = cell_with(ocv)
    cell.fit(record(ocv, NEW, seed=5), parameters=("R0",), initial_soc=0.9)
    earlier = cell.fit_result
    report = recalibrate(cell, NEW.with_values(r0_ohm=0.030))
    assert cell.fit_result is report.fit
    cell.rollback()
    assert cell.fit_result is earlier


@pytest.mark.parametrize("tabulated", [False, True])
def test_recalibration_leaves_other_parameters_alone(tabulated, ocv):
    start = TABLES if tabulated else FULL

    def simulated(r0_scale, seed):
        segments = profile(3.0, seed)
        durations = np.array([d for d, _ in segments])
        time = np.arange(0.0, durations.sum())
        current = np.array([i for _, i in segments])[
            np.searchsorted(np.cumsum(durations), time, side="right")
        ]
        truth = start.with_values(r0_ohm=np.asarray(start.r0_ohm) * r0_scale)
        solved = TheveninModel(truth, ocv).simulate(time, current, 0.9, temperature_c=25.0)
        return CyclingData.from_arrays(
            time, current, solved.terminal_voltage_v, temperature_c=np.full(time.size, 25.0)
        )

    cell = cell_with(ocv, start)
    report = cell.recalibrate(
        simulated(1.5, 1), simulated(1.5, 2), initial_soc=0.9, validation_initial_soc=0.9
    )
    assert report.adopted
    for name, value in start.to_dict().items():
        if name != "r0_ohm":
            np.testing.assert_allclose(cell.parameters.to_dict()[name], value, err_msg=name)


def test_bounded_capacity_estimate_is_not_recorded(ocv):
    cell = cell_with(ocv)
    cell.history.capacity_segments = [CapacitySegment(0.0, 1.0, 100.0, 0.5, 0.01, 0.01)]
    time = np.arange(0.0, 100.0)
    data = CyclingData.from_arrays(time, np.ones(time.size), np.full(time.size, 3.8))
    entry, _ = update(cell, data)
    assert entry.capacity_ah is None
    assert entry.capacity_std_ah is None


def test_forgetting_lets_the_history_follow_a_fading_capacity(ocv):
    estimates = {}
    for forgetting in (1.0, 0.1):
        cell = cell_with(ocv)
        update(cell, record(ocv, NEW, seed=1), capacity_forgetting=forgetting)
        faded = NEW.with_values(capacity_ah=2.4)
        entry, _ = update(cell, record(ocv, faded, seed=2), capacity_forgetting=forgetting)
        estimates[forgetting] = entry.capacity_ah
    assert abs(estimates[0.1] - 2.4) < 0.5 * abs(estimates[1.0] - 2.4)


def test_restored_filter_starts_the_estimator_at_the_baseline(ocv):
    ekf = ready_filter(ocv)
    tracker = ParameterTracker(ekf, resistance=ResistanceEstimator(), resistance_baseline=0.8)
    assert tracker.resistance.scale == pytest.approx(0.8)


def test_temperature_dependent_parameters_can_be_updated(ocv):
    cell = cell_with(ocv, TemperatureDependentParameters([0.0, 40.0], [NEW, NEW]))
    time = np.arange(0.0, 100.0)
    data = CyclingData.from_arrays(
        time, np.ones(time.size), np.full(time.size, 3.8), temperature_c=np.full(time.size, 20.0)
    )
    entry, _ = update(cell, data)
    assert entry.mean_temperature_c == 20.0


def test_running_out_of_charge_ends_the_discharge(ocv):
    """A voltage cut-off below anything reachable: the model range ends first."""
    ekf = ready_filter(ocv, soc_std=0.0)
    time = np.arange(10.0, 7211.0, 10.0)
    result = predict_ahead(
        ekf, time, np.full(time.size, 3.0), voltage_error_std_v=0.0, cutoff_voltage_v=1.0
    )
    assert result.fraction_reaching_cutoff() == 1.0
    empty = 10.0 + (0.8 - ocv.soc_min) * 3600.0  # 3 A from a 3 Ah cell
    np.testing.assert_allclose(result.cutoff_time_quantiles(), empty, atol=10.0)
