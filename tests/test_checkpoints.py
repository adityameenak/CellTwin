"""Restarted streaming estimation must agree with an uninterrupted recursion."""

import json
import subprocess
import sys

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    EKFNoise,
    ExtendedKalmanFilter,
    OCVCurve,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.exceptions import ModelFormatError, ParameterError

BASE = TheveninParameters(0.015, 0.01, 2000.0, 3.0)
FULL = TheveninParameters(
    0.015,
    0.01,
    2000.0,
    3.0,
    r2_ohm=0.008,
    c2_farad=5000.0,
    hysteresis_v=0.01,
    hysteresis_rate=30.0,
    exchange_current_a=2.0,
    limiting_current_a=20.0,
    diffusion_time_s=4.0,
)
TABLE = SOCDependentParameters.from_constant(FULL, [0, 0.5, 1]).with_values(
    r0_ohm=[0.025, 0.018, 0.015], r1_ohm=[0.018, 0.012, 0.01]
)
MODELS = [
    BASE,
    FULL,
    TABLE,
    TemperatureDependentParameters([0, 40], [FULL.with_values(capacity_ah=2.5), FULL]),
    TemperatureDependentParameters([0, 40], [TABLE.with_values(capacity_ah=2.5), TABLE]),
]
OCV = OCVCurve([0, 0.3, 0.7, 1], [3.0, 3.5, 3.8, 4.2])
NOISE = EKFNoise(voltage_std_v=0.008, voltage_correlation_time_s=35.0, current_std_a=0.02)


def initialized(parameters=BASE, interpolation="zoh", bias=False):
    ekf = ExtendedKalmanFilter(
        parameters, OCV, NOISE, current_interpolation=interpolation, current_bias=bias
    )
    ekf.reset(0.65, 0.1, initial_hysteresis=0.4)
    return ekf


def record(parameters, interpolation="zoh"):
    time = np.array([0, 0.2, 1.5, 4, 8, 17, 30, 90, 150, 250], dtype=float)
    current = np.array([0, 3, -1, 2, 0, -2, 1, 4, -3, 0], dtype=float)
    temperature = np.linspace(5, 35, len(time))
    voltage = (
        TheveninModel(parameters, OCV, current_interpolation=interpolation)
        .simulate(time, current, 0.7, initial_hysteresis=0.4, temperature_c=temperature)
        .terminal_voltage_v.copy()
    )
    voltage[2:6] = np.nan  # includes checkpoints during a long gap in voltage updates
    return list(zip(time, current + 0.05, voltage, temperature, strict=True))


@pytest.mark.parametrize("parameters", MODELS)
@pytest.mark.parametrize("interpolation", ["zoh", "linear"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("split", [0, 1, 4, 7])
def test_restart_preserves_every_remaining_state_and_covariance(
    tmp_path, parameters, interpolation, bias, split
):
    samples = record(parameters, interpolation)
    uninterrupted = initialized(parameters, interpolation, bias)
    interrupted = initialized(parameters, interpolation, bias)
    for sample in samples[:split]:
        uninterrupted.step(*sample)
        interrupted.step(*sample)
    restored = ExtendedKalmanFilter.load_checkpoint(
        interrupted.save_checkpoint(tmp_path / "checkpoint.json")
    )
    np.testing.assert_array_equal(restored.state.mean, uninterrupted.state.mean)
    np.testing.assert_array_equal(restored.state.covariance, uninterrupted.state.covariance)
    assert restored.noise == uninterrupted.noise
    assert restored._last_update == uninterrupted._last_update
    assert restored._capacity == uninterrupted._capacity
    for sample in samples[split:]:
        expected = uninterrupted.step(*sample)
        actual = restored.step(*sample)
        np.testing.assert_array_equal(actual.mean, expected.mean)
        np.testing.assert_array_equal(actual.covariance, expected.covariance)
        assert actual.time_s == expected.time_s


def test_checkpoint_survives_fresh_python_process(tmp_path):
    ekf = initialized(MODELS[-1], "linear", True)
    samples = record(MODELS[-1], "linear")
    for sample in samples[:4]:
        ekf.step(*sample)
    source = ekf.save_checkpoint(tmp_path / "before.json")
    # Use null for missing voltage in the test's input file, not nonstandard JSON NaN.
    remaining = [[float(x) if np.isfinite(x) else None for x in s] for s in samples[4:]]
    data_path = tmp_path / "remaining.json"
    data_path.write_text(json.dumps(remaining))
    target = tmp_path / "after.json"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from celltwin import ExtendedKalmanFilter; "
            "e=ExtendedKalmanFilter.load_checkpoint(sys.argv[1]); "
            "samples=json.load(open(sys.argv[2])); "
            "[e.step(t,i,float('nan') if v is None else v,temp) for t,i,v,temp in samples]; "
            "e.save_checkpoint(sys.argv[3])",
            str(source),
            str(data_path),
            str(target),
        ],
        cwd=tmp_path,
        check=True,
    )
    for sample in samples[4:]:
        ekf.step(*sample)
    restored = ExtendedKalmanFilter.load_checkpoint(target)
    np.testing.assert_array_equal(restored.state.mean, ekf.state.mean)
    np.testing.assert_array_equal(restored.state.covariance, ekf.state.covariance)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(schema_version=True),
        lambda d: d.update(schema_version=1.0),
        lambda d: d.update(format="celltwin.model"),
        lambda d: d.update(current_sign_convention="charge_positive"),
        lambda d: d.update(extra=0),
        lambda d: d["noise"].update(voltage_std_v=0),
        lambda d: d["noise"].update(soc_rate=-1),
        lambda d: d["noise"].update(current_bias_rate="0.1"),
        lambda d: d["state"].update(names=["vp1", "soc"]),
        lambda d: d["state"].update(mean=[0.6]),
        lambda d: d["state"].update(mean=[0.6, float("nan")]),
        lambda d: d["state"].update(mean=["0.6", 0]),
        lambda d: d["state"].update(covariance=[[0.1, 0], [0]]),
        lambda d: d["state"].update(covariance=[[0.1, 0.01], [0, 0.1]]),
        lambda d: d["state"].update(covariance=[[0.1, 0.2], [0.2, 0.1]]),
        lambda d: d["state"].update(covariance=[[-0.1, 0], [0, 0.1]]),
        lambda d: d["state"].update(time_s=float("inf")),
        lambda d: d["state"].update(time_s=None),
        lambda d: d["state"].update(current_a=None),
        lambda d: d["state"].update(temperature_c=25),
        lambda d: d["state"].update(capacity_ah=2.0),
        lambda d: d["state"].update(last_voltage_update_s=1000),
        lambda d: d["model"].update(current_interpolation="nearest"),
        lambda d: d["model"]["parameters"]["values"].update(r0_ohm=-1),
    ],
)
def test_corrupt_checkpoint_is_rejected(tmp_path, mutation):
    ekf = initialized()
    ekf.step(0.0, 1.0, 3.7)
    path = ekf.save_checkpoint(tmp_path / "checkpoint.json")
    document = json.loads(path.read_text())
    mutation(document)
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):
        ExtendedKalmanFilter.load_checkpoint(path)


def test_prior_and_missing_measurements(tmp_path):
    ekf = initialized()
    ekf.reset(0.7, 0, polarization_std_v=0)
    path = ekf.save_checkpoint(tmp_path / "checkpoint.json")
    restored = ExtendedKalmanFilter.load_checkpoint(path)
    np.testing.assert_array_equal(restored.state.covariance, np.zeros((2, 2)))
    restored.step(5, 1, np.nan)
    restored.save_checkpoint(path, overwrite=True)
    restored = ExtendedKalmanFilter.load_checkpoint(path)
    assert restored._last_update is None
    restored.step(10, 1, np.nan)
    with pytest.raises(ParameterError, match="increasing"):
        restored.step(10, 1, 3.7)


def test_outside_domain_state_is_preserved_not_clipped(tmp_path):
    ekf = initialized(FULL)
    ekf.step(0, 1000, np.nan, 25)
    ekf.step(60, 1000, np.nan, 25)
    assert ekf.state.soc < 0
    assert ekf.state.mean[ekf.state_names.index("x_d")] > 1
    restored = ExtendedKalmanFilter.load_checkpoint(ekf.save_checkpoint(tmp_path / "state.json"))
    np.testing.assert_array_equal(restored.state.mean, ekf.state.mean)


def test_model_snapshots_and_checkpoints_are_distinct(tmp_path):
    ekf = initialized()
    path = ekf.save_checkpoint(tmp_path / "state.json")
    with pytest.raises(ModelFormatError):
        DigitalTwin.load(path)
    cell = DigitalTwin(3)
    cell.set_ocv_curve(OCV)
    cell.set_parameters(parameters=BASE)
    path = cell.save(tmp_path / "model.json")
    with pytest.raises(ModelFormatError):
        ExtendedKalmanFilter.load_checkpoint(path)


def test_protected_overwrite_and_uninitialized_filter(tmp_path, monkeypatch):
    ekf = ExtendedKalmanFilter(BASE, OCV)
    path = tmp_path / "state.json"
    with pytest.raises(ParameterError, match="reset"):
        ekf.save_checkpoint(path)
    assert not path.exists()
    ekf.reset(0.7, 0.1)
    ekf.save_checkpoint(path)
    previous = path.read_bytes()
    with pytest.raises(FileExistsError):
        ekf.save_checkpoint(path)

    def fail_replace(*args):
        raise OSError("publication failure")

    monkeypatch.setattr("celltwin.core.persistence.os.replace", fail_replace)
    with pytest.raises(OSError, match="publication failure"):
        ekf.save_checkpoint(path, overwrite=True)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
