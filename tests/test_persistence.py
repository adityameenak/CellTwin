"""Model snapshots preserve predictions, scientific metadata and validation behavior."""

import json

import numpy as np
import pytest

from celltwin import (
    DigitalTwin,
    EKFNoise,
    OCVCurve,
    OperatingLimits,
    SOCDependentParameters,
    TemperatureDependentParameters,
    TheveninParameters,
)
from celltwin.exceptions import CellTwinWarning, ModelFormatError, ModelNotCalibratedError

BASE = TheveninParameters(0.015, 0.01, 2000.0, 3.0)
FULL = TheveninParameters(
    0.015,
    0.01,
    2000.0,
    3.0,
    r2_ohm=0.02,
    c2_farad=5000.0,
    hysteresis_v=0.01,
    hysteresis_rate=30.0,
    exchange_current_a=2.0,
    limiting_current_a=20.0,
    diffusion_time_s=4.0,
)
SOC = SOCDependentParameters.from_constant(FULL, [0.0, 0.4, 1.0]).with_values(
    r0_ohm=[0.025, 0.018, 0.015],
)
MODELS = [
    BASE,
    FULL,
    SOC,
    TemperatureDependentParameters([0.0, 40.0], [FULL.with_values(r0_ohm=0.04), FULL]),
    TemperatureDependentParameters([0.0, 40.0], [SOC.with_values(r0_ohm=[0.05] * 3), SOC]),
]


def make_cell(parameters=BASE, interpolation="pchip", current="zoh"):
    cell = DigitalTwin(
        3.0,
        "NMC",
        name="synthetic",
        current_interpolation=current,
        rest_threshold_a=0.002,
        limits=OperatingLimits(voltage_min_v=2.5, voltage_max_v=4.5),
    )
    cell.set_ocv_curve(
        OCVCurve(
            [0.0, 0.3, 0.7, 1.0],
            [3.0, 3.5, 3.8, 4.2],
            interpolation=interpolation,
            name="Synthetic OCV",
        )
    )
    cell.set_parameters(parameters=parameters)
    return cell


@pytest.mark.parametrize("parameters", MODELS)
@pytest.mark.parametrize("ocv_interpolation", ["pchip", "linear"])
@pytest.mark.parametrize("current_interpolation", ["zoh", "linear"])
def test_round_trip_preserves_prediction(
    tmp_path, parameters, ocv_interpolation, current_interpolation
):
    cell = make_cell(parameters, ocv_interpolation, current_interpolation)
    path = cell.save(tmp_path / "model.json")
    restored = DigitalTwin.load(path)
    assert restored.name == cell.name
    assert restored.chemistry == cell.chemistry
    assert restored.nominal_capacity_ah == cell.nominal_capacity_ah
    assert restored.limits == cell.limits
    assert restored.rest_threshold_a == cell.rest_threshold_a
    assert restored.ocv_curve.name == cell.ocv_curve.name
    time = np.array([0.0, 0.3, 2.0, 7.0, 50.0, 300.0])
    current = np.array([0.0, 2.0, -1.0, 0.5, -2.0, 1.0])
    options = {
        "initial_soc": 0.7,
        "initial_hysteresis": 0.4,
        "temperature_c": [2.0, 8.0, 15.0, 20.0, 30.0, 38.0],
    }
    before = cell.simulate(current, time, **options)
    after = restored.simulate(current, time, **options)
    for name in (
        "soc",
        "terminal_voltage_v",
        "rc_voltages_v",
        "hysteresis_state",
        "diffusion_state",
        "charge_transfer_overpotential_v",
    ):
        expected = getattr(before, name)
        if expected is not None:
            np.testing.assert_array_equal(getattr(after, name), expected)
    # A restored model can create a new estimator with identical behavior.
    args = (time, current, before.terminal_voltage_v, 0.65, 0.1)
    before_filter = cell.state_estimator(EKFNoise(), current_bias=True).run(
        *args, temperature_c=options["temperature_c"]
    )
    after_filter = restored.state_estimator(EKFNoise(), current_bias=True).run(
        *args, temperature_c=options["temperature_c"]
    )
    np.testing.assert_array_equal(after_filter.states, before_filter.states)


def test_calibration_provenance_survives(tmp_path, hppc_noisy, reference_ocv):
    cell = DigitalTwin(3.0)
    cell.set_ocv_curve(reference_ocv)
    cell.fit(hppc_noisy, initial_soc=1.0)
    restored = DigitalTwin.load(cell.save(tmp_path / "calibrated.json"))
    assert restored.data is None
    assert restored.fit_result is None
    assert not restored.calibration_history
    assert not restored.evaluations
    assert not restored.state_estimates
    with pytest.warns(CellTwinWarning, match="identical"):
        result = restored.evaluate(hppc_noisy, initial_soc=1.0)
    assert result.uses_calibration_data
    assert restored._calibration_temperature_c == cell._calibration_temperature_c


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(schema_version=True),
        lambda d: d.update(schema_version=1.0),
        lambda d: d.update(format="pickle"),
        lambda d: d.update(current_sign_convention="charge_positive"),
        lambda d: d.update(unknown_field=1),
        lambda d: d["cell"].update(nominal_capacity_ah=-1),
        lambda d: d["cell"].update(name=42),
        lambda d: d["settings"].update(current_interpolation="nearest"),
        lambda d: d["settings"].update(rest_threshold_a=-1),
        lambda d: d["ocv"].update(soc=[0, 0, 1]),
        lambda d: d["ocv"].update(voltage_v=[3, 4]),
        lambda d: d["ocv"].update(voltage_v=["3", "3.5", "3.8", "4.2"]),
        lambda d: d["parameters"].update(kind="unknown"),
        lambda d: d["parameters"]["values"].update(r0_ohm=0),
        lambda d: d["parameters"]["values"].update(r0_ohm="0.015"),
        lambda d: d["parameters"]["values"].update(r0_ohm=float("nan")),
        lambda d: d["parameters"]["values"].update(r1_ohm=float("inf")),
        lambda d: d["parameters"]["values"].update(r2_ohm=0.01),
        lambda d: d["parameters"]["values"].pop("capacity_ah"),
    ],
)
def test_invalid_document_rejected(tmp_path, mutation):
    path = make_cell().save(tmp_path / "model.json")
    document = json.loads(path.read_text())
    mutation(document)
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):
        DigitalTwin.load(path)


@pytest.mark.parametrize("text", ["[]", "null", "{", '{"format":1,"format":2}', '"bad"'])
def test_invalid_json_or_structure(tmp_path, text):
    path = tmp_path / "model.json"
    path.write_text(text)
    with pytest.raises(ModelFormatError):
        DigitalTwin.load(path)


def test_atomic_save_and_explicit_overwrite(tmp_path, monkeypatch):
    cell = make_cell()
    path = cell.save(tmp_path / "model.json")
    original = path.read_bytes()
    cell.name = "changed"
    with pytest.raises(FileExistsError):
        cell.save(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

    def fail_replace(*args):
        raise OSError("simulated publication failure")

    with monkeypatch.context() as patch:
        patch.setattr("celltwin.core.persistence.os.replace", fail_replace)
        with pytest.raises(OSError, match="publication failure"):
            cell.save(path, overwrite=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    cell.save(path, overwrite=True)
    assert DigitalTwin.load(path).name == "changed"


def test_missing_model_and_file(tmp_path):
    with pytest.raises(ModelNotCalibratedError):
        DigitalTwin(3.0).save(tmp_path / "absent.json")
    assert not (tmp_path / "absent.json").exists()
    with pytest.raises(FileNotFoundError):
        DigitalTwin.load(tmp_path / "absent.json")


def test_save_rejects_invalid_mutated_state_without_clobbering(tmp_path):
    cell = make_cell()
    path = cell.save(tmp_path / "model.json")
    original = path.read_bytes()
    cell.rest_threshold_a = float("nan")
    with pytest.raises(ModelFormatError):
        cell.save(path, overwrite=True)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["parameters"].update(temperatures_c=[40, 0]),
        lambda d: d["parameters"].update(temperatures_c=[0]),
        lambda d: d["parameters"].update(temperatures_c=[-274, 40]),
        lambda d: d["parameters"]["parameter_sets"].pop(),
        lambda d: d["parameters"]["parameter_sets"][0].update(kind="temperature"),
        lambda d: d["parameters"]["parameter_sets"][0]["values"].update(
            r2_ohm=None, c2_farad=None
        ),
        lambda d: d["parameters"]["parameter_sets"][0]["values"].update(
            soc_breakpoints=[0.0, 0.5, 1.0]
        ),
    ],
)
def test_temperature_document_validates_nested_structure(tmp_path, mutation):
    path = make_cell(MODELS[-1]).save(tmp_path / "temperature.json")
    document = json.loads(path.read_text())
    mutation(document)
    path.write_text(json.dumps(document))
    with pytest.raises(ModelFormatError):
        DigitalTwin.load(path)
