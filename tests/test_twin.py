"""End-to-end DigitalTwin workflow on synthetic data."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from celltwin import DigitalTwin
from celltwin.data.synthetic import generate_dynamic_dataset
from celltwin.exceptions import CellTwinWarning, ModelNotCalibratedError, ParameterError


@pytest.fixture
def twin(reference_ocv):
    cell = DigitalTwin(nominal_capacity_ah=3.0, chemistry="NMC", name="synthetic-1")
    cell.set_ocv_curve(reference_ocv)
    return cell


def test_full_workflow_through_csv(tmp_path, twin, hppc_noisy, dynamic_noisy):
    calibration_csv = hppc_noisy.to_csv(tmp_path / "cal.csv", float_format="%.6f")
    validation_csv = dynamic_noisy.to_csv(tmp_path / "val.csv", float_format="%.6f")

    twin.load_data(calibration_csv)
    result = twin.fit(parameters=["R0", "R1", "C1"])
    assert result.initial_soc_source.startswith("OCV lookup")
    assert twin.parameters.r0_ohm == pytest.approx(0.015, rel=0.02)

    evaluation = twin.evaluate(validation_csv)
    assert not evaluation.uses_calibration_data
    # prediction error on independent data approaches the 1 mV measurement noise
    assert 0.8e-3 < evaluation.metrics.rmse_v < 1.5e-3

    figures = twin.plot_results()
    assert len(figures) == 2
    plt.close("all")
    assert "online parameter updating not yet implemented" in twin.summary()


def test_evaluating_on_calibration_data_warns(twin, hppc_noisy):
    twin.load_data(hppc_noisy)
    twin.fit()
    with pytest.warns(CellTwinWarning, match="goodness of fit"):
        evaluation = twin.evaluate(hppc_noisy)
    assert evaluation.uses_calibration_data


def test_temperature_mismatch_warns(twin, hppc_noisy):
    twin.load_data(hppc_noisy)
    twin.fit()
    hot = generate_dynamic_dataset()
    hot.frame["temperature_c"] = 45.0
    with pytest.warns(CellTwinWarning, match="calibration temperature"):
        twin.evaluate(hot)


def test_simulate_with_known_parameters(twin):
    twin.set_parameters(r0_ohm=0.01, r1_ohm=0.01, c1_farad=1000.0)
    time = np.arange(0.0, 100.0)
    result = twin.simulate(current=np.full(100, 3.0), time=time, initial_soc=0.5)
    assert result.soc[-1] == pytest.approx(0.5 - 3.0 * 99.0 / (3600.0 * 3.0))


def test_fit_uses_existing_parameters_for_fixed_values(twin, hppc_noise_free):
    twin.set_parameters(r0_ohm=0.03, r1_ohm=0.010, c1_farad=2000.0)
    result = twin.fit(hppc_noise_free, parameters=["R0"], initial_soc=1.0)
    assert result.parameters.r0_ohm == pytest.approx(0.015, rel=1e-6)
    assert len(twin.calibration_history) == 1


def test_errors_before_calibration(reference_ocv):
    cell = DigitalTwin(nominal_capacity_ah=3.0)
    with pytest.raises(ModelNotCalibratedError, match="OCV"):
        cell.initial_soc_from_rest(generate_dynamic_dataset())
    cell.set_ocv_curve(reference_ocv)
    with pytest.raises(ModelNotCalibratedError, match="load_data"):
        cell.fit()
    with pytest.raises(ModelNotCalibratedError, match="parameters"):
        cell.simulate(current=[0.0, 0.0], time=[0.0, 1.0], initial_soc=0.5)
    with pytest.raises(ModelNotCalibratedError, match="Nothing to plot"):
        cell.plot_results()
    with pytest.raises(NotImplementedError, match="thevenin"):
        cell.fit(generate_dynamic_dataset(), model="spm")
    with pytest.raises(ParameterError):
        DigitalTwin(nominal_capacity_ah=-1.0)


def test_initial_soc_cannot_be_inferred_without_rest(twin, hppc_noisy):
    loaded = hppc_noisy.slice_time(60.0)  # starts with a discharge pulse
    with pytest.raises(ParameterError, match="Cannot infer initial SOC"):
        twin.fit(loaded)


@pytest.mark.parametrize(
    "options",
    [
        {"current_interpolation": "nearest"},
        {"rest_threshold_a": -1.0},
        {"rest_threshold_a": float("nan")},
    ],
)
def test_invalid_workflow_settings(options):
    with pytest.raises(ParameterError):
        DigitalTwin(3.0, **options)


def test_soc_fit_requires_temperature_snapshot(twin, hppc_noise_free):
    from celltwin import TemperatureDependentParameters, TheveninParameters

    parameters = TheveninParameters(0.015, 0.01, 2000.0, 3.0)
    twin.set_parameters(parameters=TemperatureDependentParameters([0, 40], [parameters] * 2))
    with pytest.raises(ParameterError, match="at_temperature"):
        twin.fit(
            hppc_noise_free, model="thevenin_soc", initial_soc=1.0, soc_breakpoints=[0.0, 0.5, 1.0]
        )
