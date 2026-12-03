"""Static consumer checks, run by mypy (not pytest)."""

from pathlib import Path
from typing import assert_type

from celltwin import (
    AgeingParameters,
    AgeingRecord,
    CellHistory,
    DigitalTwin,
    ElectrochemicalModel,
    ElectroThermalModel,
    ExtendedKalmanFilter,
    HistoryRecord,
    ParameterTracker,
    PredictionResult,
    RecalibrationReport,
    SimulationResult,
    StateEstimationResult,
    ThermalParameters,
    UsageProfile,
    fit_ageing,
    fit_electrochemical,
    fit_stoichiometry_window,
    fit_thermal,
    forecast_ageing,
    predict_ahead,
    simulate_temperature,
)
from celltwin.estimation.ageing_fitting import AgeingFitResult, AgeingForecast
from celltwin.estimation.electrochemical_fitting import ElectrochemicalFitResult, WindowFitResult
from celltwin.estimation.parameter_fitting import FitResult
from celltwin.estimation.parameter_tracking import ParameterTrackingResult
from celltwin.estimation.thermal_fitting import ThermalFitResult
from celltwin.models.electrochemical import ElectrochemicalResult
from celltwin.models.thermal import ElectroThermalResult


def check_api(cell: DigitalTwin, path: Path) -> None:
    """Keep the primary workflow useful to typed client applications."""
    assert_type(cell.save(path), Path)
    assert_type(DigitalTwin.load(path), DigitalTwin)
    assert_type(cell.fit(), FitResult)
    assert_type(cell.simulate([0.0, 1.0], [0.0, 1.0], 0.5), SimulationResult)
    assert_type(cell.state_estimator(), ExtendedKalmanFilter)
    assert_type(cell.estimate_states(path, initial_soc_std=0.1), StateEstimationResult)

    estimator = cell.state_estimator()
    assert_type(estimator.save_checkpoint(path), Path)
    assert_type(ExtendedKalmanFilter.load_checkpoint(path), ExtendedKalmanFilter)
    assert_type(cell.parameter_tracker(), ParameterTracker)
    assert_type(
        cell.update(path, initial_soc=1.0, initial_soc_std=0.01),
        tuple[HistoryRecord, ParameterTrackingResult],
    )
    assert_type(
        cell.recalibrate(path, path, initial_soc=1.0, validation_initial_soc=1.0),
        RecalibrationReport,
    )
    assert_type(CellHistory.load(cell.history.save(path)), CellHistory)
    assert_type(predict_ahead(estimator, [0.0], [0.0]), PredictionResult)


def check_thermal_and_ageing(cell: DigitalTwin, parameters: ThermalParameters) -> None:
    fit = fit_thermal([0.0, 1.0], [0.0, 1.0], [25.0, 25.1], ambient_c=25.0)
    assert_type(fit, ThermalFitResult)
    simulate_temperature([0.0, 1.0], [0.0, 1.0], parameters, ambient_c=25.0)
    coupled = ElectroThermalModel(cell.model, parameters)
    assert_type(
        coupled.simulate([0.0, 1.0], [0.0, 1.0], 0.5, ambient_c=25.0), ElectroThermalResult
    )
    usage = UsageProfile.from_arrays([1.0, 1.0], [2.0, 2.0], 25.0)
    record = AgeingRecord.from_arrays(usage, [0.01, 0.02])
    assert_type(fit_ageing(record, initial=AgeingParameters()), AgeingFitResult)
    assert_type(forecast_ageing(record, usage), AgeingForecast)


def check_persistence(
    thermal: ThermalParameters, ageing: AgeingParameters, model: ElectrochemicalModel, path: Path
) -> None:
    assert_type(thermal.save(path), Path)
    assert_type(ThermalParameters.load(path), ThermalParameters)
    assert_type(ageing.save(path), Path)
    assert_type(AgeingParameters.load(path), AgeingParameters)
    assert_type(model.save(path), Path)
    assert_type(ElectrochemicalModel.load(path), ElectrochemicalModel)


def check_electrochemical(cell: DigitalTwin, model: ElectrochemicalModel) -> None:
    assert_type(model.simulate([0.0, 1.0], [0.0, 1.0], 0.5), ElectrochemicalResult)
    assert cell.ocv_curve is not None
    assert_type(fit_stoichiometry_window(model, cell.ocv_curve), WindowFitResult)
    assert_type(
        fit_electrochemical(model, [0.0, 1.0], [0.0, 1.0], [3.7, 3.6], initial_soc=0.5),
        ElectrochemicalFitResult,
    )
