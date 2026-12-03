"""Static consumer checks, run by mypy (not pytest)."""

from pathlib import Path
from typing import assert_type

from celltwin import (
    CellHistory,
    DigitalTwin,
    ExtendedKalmanFilter,
    HistoryRecord,
    ParameterTracker,
    PredictionResult,
    RecalibrationReport,
    SimulationResult,
    StateEstimationResult,
    predict_ahead,
)
from celltwin.estimation.parameter_fitting import FitResult
from celltwin.estimation.parameter_tracking import ParameterTrackingResult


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
