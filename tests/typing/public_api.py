"""Static consumer checks, run by mypy (not pytest)."""

from pathlib import Path
from typing import assert_type

from celltwin import (
    DigitalTwin,
    ExtendedKalmanFilter,
    ParameterTracker,
    SimulationResult,
    StateEstimationResult,
)
from celltwin.estimation.parameter_fitting import FitResult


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
