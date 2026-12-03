"""CellTwin: calibrated lithium-ion battery models from experimental cycling data.

Current sign convention throughout the package: **positive current = discharge**.

Main entry points
-----------------
* :class:`DigitalTwin` - high-level workflow (load, set OCV, fit, simulate, evaluate).
* :func:`load_csv` / :class:`ColumnMapping` - data import with unit conversion.
* :class:`TheveninModel` / :class:`TheveninParameters` - one- or two-RC ECM.
* :func:`fit_thevenin` - nonlinear least-squares parameter estimation.
* :class:`ExtendedKalmanFilter` - online SOC and state estimation from measurements.
* :class:`ParameterTracker` - online resistance and capacity estimation with the filter.
"""

from celltwin.core.history import CellHistory, HistoryRecord
from celltwin.core.twin import DigitalTwin, EvaluationResult, RecalibrationReport
from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe, load_csv
from celltwin.estimation.capacity import CapacityEstimator
from celltwin.estimation.metrics import ErrorMetrics, compute_error_metrics
from celltwin.estimation.parameter_fitting import FitResult, fit_thevenin
from celltwin.estimation.parameter_tracking import ParameterTracker
from celltwin.estimation.prediction import PredictionResult, predict_ahead
from celltwin.estimation.resistance import ResistanceEstimator
from celltwin.estimation.soc_dependent_fitting import fit_thevenin_soc_dependent
from celltwin.estimation.state_estimation import (
    EKFNoise,
    ExtendedKalmanFilter,
    StateEstimationResult,
)
from celltwin.models.electrical import (
    OperatingLimits,
    SimulationResult,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import TemperatureDependentParameters

__version__ = "0.1.0"

__all__ = [
    "CapacityEstimator",
    "CellHistory",
    "ColumnMapping",
    "CyclingData",
    "DigitalTwin",
    "EKFNoise",
    "ErrorMetrics",
    "EvaluationResult",
    "ExtendedKalmanFilter",
    "FitResult",
    "HistoryRecord",
    "OCVCurve",
    "OperatingLimits",
    "ParameterTracker",
    "PredictionResult",
    "RecalibrationReport",
    "ResistanceEstimator",
    "SOCDependentParameters",
    "SimulationResult",
    "StateEstimationResult",
    "TemperatureDependentParameters",
    "TheveninModel",
    "TheveninParameters",
    "__version__",
    "compute_error_metrics",
    "fit_thevenin",
    "fit_thevenin_soc_dependent",
    "from_dataframe",
    "load_csv",
    "predict_ahead",
]
