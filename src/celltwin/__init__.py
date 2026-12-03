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
* :class:`ElectroThermalModel` / :func:`fit_thermal` - lumped thermal model.
* :func:`fit_ageing` / :func:`forecast_ageing` - semi-empirical ageing.
* :class:`ElectrochemicalModel` - single-particle models through PyBaMM (optional).
"""

from celltwin.core.history import CellHistory, HistoryRecord
from celltwin.core.twin import DigitalTwin, EvaluationResult, ModelVersion, RecalibrationReport
from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe, load_csv
from celltwin.estimation.ageing_fitting import AgeingRecord, fit_ageing, forecast_ageing
from celltwin.estimation.capacity import CapacityEstimator
from celltwin.estimation.electrochemical_fitting import (
    fit_electrochemical,
    fit_stoichiometry_window,
)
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
from celltwin.estimation.thermal_fitting import fit_thermal, measured_heat_w
from celltwin.models.degradation import (
    AgeingParameters,
    UsageProfile,
    aged_parameters,
    simulate_ageing,
)
from celltwin.models.electrical import (
    OperatingLimits,
    SimulationResult,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.models.electrochemical import (
    ElectrochemicalModel,
    ElectrochemicalParameters,
    StoichiometryWindow,
)
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import TemperatureDependentParameters
from celltwin.models.thermal import (
    ElectroThermalModel,
    ThermalParameters,
    heat_generation_w,
    simulate_temperature,
)

__version__ = "0.2.0"

__all__ = [
    "AgeingParameters",
    "AgeingRecord",
    "CapacityEstimator",
    "CellHistory",
    "ColumnMapping",
    "CyclingData",
    "DigitalTwin",
    "EKFNoise",
    "ElectroThermalModel",
    "ElectrochemicalModel",
    "ElectrochemicalParameters",
    "ErrorMetrics",
    "EvaluationResult",
    "ExtendedKalmanFilter",
    "FitResult",
    "HistoryRecord",
    "ModelVersion",
    "OCVCurve",
    "OperatingLimits",
    "ParameterTracker",
    "PredictionResult",
    "RecalibrationReport",
    "ResistanceEstimator",
    "SOCDependentParameters",
    "SimulationResult",
    "StateEstimationResult",
    "StoichiometryWindow",
    "TemperatureDependentParameters",
    "ThermalParameters",
    "TheveninModel",
    "TheveninParameters",
    "UsageProfile",
    "__version__",
    "aged_parameters",
    "compute_error_metrics",
    "fit_ageing",
    "fit_electrochemical",
    "fit_stoichiometry_window",
    "fit_thermal",
    "fit_thevenin",
    "fit_thevenin_soc_dependent",
    "forecast_ageing",
    "from_dataframe",
    "heat_generation_w",
    "load_csv",
    "measured_heat_w",
    "predict_ahead",
    "simulate_ageing",
    "simulate_temperature",
]
