"""Parameter estimation and model-error metrics."""

from celltwin.estimation.ageing_fitting import (
    AGEING_SYMBOLS,
    AgeingFitResult,
    AgeingForecast,
    AgeingRecord,
    fit_ageing,
    forecast_ageing,
)
from celltwin.estimation.capacity import CapacityEstimate, CapacityEstimator, CapacitySegment
from celltwin.estimation.electrochemical_fitting import (
    ElectrochemicalFitResult,
    WindowFitResult,
    fit_electrochemical,
    fit_stoichiometry_window,
)
from celltwin.estimation.metrics import ErrorMetrics, compute_error_metrics
from celltwin.estimation.ocv_extraction import PseudoOCVResult, pseudo_ocv_from_low_rate_test
from celltwin.estimation.parameter_fitting import (
    DEFAULT_BOUNDS,
    FITTABLE_PARAMETERS,
    FitResult,
    IdentifiabilityDiagnostics,
    ParameterEstimate,
    fit_thevenin,
    soc_from_rest_voltage,
)
from celltwin.estimation.parameter_tracking import (
    ParameterTracker,
    ParameterTrackingResult,
    TrackedSample,
)
from celltwin.estimation.prediction import PredictionResult, predict_ahead
from celltwin.estimation.resistance import ResistanceEstimator
from celltwin.estimation.soc_dependent_fitting import (
    SCALAR_SYMBOLS,
    SOC_DEPENDENT_SYMBOLS,
    breakpoint_name,
    fit_thevenin_soc_dependent,
)
from celltwin.estimation.state_estimation import (
    EKFNoise,
    ExtendedKalmanFilter,
    StateEstimate,
    StateEstimationResult,
    voltage_error_statistics,
)
from celltwin.estimation.temperature import (
    ArrheniusFit,
    ArrheniusModelFit,
    CalibrationRecord,
    fit_arrhenius,
    fit_thevenin_arrhenius,
)
from celltwin.estimation.thermal_fitting import ThermalFitResult, fit_thermal, measured_heat_w

__all__ = [
    "AGEING_SYMBOLS",
    "DEFAULT_BOUNDS",
    "FITTABLE_PARAMETERS",
    "SCALAR_SYMBOLS",
    "SOC_DEPENDENT_SYMBOLS",
    "AgeingFitResult",
    "AgeingForecast",
    "AgeingRecord",
    "ArrheniusFit",
    "ArrheniusModelFit",
    "CalibrationRecord",
    "CapacityEstimate",
    "CapacityEstimator",
    "CapacitySegment",
    "EKFNoise",
    "ElectrochemicalFitResult",
    "ErrorMetrics",
    "ExtendedKalmanFilter",
    "FitResult",
    "IdentifiabilityDiagnostics",
    "ParameterEstimate",
    "ParameterTracker",
    "ParameterTrackingResult",
    "PredictionResult",
    "PseudoOCVResult",
    "ResistanceEstimator",
    "StateEstimate",
    "StateEstimationResult",
    "ThermalFitResult",
    "TrackedSample",
    "WindowFitResult",
    "breakpoint_name",
    "compute_error_metrics",
    "fit_ageing",
    "fit_arrhenius",
    "fit_electrochemical",
    "fit_stoichiometry_window",
    "fit_thermal",
    "fit_thevenin",
    "fit_thevenin_arrhenius",
    "fit_thevenin_soc_dependent",
    "forecast_ageing",
    "measured_heat_w",
    "predict_ahead",
    "pseudo_ocv_from_low_rate_test",
    "soc_from_rest_voltage",
    "voltage_error_statistics",
]
