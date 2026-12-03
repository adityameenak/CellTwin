"""Parameter estimation and model-error metrics."""

from celltwin.estimation.capacity import CapacityEstimate, CapacityEstimator, CapacitySegment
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

__all__ = [
    "DEFAULT_BOUNDS",
    "FITTABLE_PARAMETERS",
    "SCALAR_SYMBOLS",
    "SOC_DEPENDENT_SYMBOLS",
    "ArrheniusFit",
    "ArrheniusModelFit",
    "CalibrationRecord",
    "CapacityEstimate",
    "CapacityEstimator",
    "CapacitySegment",
    "EKFNoise",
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
    "TrackedSample",
    "breakpoint_name",
    "compute_error_metrics",
    "fit_arrhenius",
    "fit_thevenin",
    "fit_thevenin_arrhenius",
    "fit_thevenin_soc_dependent",
    "predict_ahead",
    "pseudo_ocv_from_low_rate_test",
    "soc_from_rest_voltage",
    "voltage_error_statistics",
]
