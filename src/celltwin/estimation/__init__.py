"""Parameter estimation and model-error metrics."""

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
from celltwin.estimation.soc_dependent_fitting import (
    SCALAR_SYMBOLS,
    SOC_DEPENDENT_SYMBOLS,
    breakpoint_name,
    fit_thevenin_soc_dependent,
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
    "ErrorMetrics",
    "FitResult",
    "IdentifiabilityDiagnostics",
    "ParameterEstimate",
    "PseudoOCVResult",
    "breakpoint_name",
    "compute_error_metrics",
    "fit_arrhenius",
    "fit_thevenin",
    "fit_thevenin_arrhenius",
    "fit_thevenin_soc_dependent",
    "pseudo_ocv_from_low_rate_test",
    "soc_from_rest_voltage",
]
