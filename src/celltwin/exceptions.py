"""Exception and warning classes used throughout CellTwin.

Warnings are used for conditions that do not invalidate a computation but that a
scientist must know about (questionable data, weakly identifiable parameters,
operating-limit excursions). Errors are raised when a result would be undefined or
physically meaningless.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from celltwin.data.validation import ValidationReport


class CellTwinError(Exception):
    """Base class for all CellTwin errors."""


class DataValidationError(CellTwinError, ValueError):
    """Raised when experimental data fail validation and cannot be used as-is.

    Parameters
    ----------
    message
        Human-readable description of the problem.
    report
        The full validation report, when one is available.
    """

    def __init__(self, message: str, report: ValidationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


class ParameterError(CellTwinError, ValueError):
    """Raised for invalid, non-physical, or inconsistent model parameters."""


class ModelFormatError(CellTwinError, ValueError):
    """Raised for malformed or unsupported saved model documents."""


class OperatingLimitError(CellTwinError, RuntimeError):
    """Raised when a simulation violates operating limits and ``on_limit='raise'``."""


class ModelNotCalibratedError(CellTwinError, RuntimeError):
    """Raised when an operation requires model parameters that have not been set."""


class CellTwinWarning(UserWarning):
    """Base class for all CellTwin warnings."""


class DataQualityWarning(CellTwinWarning):
    """Issued when data contain issues that do not prevent loading."""


class IdentifiabilityWarning(CellTwinWarning):
    """Issued when estimated parameters are weakly or not identifiable from the data."""


class OperatingLimitWarning(CellTwinWarning):
    """Issued when a simulated trajectory leaves its voltage or SOC operating window."""


class OptionalDependencyError(CellTwinError, ImportError):
    """Raised when a feature needs an optional package that is not installed."""
