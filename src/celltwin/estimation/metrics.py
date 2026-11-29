"""Voltage-prediction error metrics."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike

from celltwin.exceptions import DataQualityWarning


@dataclass(frozen=True)
class ErrorMetrics:
    """Summary statistics of voltage residuals ``simulated - measured``.

    Attributes
    ----------
    rmse_v
        Root-mean-square error [V].
    mae_v
        Mean absolute error [V].
    max_abs_error_v
        Largest absolute error [V].
    mean_error_v
        Mean signed error (bias) [V]; positive means the model over-predicts voltage.
    n_samples
        Number of sample pairs used.
    n_excluded
        Number of samples excluded because either value was NaN.
    """

    rmse_v: float
    mae_v: float
    max_abs_error_v: float
    mean_error_v: float
    n_samples: int
    n_excluded: int = 0

    def to_dict(self) -> dict[str, float]:
        """Metrics as a dictionary."""
        return asdict(self)

    def __str__(self) -> str:
        text = (
            f"RMSE {1e3 * self.rmse_v:.3f} mV | MAE {1e3 * self.mae_v:.3f} mV | "
            f"max |error| {1e3 * self.max_abs_error_v:.3f} mV | "
            f"bias {1e3 * self.mean_error_v:+.3f} mV | n = {self.n_samples}"
        )
        if self.n_excluded:
            text += f" ({self.n_excluded} excluded)"
        return text


def compute_error_metrics(measured_v: ArrayLike, simulated_v: ArrayLike) -> ErrorMetrics:
    """Compute RMSE, MAE, maximum absolute error and bias.

    Sample pairs in which either value is NaN are excluded, counted, and reported with a
    :class:`~celltwin.exceptions.DataQualityWarning`.

    Parameters
    ----------
    measured_v, simulated_v
        Measured and simulated terminal voltage [V], same length.

    Returns
    -------
    ErrorMetrics
    """
    measured = np.asarray(measured_v, dtype=float)
    simulated = np.asarray(simulated_v, dtype=float)
    if measured.shape != simulated.shape:
        raise ValueError("measured_v and simulated_v must have the same shape.")
    valid = np.isfinite(measured) & np.isfinite(simulated)
    n_excluded = int(valid.size - valid.sum())
    if not valid.any():
        raise ValueError("No sample pairs with finite measured and simulated voltage.")
    if n_excluded:
        warnings.warn(
            f"{n_excluded} sample(s) with missing measured or undefined simulated voltage "
            "were excluded from the error metrics.",
            DataQualityWarning,
            stacklevel=2,
        )
    error = simulated[valid] - measured[valid]
    return ErrorMetrics(
        rmse_v=float(np.sqrt(np.mean(error**2))),
        mae_v=float(np.mean(np.abs(error))),
        max_abs_error_v=float(np.max(np.abs(error))),
        mean_error_v=float(np.mean(error)),
        n_samples=int(valid.sum()),
        n_excluded=n_excluded,
    )
