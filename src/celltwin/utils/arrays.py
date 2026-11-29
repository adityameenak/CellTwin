"""Shared input checks for time-series arrays."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import DataValidationError


def validate_time_current(
    time_s: ArrayLike, current_a: ArrayLike, *, min_samples: int = 2
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and convert a time/current pair to float arrays.

    CellTwin never interpolates or removes samples on the user's behalf, so any
    non-finite value or non-increasing timestamp is an error here.

    Parameters
    ----------
    time_s
        Sample times in seconds; must be finite and strictly increasing. Spacing may
        be irregular.
    current_a
        Current in amperes (positive = discharge); must be finite.
    min_samples
        Minimum number of samples required.

    Returns
    -------
    tuple of numpy.ndarray
        ``(time_s, current_a)`` as 1-D float arrays.

    Raises
    ------
    DataValidationError
        If shapes mismatch or values are non-finite or non-monotonic.
    """
    time = np.asarray(time_s, dtype=float)
    current = np.asarray(current_a, dtype=float)
    if time.ndim != 1 or current.ndim != 1:
        raise DataValidationError("time and current must be one-dimensional arrays.")
    if time.shape != current.shape:
        raise DataValidationError(
            f"time ({time.size} samples) and current ({current.size} samples) differ in length."
        )
    if time.size < min_samples:
        raise DataValidationError(f"At least {min_samples} samples are required; got {time.size}.")
    if not np.all(np.isfinite(time)):
        raise DataValidationError(
            f"time contains {np.count_nonzero(~np.isfinite(time))} non-finite value(s)."
        )
    if not np.all(np.isfinite(current)):
        raise DataValidationError(
            f"current contains {np.count_nonzero(~np.isfinite(current))} non-finite value(s). "
            "CellTwin does not interpolate missing measurements; repair or segment the data "
            "explicitly before integrating or simulating."
        )
    steps = np.diff(time)
    if np.any(steps <= 0.0):
        first = int(np.flatnonzero(steps <= 0.0)[0])
        raise DataValidationError(
            "time must be strictly increasing; first violation between samples "
            f"{first} and {first + 1} (t = {time[first]!r} s, {time[first + 1]!r} s)."
        )
    return time, current
