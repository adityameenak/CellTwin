"""Quality checks for battery cycling data.

Validation *reports*; it never modifies or removes data. Each finding is a
:class:`ValidationIssue` with a severity:

* ``error`` - the data cannot be used for integration or simulation as-is
  (missing time or current values, duplicate or decreasing timestamps, ...).
* ``warning`` - suspicious but usable (voltage outside a plausible window, exact
  duplicate rows, missing voltage samples, ...).
* ``info`` - noteworthy features of the record (large sampling gaps, which are normal
  during rest periods on many cyclers).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from celltwin.data.dataset import (
    CANONICAL_COLUMNS,
    CHARGE_CAPACITY,
    CURRENT,
    CYCLE,
    DISCHARGE_CAPACITY,
    REQUIRED_COLUMNS,
    TEMPERATURE,
    TIME,
    VOLTAGE,
)
from celltwin.exceptions import DataValidationError

_MAX_EXAMPLE_ROWS = 10


class Severity(StrEnum):
    """Severity level of a validation finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding.

    Attributes
    ----------
    severity
        Error, warning or info.
    code
        Stable machine-readable identifier, e.g. ``"duplicate_timestamps"``.
    message
        Human-readable explanation.
    column
        Canonical column concerned, if any.
    count
        Number of affected rows.
    example_rows
        Up to ten zero-based row positions illustrating the problem.
    """

    severity: Severity
    code: str
    message: str
    column: str | None = None
    count: int = 0
    example_rows: tuple[int, ...] = ()

    def __str__(self) -> str:
        text = f"[{self.severity.value.upper()}] {self.code}: {self.message}"
        if self.example_rows:
            rows = ", ".join(str(row) for row in self.example_rows)
            text += f" (e.g. rows {rows})"
        return text


@dataclass
class ValidationReport:
    """Collection of validation findings for one dataset."""

    n_rows: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Findings with severity ``error``."""
        return [issue for issue in self.issues if issue.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Findings with severity ``warning``."""
        return [issue for issue in self.issues if issue.severity is Severity.WARNING]

    @property
    def infos(self) -> list[ValidationIssue]:
        """Findings with severity ``info``."""
        return [issue for issue in self.issues if issue.severity is Severity.INFO]

    @property
    def is_valid(self) -> bool:
        """True when there are no errors."""
        return not self.errors

    def has(self, code: str) -> bool:
        """Return True if any finding has the given code."""
        return any(issue.code == code for issue in self.issues)

    def summary(self) -> str:
        """Multi-line summary of all findings."""
        header = (
            f"Validation of {self.n_rows} rows: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s), {len(self.infos)} info"
        )
        return "\n".join([header, *(f"  {issue}" for issue in self.issues)])

    def __str__(self) -> str:
        return self.summary()

    def raise_if_invalid(self) -> None:
        """Raise :class:`~celltwin.exceptions.DataValidationError` if errors exist."""
        if not self.is_valid:
            raise DataValidationError(f"Data failed validation.\n{self.summary()}", self)


def _issue(
    severity: Severity,
    code: str,
    message: str,
    column: str | None = None,
    mask: NDArray[np.bool_] | None = None,
    rows: NDArray[np.intp] | None = None,
) -> ValidationIssue:
    if rows is None:
        rows = np.flatnonzero(mask) if mask is not None else np.empty(0, dtype=np.intp)
    return ValidationIssue(
        severity=severity,
        code=code,
        message=message,
        column=column,
        count=int(rows.size),
        example_rows=tuple(int(row) for row in rows[:_MAX_EXAMPLE_ROWS]),
    )


def validate_cycling_frame(
    frame: pd.DataFrame,
    *,
    nominal_capacity_ah: float | None = None,
    voltage_range_v: tuple[float, float] = (0.0, 5.0),
    temperature_range_c: tuple[float, float] = (-40.0, 80.0),
    max_c_rate: float = 20.0,
    gap_factor: float = 20.0,
    extra_issues: Iterable[ValidationIssue] = (),
) -> ValidationReport:
    """Check a canonical cycling-data table for common quality problems.

    Parameters
    ----------
    frame
        Table using the canonical column names of :mod:`celltwin.data.dataset`.
    nominal_capacity_ah
        Nominal capacity; if given, currents above ``max_c_rate`` times this value are
        flagged as implausible.
    voltage_range_v
        Plausible terminal-voltage window [V]. The default (0-5 V) covers common
        lithium-ion chemistries; tighten it for a specific cell.
    temperature_range_c
        Plausible temperature window [degC].
    max_c_rate
        C-rate above which current magnitudes are flagged.
    gap_factor
        Sampling intervals longer than ``gap_factor`` times the median interval are
        reported (severity ``info``).
    extra_issues
        Findings produced earlier (e.g. unparseable values during import) to include.

    Returns
    -------
    ValidationReport
    """
    report = ValidationReport(n_rows=len(frame), issues=list(extra_issues))
    issues = report.issues

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        issues.append(
            _issue(Severity.ERROR, "missing_column", f"Required column(s) {missing} absent.")
        )
        return report
    if len(frame) < 2:
        issues.append(
            _issue(
                Severity.ERROR, "too_few_samples", f"At least 2 samples needed; got {len(frame)}."
            )
        )

    numeric: dict[str, NDArray[np.float64]] = {}
    for column in (c for c in CANONICAL_COLUMNS if c in frame.columns):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            issues.append(
                _issue(
                    Severity.ERROR,
                    "non_numeric",
                    f"Column {column!r} is not numeric.",
                    column=column,
                )
            )
            continue
        values = frame[column].to_numpy(dtype=float)
        numeric[column] = values
        nan_mask = np.isnan(values)
        if nan_mask.any():
            severity = Severity.ERROR if column in (TIME, CURRENT) else Severity.WARNING
            issues.append(
                _issue(
                    severity,
                    "missing_values",
                    f"{int(nan_mask.sum())} missing value(s) in {column!r}; "
                    "they are kept as NaN and never filled.",
                    column=column,
                    mask=nan_mask,
                )
            )
        inf_mask = np.isinf(values)
        if inf_mask.any():
            issues.append(
                _issue(
                    Severity.ERROR,
                    "non_finite",
                    f"{int(inf_mask.sum())} infinite value(s) in {column!r}.",
                    column=column,
                    mask=inf_mask,
                )
            )

    duplicate_rows = frame.duplicated(keep="first").to_numpy()
    if duplicate_rows.any():
        issues.append(
            _issue(
                Severity.WARNING,
                "duplicate_rows",
                f"{int(duplicate_rows.sum())} row(s) exactly duplicate an earlier row.",
                mask=duplicate_rows,
            )
        )

    if TIME in numeric:
        _check_time(numeric[TIME], gap_factor, issues)

    if VOLTAGE in numeric:
        voltage = numeric[VOLTAGE]
        low, high = voltage_range_v
        outside = np.isfinite(voltage) & ((voltage < low) | (voltage > high))
        if outside.any():
            issues.append(
                _issue(
                    Severity.WARNING,
                    "voltage_out_of_range",
                    f"{int(outside.sum())} voltage value(s) outside the plausible window "
                    f"[{low}, {high}] V (check units and channel mapping).",
                    column=VOLTAGE,
                    mask=outside,
                )
            )

    if TEMPERATURE in numeric:
        temperature = numeric[TEMPERATURE]
        low, high = temperature_range_c
        outside = np.isfinite(temperature) & ((temperature < low) | (temperature > high))
        if outside.any():
            issues.append(
                _issue(
                    Severity.WARNING,
                    "temperature_out_of_range",
                    f"{int(outside.sum())} temperature value(s) outside [{low}, {high}] degC "
                    "(check whether the source used kelvin or Fahrenheit).",
                    column=TEMPERATURE,
                    mask=outside,
                )
            )

    if CURRENT in numeric and nominal_capacity_ah is not None:
        if nominal_capacity_ah <= 0:
            raise ValueError("nominal_capacity_ah must be positive.")
        current = numeric[CURRENT]
        limit = max_c_rate * nominal_capacity_ah
        excessive = np.isfinite(current) & (np.abs(current) > limit)
        if excessive.any():
            issues.append(
                _issue(
                    Severity.WARNING,
                    "implausible_current",
                    f"{int(excessive.sum())} current value(s) exceed {max_c_rate}C "
                    f"({limit:.4g} A); check units (A vs mA).",
                    column=CURRENT,
                    mask=excessive,
                )
            )

    if CYCLE in numeric:
        cycle = numeric[CYCLE]
        finite = np.isfinite(cycle)
        non_integer = finite & (cycle != np.round(cycle))
        if non_integer.any():
            issues.append(
                _issue(
                    Severity.WARNING,
                    "non_integer_cycle",
                    f"{int(non_integer.sum())} non-integer cycle number(s).",
                    column=CYCLE,
                    mask=non_integer,
                )
            )
        finite_rows = np.flatnonzero(finite)
        decreasing = np.diff(cycle[finite_rows]) < 0
        if decreasing.any():
            issues.append(
                _issue(
                    Severity.WARNING,
                    "cycle_number_decreasing",
                    f"Cycle number decreases {int(decreasing.sum())} time(s).",
                    column=CYCLE,
                    rows=finite_rows[1:][decreasing],
                )
            )

    for column in (CHARGE_CAPACITY, DISCHARGE_CAPACITY):
        if column in numeric:
            negative = np.isfinite(numeric[column]) & (numeric[column] < 0)
            if negative.any():
                issues.append(
                    _issue(
                        Severity.WARNING,
                        "negative_capacity",
                        f"{int(negative.sum())} negative value(s) in {column!r}; "
                        "reported capacities are expected to be magnitudes.",
                        column=column,
                        mask=negative,
                    )
                )
    return report


def _check_time(
    time: NDArray[np.float64], gap_factor: float, issues: list[ValidationIssue]
) -> None:
    rows = np.flatnonzero(np.isfinite(time))
    if rows.size < 2:
        return
    steps = np.diff(time[rows])
    later_rows = rows[1:]

    repeated = steps == 0.0
    if repeated.any():
        issues.append(
            _issue(
                Severity.ERROR,
                "duplicate_timestamps",
                f"{int(repeated.sum())} timestamp(s) repeat the previous one; time must be "
                "strictly increasing for integration and simulation.",
                column=TIME,
                rows=later_rows[repeated],
            )
        )
    backwards = steps < 0.0
    if backwards.any():
        issues.append(
            _issue(
                Severity.ERROR,
                "non_monotonic_time",
                f"Time decreases {int(backwards.sum())} time(s) (concatenated files or "
                "per-step time columns?).",
                column=TIME,
                rows=later_rows[backwards],
            )
        )
    positive = steps[steps > 0.0]
    if positive.size:
        median_step = float(np.median(positive))
        gaps = steps > gap_factor * median_step
        if gaps.any():
            issues.append(
                _issue(
                    Severity.INFO,
                    "time_gap",
                    f"{int(gaps.sum())} sampling interval(s) exceed {gap_factor:g}x the median "
                    f"interval ({median_step:.4g} s); longest is {np.max(steps):.4g} s.",
                    column=TIME,
                    rows=later_rows[gaps],
                )
            )
