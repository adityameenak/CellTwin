"""Import of battery cycling data from CSV files and pandas DataFrames.

The generic loader maps arbitrary source column names and units onto the canonical
schema of :class:`~celltwin.data.dataset.CyclingData`. Future adapters for specific
public datasets (NASA, CALCE, Oxford, ...) should produce a ``ColumnMapping`` or call
:func:`from_dataframe` so that validation and unit handling stay in one place.

Example
-------
>>> mapping = ColumnMapping(
...     time="Test_Time(s)",
...     current="Current(A)",
...     voltage="Voltage(V)",
...     cycle_number="Cycle_Index",
...     current_sign_convention="charge_positive",
... )
>>> data = load_csv("cell_01.csv", mapping, nominal_capacity_ah=2.0)  # doctest: +SKIP
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from celltwin.data.dataset import (
    CANONICAL_COLUMNS,
    CHARGE_CAPACITY,
    CURRENT,
    CURRENT_SIGN_CONVENTION,
    CYCLE,
    DISCHARGE_CAPACITY,
    OPTIONAL_COLUMNS,
    TEMPERATURE,
    TIME,
    VOLTAGE,
    CyclingData,
)
from celltwin.data.validation import Severity, ValidationIssue, validate_cycling_frame
from celltwin.exceptions import DataQualityWarning, DataValidationError
from celltwin.utils.units import supported_units, to_canonical

SignConvention = Literal["discharge_positive", "charge_positive"]

# canonical column -> (ColumnMapping field holding the source name, physical quantity)
_FIELDS: dict[str, tuple[str, str | None]] = {
    TIME: ("time", "time"),
    CURRENT: ("current", "current"),
    VOLTAGE: ("voltage", "voltage"),
    TEMPERATURE: ("temperature", "temperature"),
    CYCLE: ("cycle_number", None),
    CHARGE_CAPACITY: ("charge_capacity", "charge"),
    DISCHARGE_CAPACITY: ("discharge_capacity", "charge"),
}


@dataclass(frozen=True)
class ColumnMapping:
    """Describes how source columns and units map onto the canonical schema.

    Parameters
    ----------
    time, current, voltage
        Source column names for the required quantities.
    temperature, cycle_number, charge_capacity, discharge_capacity
        Source column names for optional quantities, or None to skip them.
    time_unit
        ``"s"``, ``"ms"``, ``"min"``, ``"h"``, or ``"datetime"`` for absolute
        timestamps (converted to seconds elapsed since the first valid timestamp).
    current_unit
        ``"A"``, ``"mA"`` or ``"uA"``.
    voltage_unit
        ``"V"`` or ``"mV"``.
    temperature_unit
        ``"degC"``, ``"K"`` or ``"degF"``.
    capacity_unit
        ``"Ah"``, ``"mAh"`` or ``"C"`` (coulomb), applied to both capacity columns.
    current_sign_convention
        Convention used *by the source file*. ``"charge_positive"`` data are negated
        on import so that, internally, positive current always means discharge.
    datetime_format
        Explicit ``strftime`` format for ``time_unit="datetime"``. If None, each
        timestamp's format is inferred individually; give the format explicitly for
        speed and to avoid day/month ambiguity.
    """

    time: str = TIME
    current: str = CURRENT
    voltage: str = VOLTAGE
    temperature: str | None = None
    cycle_number: str | None = None
    charge_capacity: str | None = None
    discharge_capacity: str | None = None
    time_unit: str = "s"
    current_unit: str = "A"
    voltage_unit: str = "V"
    temperature_unit: str = "degC"
    capacity_unit: str = "Ah"
    current_sign_convention: SignConvention = "discharge_positive"
    datetime_format: str | None = None

    def __post_init__(self) -> None:
        if self.time_unit != "datetime" and self.time_unit not in supported_units("time"):
            raise ValueError(
                f"Unsupported time_unit {self.time_unit!r}; expected one of "
                f"{(*supported_units('time'), 'datetime')}."
            )
        for quantity, unit in (
            ("current", self.current_unit),
            ("voltage", self.voltage_unit),
            ("temperature", self.temperature_unit),
            ("charge", self.capacity_unit),
        ):
            if unit not in supported_units(quantity):
                raise ValueError(
                    f"Unsupported {quantity} unit {unit!r}; expected one of "
                    f"{supported_units(quantity)}."
                )
        if self.current_sign_convention not in ("discharge_positive", "charge_positive"):
            raise ValueError(
                "current_sign_convention must be 'discharge_positive' or 'charge_positive'."
            )

    @classmethod
    def canonical(cls, available_columns: Iterable[str] | None = None) -> ColumnMapping:
        """Mapping for files that already use CellTwin's canonical column names.

        Parameters
        ----------
        available_columns
            If given, optional canonical columns present in this collection are
            included in the mapping.
        """
        present = set(available_columns) if available_columns is not None else set()
        optional = {_FIELDS[column][0]: column for column in OPTIONAL_COLUMNS if column in present}
        return cls(
            temperature=optional.get("temperature"),
            cycle_number=optional.get("cycle_number"),
            charge_capacity=optional.get("charge_capacity"),
            discharge_capacity=optional.get("discharge_capacity"),
        )

    def source_columns(self) -> dict[str, str]:
        """Return ``{canonical_column: source_column}`` for every mapped column."""
        mapped = {}
        for canonical, (field_name, _) in _FIELDS.items():
            source = getattr(self, field_name)
            if source is not None:
                mapped[canonical] = source
        return mapped

    def unit_for(self, quantity: str) -> str:
        """Return the source unit configured for a physical quantity."""
        return {
            "time": self.time_unit,
            "current": self.current_unit,
            "voltage": self.voltage_unit,
            "temperature": self.temperature_unit,
            "charge": self.capacity_unit,
        }[quantity]


def load_csv(
    path: str | Path,
    mapping: ColumnMapping | None = None,
    *,
    nominal_capacity_ah: float | None = None,
    strict: bool = True,
    **read_csv_kwargs: Any,
) -> CyclingData:
    """Load battery cycling data from a CSV file.

    Parameters
    ----------
    path
        CSV file path.
    mapping
        Column and unit mapping. If None, the file must use canonical column names
        (``time_s``, ``current_a``, ``voltage_v``, plus any optional canonical columns).
    nominal_capacity_ah
        Nominal capacity used only to flag implausible currents during validation.
    strict
        If True (default), raise :class:`~celltwin.exceptions.DataValidationError`
        when validation finds errors. If False, load anyway; the issues are kept in
        ``CyclingData.validation`` and a :class:`DataQualityWarning` is issued.
    **read_csv_kwargs
        Passed to :func:`pandas.read_csv` (e.g. ``sep=";"``, ``skiprows=2``).

    Returns
    -------
    CyclingData
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    frame = pd.read_csv(path, **read_csv_kwargs)
    return from_dataframe(
        frame,
        mapping,
        source=str(path),
        nominal_capacity_ah=nominal_capacity_ah,
        strict=strict,
    )


def from_dataframe(
    frame: pd.DataFrame,
    mapping: ColumnMapping | None = None,
    *,
    source: str | None = None,
    nominal_capacity_ah: float | None = None,
    strict: bool = True,
) -> CyclingData:
    """Convert a DataFrame to validated :class:`CyclingData`.

    Values that cannot be parsed as numbers become NaN and are reported as
    ``unparseable_values``; nothing is filled, interpolated or dropped.

    Parameters
    ----------
    frame
        Source table.
    mapping, source, nominal_capacity_ah, strict
        See :func:`load_csv`.

    Returns
    -------
    CyclingData
    """
    if mapping is None:
        mapping = ColumnMapping.canonical(frame.columns)
    sources = mapping.source_columns()
    missing = [name for name in sources.values() if name not in frame.columns]
    if missing:
        raise DataValidationError(
            f"Column(s) {missing} not found. Available columns: {list(frame.columns)}. "
            "Provide a ColumnMapping that matches the file."
        )

    converted: dict[str, np.ndarray] = {}
    issues: list[ValidationIssue] = []
    for canonical, source_column in sources.items():
        raw = frame[source_column]
        quantity = _FIELDS[canonical][1]
        if canonical == TIME and mapping.time_unit == "datetime":
            parsed = pd.to_datetime(
                raw, format=mapping.datetime_format or "mixed", errors="coerce"
            )
            unparseable = (parsed.isna() & raw.notna()).to_numpy()
            values = (parsed - parsed.min()).dt.total_seconds().to_numpy(dtype=float)
        else:
            numeric = pd.to_numeric(raw, errors="coerce")
            unparseable = (numeric.isna() & raw.notna()).to_numpy()
            values = numeric.to_numpy(dtype=float)
            if quantity is not None:
                values = to_canonical(values, quantity, mapping.unit_for(quantity))
        if unparseable.any():
            rows = np.flatnonzero(unparseable)
            issues.append(
                ValidationIssue(
                    severity=Severity.ERROR if canonical in (TIME, CURRENT) else Severity.WARNING,
                    code="unparseable_values",
                    message=f"{rows.size} value(s) in source column {source_column!r} could "
                    "not be parsed and were set to NaN.",
                    column=canonical,
                    count=int(rows.size),
                    example_rows=tuple(int(row) for row in rows[:10]),
                )
            )
        converted[canonical] = values

    flipped = mapping.current_sign_convention == "charge_positive"
    if flipped:
        converted[CURRENT] = -converted[CURRENT]

    canonical_frame = pd.DataFrame(
        {column: converted[column] for column in CANONICAL_COLUMNS if column in converted}
    )
    report = validate_cycling_frame(
        canonical_frame, nominal_capacity_ah=nominal_capacity_ah, extra_issues=issues
    )
    metadata: dict[str, Any] = {
        "column_mapping": asdict(mapping),
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "current_sign_flipped_on_import": flipped,
    }
    if strict and not report.is_valid:
        raise DataValidationError(
            f"Data from {source or 'DataFrame'} failed validation (use strict=False to load "
            f"anyway and inspect CyclingData.validation).\n{report.summary()}",
            report,
        )
    if report.errors or report.warnings:
        warnings.warn(
            f"Data from {source or 'DataFrame'}: {len(report.errors)} validation error(s) and "
            f"{len(report.warnings)} warning(s); see CyclingData.validation.",
            DataQualityWarning,
            stacklevel=2,
        )
    return CyclingData(canonical_frame, source=source, metadata=metadata, validation=report)
