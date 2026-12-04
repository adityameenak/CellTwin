"""Persistent record of a cell's estimated capacity and resistance over time.

A :class:`CellHistory` holds one :class:`HistoryRecord` per ingested measurement
record, an optional new-cell **baseline**, and the capacity segments carried from one
record to the next. It is what lets estimates continue across sessions and be compared
over a cell's life.

State of health here means a ratio to the baseline: capacity divided by baseline
capacity, and resistance factor divided by baseline factor. Neither is meaningful
without a baseline, and both inherit the estimators' errors; in particular they depend
on temperature unless the model accounts for it.

A resistance factor is a multiplier on one particular set of model parameters. Every
record and the resistance baseline therefore carry that set's hash, and factors
measured against different parameter sets (for example before and after a
recalibration) are never carried over or divided by one another. Capacity is in
ampere-hours and does not depend on the circuit parameters.

Records hold estimates and provenance (a content hash of the data), never the
measurements themselves. Values that could not be estimated are None, not filled in.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from celltwin.core.persistence import (
    _finite_numbers,
    _number,
    _object,
    _read_json,
    _text,
    _write_json,
)
from celltwin.estimation.capacity import CapacitySegment
from celltwin.exceptions import ModelFormatError, ParameterError

HISTORY_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class HistoryRecord:
    """Estimates obtained from one measurement record.

    ``capacity_ah`` is the estimate from all capacity segments collected up to and
    including this record; ``new_capacity_segments`` says how many this record added.
    """

    data_hash: str
    model_hash: str
    label: str | None
    timestamp: str | None
    duration_s: float
    discharge_throughput_ah: float
    mean_temperature_c: float | None
    final_soc: float
    final_soc_std: float
    capacity_ah: float | None
    capacity_std_ah: float | None
    new_capacity_segments: int
    resistance_factor: float | None
    resistance_factor_std: float | None
    resistance_updates: int


_TEXT_FIELDS = {"data_hash", "model_hash", "label", "timestamp"}
_OPTIONAL_FIELDS = {
    "label",
    "timestamp",
    "mean_temperature_c",
    "capacity_ah",
    "capacity_std_ah",
    "resistance_factor",
    "resistance_factor_std",
}


@dataclass
class CellHistory:
    """Estimates over a cell's life; see the module documentation."""

    records: list[HistoryRecord] = field(default_factory=list)
    capacity_segments: list[CapacitySegment] = field(default_factory=list)
    baseline_capacity_ah: float | None = None
    baseline_resistance_factor: float | None = None
    baseline_model_hash: str | None = None

    def __len__(self) -> int:
        return len(self.records)

    def contains(self, data_hash: str) -> bool:
        """True if a record with this data hash was already added."""
        return any(record.data_hash == data_hash for record in self.records)

    def set_baseline(
        self,
        *,
        capacity_ah: float | None = None,
        resistance_factor: float | None = None,
        model_hash: str | None = None,
    ) -> None:
        """Declare the new-cell values; None leaves a value unchanged.

        A resistance factor belongs to a parameter set. ``model_hash`` names it
        (:attr:`DigitalTwin.parameter_hash`); by default it is that of the latest
        record holding a resistance factor.
        """
        for name, value in (
            ("capacity_ah", capacity_ah),
            ("resistance_factor", resistance_factor),
        ):
            if value is not None and not (np.isfinite(value) and value > 0.0):
                raise ParameterError(f"{name} must be positive and finite.")
        if resistance_factor is not None and model_hash is None:
            measured = [r for r in self.records if r.resistance_factor is not None]
            if not measured:
                raise ParameterError(
                    "No record holds a resistance factor yet; pass model_hash "
                    "(DigitalTwin.parameter_hash) with the baseline."
                )
            model_hash = measured[-1].model_hash
        if capacity_ah is not None:
            self.baseline_capacity_ah = float(capacity_ah)
        if resistance_factor is not None:
            self.baseline_resistance_factor = float(resistance_factor)
            self.baseline_model_hash = model_hash

    def latest(self, name: str, *, model_hash: str | None = None) -> float | None:
        """Most recent non-None value of a record field, or None.

        With ``model_hash`` only records made with that parameter set are considered.
        """
        for record in reversed(self.records):
            if model_hash is not None and record.model_hash != model_hash:
                continue
            value = getattr(record, name)
            if value is not None:
                return float(value)
        return None

    def to_frame(self) -> pd.DataFrame:
        """One row per record, with state-of-health ratios where a baseline exists."""
        columns = [f.name for f in fields(HistoryRecord)]
        frame = pd.DataFrame([asdict(r) for r in self.records], columns=columns)
        if self.baseline_capacity_ah is not None:
            frame["capacity_soh"] = frame.capacity_ah.astype(float) / self.baseline_capacity_ah
        if self.baseline_resistance_factor is not None:
            ratio = frame.resistance_factor.astype(float) / self.baseline_resistance_factor
            frame["resistance_ratio"] = ratio.where(frame.model_hash == self.baseline_model_hash)
        return frame

    # ------------------------------------------------------------------ files
    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically write the history as versioned JSON."""
        document = {
            "format": "celltwin.history",
            "schema_version": HISTORY_SCHEMA_VERSION,
            "baseline": {
                "capacity_ah": self.baseline_capacity_ah,
                "resistance_factor": self.baseline_resistance_factor,
                "model_hash": self.baseline_model_hash,
            },
            "records": [asdict(r) for r in self.records],
            "capacity_segments": [asdict(s) for s in self.capacity_segments],
        }
        try:
            _restore(document)
            payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            if isinstance(error, ModelFormatError):
                raise
            raise ModelFormatError(f"Cannot save invalid history: {error}") from error
        return _write_json(payload, Path(path), overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> CellHistory:
        """Read a history written by :meth:`save`."""
        try:
            return _restore(_read_json(path))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            if isinstance(error, ModelFormatError):
                raise
            raise ModelFormatError(f"Invalid history: {error}") from error


def _positive_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = _number(value)
    if not number > 0.0:
        raise ModelFormatError("Baseline values must be positive.")
    return number


def _record(document: Any) -> HistoryRecord:
    values = _object(document, {f.name for f in fields(HistoryRecord)})
    for name, value in values.items():
        if value is None:
            if name not in _OPTIONAL_FIELDS:
                raise ModelFormatError(f"History field {name} must not be null.")
        elif name in _TEXT_FIELDS:
            if not isinstance(value, str):
                raise ModelFormatError(f"History field {name} must be a string.")
        else:
            _number(value)
    return HistoryRecord(**values)


def _segment(document: Any, version: int) -> CapacitySegment:
    names = {f.name for f in fields(CapacitySegment)}
    if version == 1:
        names.remove("soc_change_bias")  # added in version 2; zero for older segments
    values = _object(document, names)
    segment = CapacitySegment(**{name: _number(value) for name, value in values.items()})
    if segment.charge_std_ah < 0.0 or not segment.soc_change_std > 0.0:
        raise ModelFormatError("Segment uncertainties are invalid.")
    return segment


def _restore(document: Any) -> CellHistory:
    _finite_numbers(document)
    doc = _object(
        document,
        {"format", "schema_version", "baseline", "records", "capacity_segments"},
    )
    if doc["format"] != "celltwin.history":
        raise ModelFormatError("Not a CellTwin history document.")
    version = doc["schema_version"]
    if type(version) is not int or version not in (1, HISTORY_SCHEMA_VERSION):
        raise ModelFormatError(f"Unsupported schema_version: {doc['schema_version']!r}.")
    baseline = _object(doc["baseline"], {"capacity_ah", "resistance_factor", "model_hash"})
    model_hash = _text(baseline["model_hash"])
    if (model_hash is None) != (baseline["resistance_factor"] is None):
        raise ModelFormatError("A resistance baseline and its model_hash belong together.")
    records: Sequence[Any] = doc["records"]
    segments: Sequence[Any] = doc["capacity_segments"]
    if not isinstance(records, list) or not isinstance(segments, list):
        raise ModelFormatError("records and capacity_segments must be lists.")
    return CellHistory(
        [_record(r) for r in records],
        [_segment(s, version) for s in segments],
        _positive_or_none(baseline["capacity_ah"]),
        _positive_or_none(baseline["resistance_factor"]),
        model_hash,
    )
