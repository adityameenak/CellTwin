"""Standardized in-memory representation of battery cycling data.

Every dataset adapter (generic CSV today; NASA, CALCE, Oxford, ... in future) converts
its source format into :class:`CyclingData`, so all downstream analysis depends on a
single, documented schema.

Schema
------
================================  ========  ==========================================
Column                            Required  Meaning
================================  ========  ==========================================
``time_s``                        yes       Elapsed time [s], strictly increasing
``current_a``                     yes       Current [A]; **positive = discharge**
``voltage_v``                     yes       Terminal voltage [V]
``temperature_c``                 no        Cell or chamber temperature [degC]
``cycle_number``                  no        Cycle index as reported by the source
``charge_capacity_ah``            no        Charge capacity reported by the cycler [Ah]
``discharge_capacity_ah``         no        Discharge capacity reported by the cycler [Ah]
================================  ========  ==========================================

Sign convention
---------------
Positive current removes charge from the cell (discharge); negative current adds charge
(charge). Data recorded with the opposite convention are converted on import with
``ColumnMapping(current_sign_convention="charge_positive")``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from celltwin.data.validation import ValidationReport

TIME = "time_s"
CURRENT = "current_a"
VOLTAGE = "voltage_v"
TEMPERATURE = "temperature_c"
CYCLE = "cycle_number"
CHARGE_CAPACITY = "charge_capacity_ah"
DISCHARGE_CAPACITY = "discharge_capacity_ah"

REQUIRED_COLUMNS: tuple[str, ...] = (TIME, CURRENT, VOLTAGE)
OPTIONAL_COLUMNS: tuple[str, ...] = (TEMPERATURE, CYCLE, CHARGE_CAPACITY, DISCHARGE_CAPACITY)
CANONICAL_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

CURRENT_SIGN_CONVENTION = "discharge_positive"
"""Internal current sign convention: positive current discharges the cell."""


@dataclass
class CyclingData:
    """Battery cycling measurements in CellTwin's canonical schema.

    Instances are normally created by :func:`celltwin.data.load_csv`,
    :func:`celltwin.data.from_dataframe` or :meth:`CyclingData.from_arrays`, which
    convert units, apply the sign convention, and attach a validation report.

    Parameters
    ----------
    frame
        Table with at least the columns ``time_s``, ``current_a`` and ``voltage_v``.
    source
        Description of where the data came from (e.g. a file path).
    metadata
        Free-form provenance information (column mapping used, synthetic-data
        parameters, ...).
    validation
        Validation report produced at import time.
    """

    frame: pd.DataFrame
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    validation: ValidationReport | None = None

    def __post_init__(self) -> None:
        missing = [column for column in REQUIRED_COLUMNS if column not in self.frame.columns]
        if missing:
            raise ValueError(
                f"CyclingData requires columns {list(REQUIRED_COLUMNS)}; missing {missing}."
            )

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_arrays(
        cls,
        time_s: ArrayLike,
        current_a: ArrayLike,
        voltage_v: ArrayLike,
        *,
        temperature_c: ArrayLike | None = None,
        cycle_number: ArrayLike | None = None,
        charge_capacity_ah: ArrayLike | None = None,
        discharge_capacity_ah: ArrayLike | None = None,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
        nominal_capacity_ah: float | None = None,
        strict: bool = True,
    ) -> CyclingData:
        """Build validated cycling data from arrays already in canonical units.

        Parameters
        ----------
        time_s, current_a, voltage_v
            Time [s], current [A, positive = discharge] and terminal voltage [V].
        temperature_c, cycle_number, charge_capacity_ah, discharge_capacity_ah
            Optional columns, each the same length as ``time_s``.
        source, metadata
            Provenance information.
        nominal_capacity_ah
            Used only to flag implausible C-rates during validation.
        strict
            If True, raise :class:`~celltwin.exceptions.DataValidationError` when
            validation finds errors.

        Returns
        -------
        CyclingData
        """
        from celltwin.data.loader import from_dataframe

        columns: dict[str, ArrayLike | None] = {
            TIME: time_s,
            CURRENT: current_a,
            VOLTAGE: voltage_v,
            TEMPERATURE: temperature_c,
            CYCLE: cycle_number,
            CHARGE_CAPACITY: charge_capacity_ah,
            DISCHARGE_CAPACITY: discharge_capacity_ah,
        }
        arrays = {
            name: np.asarray(values, dtype=float)
            for name, values in columns.items()
            if values is not None
        }
        lengths = {name: array.size for name, array in arrays.items()}
        if any(array.ndim != 1 for array in arrays.values()) or len(set(lengths.values())) != 1:
            raise ValueError(f"All columns must be 1-D arrays of equal length; got {lengths}.")
        data = from_dataframe(
            pd.DataFrame(arrays),
            source=source,
            nominal_capacity_ah=nominal_capacity_ah,
            strict=strict,
        )
        if metadata:
            data.metadata.update(metadata)
        return data

    # ------------------------------------------------------------------ accessors
    def __len__(self) -> int:
        return len(self.frame)

    def _column(self, name: str) -> NDArray[np.float64]:
        return self.frame[name].to_numpy(dtype=float)

    def _optional_column(self, name: str) -> NDArray[np.float64] | None:
        return self._column(name) if name in self.frame.columns else None

    @property
    def time_s(self) -> NDArray[np.float64]:
        """Elapsed time [s]."""
        return self._column(TIME)

    @property
    def current_a(self) -> NDArray[np.float64]:
        """Current [A]; positive = discharge."""
        return self._column(CURRENT)

    @property
    def voltage_v(self) -> NDArray[np.float64]:
        """Terminal voltage [V]."""
        return self._column(VOLTAGE)

    @property
    def temperature_c(self) -> NDArray[np.float64] | None:
        """Temperature [degC], or None if not recorded."""
        return self._optional_column(TEMPERATURE)

    @property
    def cycle_number(self) -> NDArray[np.float64] | None:
        """Cycle number, or None if not recorded."""
        return self._optional_column(CYCLE)

    @property
    def duration_s(self) -> float:
        """Time span covered by the record [s]."""
        time = self.time_s
        return float(np.nanmax(time) - np.nanmin(time))

    def has(self, column: str) -> bool:
        """Return True if ``column`` exists and contains at least one value."""
        return column in self.frame.columns and bool(self.frame[column].notna().any())

    def content_hash(self) -> str:
        """SHA-256 digest of the time, current and voltage samples.

        Used to detect when the same measurements are used for calibration and
        validation.
        """
        digest = hashlib.sha256()
        for column in REQUIRED_COLUMNS:
            digest.update(np.ascontiguousarray(self._column(column)).tobytes())
        return digest.hexdigest()

    # ------------------------------------------------------------------ subsets & export
    def _subset(self, mask: NDArray[np.bool_], description: str) -> CyclingData:
        metadata = dict(self.metadata)
        metadata["subset"] = description
        return CyclingData(
            self.frame.loc[mask].reset_index(drop=True),
            source=self.source,
            metadata=metadata,
            validation=None,
        )

    def select_cycles(self, cycles: int | Iterable[int]) -> CyclingData:
        """Return the samples belonging to the given cycle number(s)."""
        if CYCLE not in self.frame.columns:
            raise ValueError("Data contain no cycle_number column.")
        wanted = [cycles] if isinstance(cycles, int | np.integer) else list(cycles)
        mask = self.frame[CYCLE].isin(wanted).to_numpy()
        if not mask.any():
            raise ValueError(f"No samples found for cycle(s) {wanted}.")
        return self._subset(mask, f"cycles {wanted}")

    def slice_time(self, start_s: float | None = None, end_s: float | None = None) -> CyclingData:
        """Return the samples with ``start_s <= time_s <= end_s``."""
        time = self.time_s
        mask = np.ones(time.shape, dtype=bool)
        if start_s is not None:
            mask &= time >= start_s
        if end_s is not None:
            mask &= time <= end_s
        if not mask.any():
            raise ValueError(f"No samples in time window [{start_s}, {end_s}] s.")
        return self._subset(mask, f"time window [{start_s}, {end_s}] s")

    def to_csv(self, path: str | Path, **kwargs: Any) -> Path:
        """Write the canonical columns to CSV and return the path."""
        path = Path(path)
        columns = [column for column in CANONICAL_COLUMNS if column in self.frame.columns]
        self.frame[columns].to_csv(path, index=False, **kwargs)
        return path

    def summary(self) -> str:
        """Return a short human-readable description of the record."""
        current = self.current_a
        voltage = self.voltage_v
        lines = [
            f"CyclingData: {len(self)} samples over {self.duration_s:.1f} s"
            + (f" from {self.source}" if self.source else ""),
            f"  current: {np.nanmin(current):.4g} to {np.nanmax(current):.4g} A "
            "(positive = discharge)",
            f"  voltage: {np.nanmin(voltage):.4g} to {np.nanmax(voltage):.4g} V",
        ]
        optional = [column for column in OPTIONAL_COLUMNS if self.has(column)]
        lines.append(f"  optional columns: {', '.join(optional) if optional else 'none'}")
        if self.metadata.get("synthetic"):
            lines.append("  NOTE: synthetic data generated from a model, not measurements")
        if self.validation is not None:
            lines.append(
                f"  validation: {len(self.validation.errors)} error(s), "
                f"{len(self.validation.warnings)} warning(s)"
            )
        return "\n".join(lines)
