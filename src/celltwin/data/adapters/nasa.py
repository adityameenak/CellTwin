"""Adapter for the NASA Ames PCoE Li-ion "Battery Data Set" (Saha and Goebel, 2007).

Source and terms
----------------
The data are distributed by the NASA Prognostics Center of Excellence (PCoE) Data Set
Repository (:data:`NASA_REPOSITORY_URL`). The repository states no explicit licence; it
asks publications to acknowledge the repository and the data donors and to cite
:data:`NASA_CITATION`, and it disclaims liability for use of the data. The raw files
are **not** redistributed with CellTwin; download them yourself (see the dataset
documentation page).

File structure (verified against the distributed ``.mat`` files)
---------------------------------------------------------------
Each ``B00xx.mat`` file holds one top-level struct named after the battery (e.g.
``B0005``) with a struct array ``cycle``. Each element has:

* ``type`` - ``"charge"``, ``"discharge"`` or ``"impedance"``;
* ``ambient_temperature`` - chamber temperature [degC];
* ``time`` - start of the operation as a MATLAB date vector ``[Y, M, D, h, m, s]``
  (local time of the test facility; no time zone is recorded);
* ``data`` - measurements. Charge: ``Voltage_measured``, ``Current_measured``,
  ``Temperature_measured``, ``Current_charge``, ``Voltage_charge``, ``Time``.
  Discharge: ``Voltage_measured``, ``Current_measured``, ``Temperature_measured``,
  ``Current_load``, ``Voltage_load``, ``Time``, ``Capacity``. Impedance:
  ``Sense_current``, ``Battery_current``, ``Current_ratio``, ``Battery_impedance``,
  ``Rectified_Impedance``, ``Re``, ``Rct``.

The bundled README files call the discharge load fields ``Current_charge`` /
``Voltage_charge`` and the impedance field ``Rectified_impedance``. The actual files use
``Current_load`` / ``Voltage_load`` and ``Rectified_Impedance``.

Conventions applied by this adapter
-----------------------------------
* ``Current_measured`` is **charge-positive** in the source (discharge current is
  negative) and is negated on import, as for every CellTwin dataset.
* ``Time`` restarts at zero for every operation. Each operation is converted to its own
  :class:`~celltwin.data.CyclingData`; operations are *not* concatenated, because the
  periods between them (rests, impedance tests) were not logged and integrating current
  across those gaps would invent charge.
* ``cycle_number`` is the 1-based position in the MATLAB ``cycle`` array, so it counts
  charge, discharge and impedance operations alike.
* The discharge ``Capacity`` field equals the trapezoidal integral of
  ``Current_measured`` up to and including the first loaded sample below **2.7 V**,
  regardless of the cell's actual end-of-discharge voltage (established empirically
  across all distributed batteries; see ``docs/datasets/nasa.md``). It is therefore
  not the full discharge capacity of cells discharged below 2.7 V.

Known data characteristics
--------------------------
Discharge sampling intervals are about 9-19 s (1st-99th percentile; median 11 s). That
is adequate for capacity analysis but too coarse to resolve RC time constants. In
particular, the 0.05 Hz square-wave discharges of batteries 25-28 are sampled about
once per half period, so neither the RC dynamics
nor the true charge throughput of those profiles can be recovered reliably. The dataset
contains no OCV characterization. Some ``Capacity`` entries are missing or zero, and
some charge operations contain only a few samples or an initial transient sample; all
are passed through unchanged.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.io import loadmat

from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe
from celltwin.data.preprocessing import cumulative_throughput_ah, discharge_capacity_to_cutoff
from celltwin.exceptions import DataQualityWarning, DataValidationError

OperationType = Literal["charge", "discharge", "impedance"]

NASA_CITATION = (
    'B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, '
    "NASA Ames Research Center, Moffett Field, CA"
)
"""Citation requested by the NASA PCoE Data Set Repository."""

NASA_REPOSITORY_URL = (
    "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/"
    "pcoe-data-set-repository/"
)
NASA_DOWNLOAD_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"

NASA_RATED_CAPACITY_AH = 2.0
"""Rated capacity stated in the dataset README files (end of life at 1.4 Ah = 30 % fade)."""

NASA_CAPACITY_CUTOFF_V = 2.7
"""Voltage cut-off implicit in the discharge ``Capacity`` field (see module docs)."""

NASA_COLUMN_MAPPING = ColumnMapping(
    time="Time",
    current="Current_measured",
    voltage="Voltage_measured",
    temperature="Temperature_measured",
    cycle_number="cycle_number",
    current_sign_convention="charge_positive",
)
"""Mapping of NASA time-series fields onto CellTwin's canonical schema."""

_TIME_SERIES_FIELDS = ("Time", "Current_measured", "Voltage_measured", "Temperature_measured")


def matlab_datevec_to_datetime(datevec: Any) -> datetime:
    """Convert a MATLAB date vector ``[Y, M, D, h, m, s.fff]`` to a naive datetime."""
    values = np.asarray(datevec, dtype=float).ravel()
    if values.size != 6 or not np.all(np.isfinite(values)):
        raise DataValidationError(f"Invalid MATLAB date vector: {datevec!r}")
    year, month, day, hour, minute = (int(v) for v in values[:5])
    return datetime(year, month, day, hour, minute) + timedelta(seconds=float(values[5]))


def _scalar(value: Any) -> float:
    """Return a real scalar, or NaN for empty or genuinely complex values."""
    array = np.asarray(value).ravel()
    if array.size == 0:
        return float("nan")
    item = array[0]
    if np.iscomplexobj(array):
        return float(item.real) if abs(item.imag) <= 1e-12 * max(abs(item.real), 1.0) else np.nan
    return float(item)


@dataclass(frozen=True)
class NASAOperation:
    """One charge, discharge or impedance operation, with raw fields unmodified.

    Attributes
    ----------
    cycle_number
        1-based position in the MATLAB ``cycle`` array.
    type
        ``"charge"``, ``"discharge"`` or ``"impedance"``.
    ambient_temperature_c
        Chamber temperature [degC].
    start_time
        Start of the operation (naive local time).
    data
        Raw measurement fields as NumPy arrays, in source units and sign convention.
    """

    cycle_number: int
    type: OperationType
    ambient_temperature_c: float
    start_time: datetime
    data: Mapping[str, NDArray[Any]] = field(repr=False)

    @property
    def n_samples(self) -> int:
        """Number of time samples (0 for impedance operations)."""
        if self.type == "impedance" or "Time" not in self.data:
            return 0
        return int(np.atleast_1d(self.data["Time"]).size)

    @property
    def reported_capacity_ah(self) -> float:
        """NASA ``Capacity`` field [Ah] (discharge only; NaN otherwise or if missing)."""
        if self.type != "discharge" or "Capacity" not in self.data:
            return float("nan")
        return _scalar(self.data["Capacity"])


@dataclass
class NASABatteryRecord:
    """All operations recorded for one NASA battery.

    Create with :func:`load_nasa_battery`.
    """

    battery_id: str
    operations: list[NASAOperation]
    source: str

    def __len__(self) -> int:
        return len(self.operations)

    def operation(self, cycle_number: int) -> NASAOperation:
        """Return the operation with the given 1-based ``cycle_number``."""
        if not 1 <= cycle_number <= len(self.operations):
            raise IndexError(
                f"cycle_number must be in 1..{len(self.operations)}; got {cycle_number}."
            )
        return self.operations[cycle_number - 1]

    def operations_of_type(self, operation_type: OperationType) -> list[NASAOperation]:
        """All operations of one type, in recording order."""
        return [op for op in self.operations if op.type == operation_type]

    def counts(self) -> dict[str, int]:
        """Number of operations of each type."""
        return {t: len(self.operations_of_type(t)) for t in ("charge", "discharge", "impedance")}

    # ------------------------------------------------------------------ conversion
    def cycling_data(self, cycle_number: int, *, strict: bool = True) -> CyclingData:
        """Convert one charge or discharge operation to :class:`CyclingData`.

        Units are already canonical (s, A, V, degC); the current sign is converted to
        discharge-positive. Validation follows :func:`celltwin.data.from_dataframe`.

        Raises
        ------
        ValueError
            For impedance operations, which hold EIS spectra rather than time series.
        """
        op = self.operation(cycle_number)
        if op.type == "impedance":
            raise ValueError(
                f"Operation {cycle_number} is an impedance (EIS) measurement, not a time "
                "series; use impedance_summary()."
            )
        missing = [name for name in _TIME_SERIES_FIELDS if name not in op.data]
        if missing:
            raise DataValidationError(f"Operation {cycle_number} lacks field(s) {missing}.")
        frame = pd.DataFrame(
            {
                name: np.atleast_1d(np.asarray(op.data[name], dtype=float))
                for name in _TIME_SERIES_FIELDS
            }
        )
        frame["cycle_number"] = float(cycle_number)
        data = from_dataframe(
            frame,
            NASA_COLUMN_MAPPING,
            source=f"{self.source}#cycle{cycle_number}",
            nominal_capacity_ah=NASA_RATED_CAPACITY_AH,
            strict=strict,
        )
        data.metadata.update(
            {
                "dataset": "NASA PCoE Battery Data Set",
                "citation": NASA_CITATION,
                "battery_id": self.battery_id,
                "operation_type": op.type,
                "ambient_temperature_c": op.ambient_temperature_c,
                "start_time": op.start_time.isoformat(),
                "reported_capacity_ah": op.reported_capacity_ah,
            }
        )
        return data

    def iter_cycling_data(
        self, operation_type: Literal["charge", "discharge"], *, strict: bool = False
    ) -> Iterator[CyclingData]:
        """Yield :class:`CyclingData` for every operation of one type.

        ``strict`` defaults to False so that one problematic operation does not stop
        iteration; inspect each item's ``validation`` report.
        """
        for op in self.operations_of_type(operation_type):
            yield self.cycling_data(op.cycle_number, strict=strict)

    # ------------------------------------------------------------------ summaries
    def discharge_summary(self, cutoff_v: float = NASA_CAPACITY_CUTOFF_V) -> pd.DataFrame:
        """Per-discharge statistics, comparing integrated with reported capacity.

        Columns
        -------
        cycle_number, discharge_number, start_time, ambient_temperature_c, n_samples,
        duration_s, median_interval_s, min_voltage_v, reported_capacity_ah (NASA
        ``Capacity``), capacity_to_cutoff_ah (CellTwin trapezoidal integration of the
        imported current up to the first loaded sample below ``cutoff_v``),
        reached_cutoff, total_discharge_ah (integration over the whole operation),
        validation_errors.
        """
        rows = []
        for number, op in enumerate(self.operations_of_type("discharge"), start=1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DataQualityWarning)
                data = self.cycling_data(op.cycle_number, strict=False)
            report = data.validation
            n_errors = len(report.errors) if report is not None else 0
            row: dict[str, Any] = {
                "cycle_number": op.cycle_number,
                "discharge_number": number,
                "start_time": op.start_time,
                "ambient_temperature_c": op.ambient_temperature_c,
                "n_samples": len(data),
                "duration_s": data.duration_s if len(data) else np.nan,
                "median_interval_s": float(np.median(np.diff(data.time_s)))
                if len(data) > 1
                else np.nan,
                "min_voltage_v": float(np.nanmin(data.voltage_v)) if len(data) else np.nan,
                "reported_capacity_ah": op.reported_capacity_ah,
                "capacity_to_cutoff_ah": np.nan,
                "reached_cutoff": False,
                "total_discharge_ah": np.nan,
                "validation_errors": n_errors,
            }
            if n_errors == 0 and len(data) > 1:
                cutoff = discharge_capacity_to_cutoff(
                    data.time_s, data.current_a, data.voltage_v, cutoff_v
                )
                row["capacity_to_cutoff_ah"] = cutoff.capacity_ah
                row["reached_cutoff"] = cutoff.reached_cutoff
                row["total_discharge_ah"] = float(
                    cumulative_throughput_ah(data.time_s, data.current_a)[0][-1]
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def impedance_summary(self) -> pd.DataFrame:
        """Electrolyte (``Re``) and charge-transfer (``Rct``) resistances from EIS.

        These are NASA's own estimates from the impedance spectra, reported as given.
        Non-real or missing values appear as NaN.
        """
        rows = [
            {
                "cycle_number": op.cycle_number,
                "impedance_number": number,
                "start_time": op.start_time,
                "ambient_temperature_c": op.ambient_temperature_c,
                "re_ohm": _scalar(op.data.get("Re", np.nan)),
                "rct_ohm": _scalar(op.data.get("Rct", np.nan)),
            }
            for number, op in enumerate(self.operations_of_type("impedance"), start=1)
        ]
        return pd.DataFrame(rows)


def load_nasa_battery(path: str | Path) -> NASABatteryRecord:
    """Load one ``B00xx.mat`` file from the NASA PCoE Battery Data Set.

    Parameters
    ----------
    path
        Path to the ``.mat`` file.

    Returns
    -------
    NASABatteryRecord
        All operations, with raw fields unmodified. Convert operations with
        :meth:`NASABatteryRecord.cycling_data`.

    Raises
    ------
    DataValidationError
        If the file does not have the expected structure.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    contents = loadmat(path, simplify_cells=True)
    keys = [key for key in contents if not key.startswith("__")]
    if len(keys) != 1:
        raise DataValidationError(
            f"Expected one top-level battery struct in {path.name}; found {keys}."
        )
    battery_id = keys[0]
    record = contents[battery_id]
    if not isinstance(record, dict) or "cycle" not in record:
        raise DataValidationError(f"{path.name}: struct {battery_id!r} has no 'cycle' field.")
    raw_cycles = record["cycle"]
    if isinstance(raw_cycles, dict):  # a single operation is not wrapped in a list
        raw_cycles = [raw_cycles]

    operations = []
    for number, raw in enumerate(raw_cycles, start=1):
        missing = [
            key for key in ("type", "ambient_temperature", "time", "data") if key not in raw
        ]
        if missing:
            raise DataValidationError(f"{path.name}: cycle {number} lacks field(s) {missing}.")
        operation_type = str(raw["type"]).strip().lower()
        if operation_type not in ("charge", "discharge", "impedance"):
            raise DataValidationError(
                f"{path.name}: cycle {number} has unknown type {raw['type']!r}."
            )
        data = raw["data"] if isinstance(raw["data"], dict) else {}
        operations.append(
            NASAOperation(
                cycle_number=number,
                type=operation_type,  # type: ignore[arg-type]
                ambient_temperature_c=_scalar(raw["ambient_temperature"]),
                start_time=matlab_datevec_to_datetime(raw["time"]),
                data={key: np.asarray(value) for key, value in data.items()},
            )
        )
    return NASABatteryRecord(battery_id=battery_id, operations=operations, source=str(path))
