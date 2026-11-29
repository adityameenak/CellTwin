"""Adapter for McMaster University cell-test exports (LG 18650HG2 dataset and same format).

Source, licence and citation
----------------------------
The LG 18650HG2 data were recorded by P. Kollmeyer, M. Naguib and M. Skells at McMaster
University and published on Mendeley Data under **CC BY 4.0**
(:data:`LG_HG2_DATASET_URL`). The dataset asks that any use be appropriately
referenced; cite :data:`LG_HG2_CITATION`. CellTwin does not redistribute the files.

Other McMaster datasets published in the same layout (e.g. the Samsung INR21700 30T
cell) document the same ``.mat`` variables. Only the LG 18650HG2 files have been
verified with this adapter.

File structure (verified against the LG 18650HG2 25 degC files)
---------------------------------------------------------------
Each ``.mat`` file holds one struct ``meas`` with equal-length vectors:

========================  =====================================================
``Time``                  seconds since the start of the file
``TimeStamp``             wall-clock time, ``"MM/DD/YYYY HH:MM:SS AM"``
``Voltage``               terminal voltage [V] (sense leads welded to terminals)
``Current``               current [A], **charge-positive** (discharge negative)
``Ah``, ``Wh``            cycler counters, reset between tests (not imported)
``Power``                 power [W] (not imported)
``Battery_Temp_degC``     case temperature [degC]
========================  =====================================================

File names encode start date and time, a run number, the test and the ambient
temperature, e.g. ``"10-25-18_07.39 549_HPPC_25degC_LGHG2.mat"``. Charge files omit the
temperature and cell (``"10-28-18_11.04 551_Charge1.mat"``).

Repeated timestamps
-------------------
The cycler writes an extra record at most step transitions, so many files contain
consecutive rows with identical ``Time``. Time never decreases in the verified files.
Most repeats are exact duplicates; a few pair two slightly different readings taken at
the same instant. Because CellTwin requires strictly increasing time, the adapter keeps
the **last** row of each run of identical timestamps
(``repeated_timestamps="keep_last"``, the default) and records how many exact and
non-identical rows it dropped in ``metadata["processing"]``. Dropping non-identical
rows also issues a :class:`~celltwin.exceptions.DataQualityWarning`. Pass
``repeated_timestamps="raise"`` to reject such files instead.
"""

from __future__ import annotations

import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.io import loadmat

from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe
from celltwin.exceptions import DataQualityWarning, DataValidationError

LG_HG2_CITATION = (
    'Kollmeyer, P., Naguib, M., Skells, M. (2020). "LG 18650HG2 Li-ion Battery Data", '
    "Mendeley Data, V2, doi: 10.17632/b5mj79w5w9.2"
)
LG_HG2_DATASET_URL = "https://data.mendeley.com/datasets/b5mj79w5w9/2"
LG_HG2_LICENSE = "CC BY 4.0"
LG_HG2_NOMINAL_CAPACITY_AH = 3.0
"""Nominal capacity stated by the dataset (a "3Ah LG HG2 cell")."""

MCMASTER_COLUMN_MAPPING = ColumnMapping(
    time="Time",
    current="Current",
    voltage="Voltage",
    temperature="Battery_Temp_degC",
    current_sign_convention="charge_positive",
)

_FILENAME = re.compile(
    r"^(?P<date>\d{2}-\d{2}-\d{2})_(?P<time>\d{2}\.\d{2}) (?P<run>\d+)_(?P<test>.+?)"
    r"(?:_(?P<temperature>n?\d+degC))?(?:_(?P<cell>[A-Za-z0-9]+))?\.mat$"
)
_MEASUREMENTS = ("Time", "Voltage", "Current", "Battery_Temp_degC")


def parse_test_filename(filename: str) -> dict[str, Any]:
    """Parse a McMaster file name into start time, run, test, temperature and cell.

    Returns
    -------
    dict
        ``start``: datetime from the file name; ``run``: int; ``test``: str (e.g.
        ``"HPPC"``, ``"C20DisCh"``, ``"UDDS"``, ``"Charge3"``);
        ``ambient_temperature_c``: float or None (``n10degC`` is -10 degC);
        ``cell``: str or None.

    Raises
    ------
    ValueError
        If the name does not follow the convention.
    """
    match = _FILENAME.match(Path(filename).name)
    if match is None:
        raise ValueError(f"File name {filename!r} does not follow the McMaster convention.")
    temperature = match["temperature"]
    if temperature is not None:
        value = float(temperature.lstrip("n").removesuffix("degC"))
        temperature_c: float | None = -value if temperature.startswith("n") else value
    else:
        temperature_c = None
    return {
        "start": datetime.strptime(f"{match['date']} {match['time']}", "%m-%d-%y %H.%M"),
        "run": int(match["run"]),
        "test": match["test"],
        "ambient_temperature_c": temperature_c,
        "cell": match["cell"],
    }


def list_tests(directory: str | Path) -> pd.DataFrame:
    """Table of the ``.mat`` test files in ``directory``, in chronological order."""
    rows = []
    for path in sorted(Path(directory).glob("*.mat")):
        try:
            info = parse_test_filename(path.name)
        except ValueError:
            continue
        rows.append({"file": path.name, "path": path, **info})
    if not rows:
        raise FileNotFoundError(f"No McMaster-format .mat files found in {directory}.")
    return pd.DataFrame(rows).sort_values("start", kind="stable").reset_index(drop=True)


def find_test(directory: str | Path, test: str) -> Path:
    """Path of the single file in ``directory`` whose test name equals ``test``."""
    tests = list_tests(directory)
    matches = tests[tests["test"] == test]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one '{test}' file in {directory}; found {len(matches)}. "
            f"Available tests: {sorted(tests['test'])}"
        )
    return Path(matches.iloc[0]["path"])


def _resolve_repeated_timestamps(
    frame: pd.DataFrame, policy: str
) -> tuple[pd.DataFrame, int, int]:
    time = frame["Time"].to_numpy(dtype=float)
    repeated_next = np.concatenate((np.diff(time) == 0.0, [False]))  # row k repeated at k+1
    if not repeated_next.any():
        return frame, 0, 0
    if policy == "raise":
        raise DataValidationError(
            f"{int(repeated_next.sum())} repeated timestamp(s); pass "
            "repeated_timestamps='keep_last' to keep the last row of each repeat."
        )
    values = frame[list(_MEASUREMENTS)].to_numpy(dtype=float)
    rows = np.flatnonzero(repeated_next)
    identical = np.all(
        (values[rows] == values[rows + 1]) | (np.isnan(values[rows]) & np.isnan(values[rows + 1])),
        axis=1,
    )
    kept = frame.loc[~repeated_next].reset_index(drop=True)
    return kept, int(identical.sum()), int((~identical).sum())


def load_mcmaster_test(
    path: str | Path,
    *,
    repeated_timestamps: Literal["keep_last", "raise"] = "keep_last",
    nominal_capacity_ah: float = LG_HG2_NOMINAL_CAPACITY_AH,
    strict: bool = True,
) -> CyclingData:
    """Load one McMaster-format test file as discharge-positive :class:`CyclingData`.

    Parameters
    ----------
    path
        ``.mat`` file containing a ``meas`` struct.
    repeated_timestamps
        ``"keep_last"`` (default) keeps the last row of each run of identical
        timestamps and records the dropped rows in the metadata; ``"raise"`` rejects
        the file.
    nominal_capacity_ah
        Used only to flag implausible currents during validation.
    strict
        Passed to :func:`celltwin.data.from_dataframe`.

    Returns
    -------
    CyclingData
        Metadata include the parsed file name, the start ``TimeStamp``, the dataset
        citation and licence, and the repeated-timestamp handling.
    """
    if repeated_timestamps not in ("keep_last", "raise"):
        raise ValueError("repeated_timestamps must be 'keep_last' or 'raise'.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    contents = loadmat(path, simplify_cells=True)
    meas = contents.get("meas")
    if not isinstance(meas, dict):
        raise DataValidationError(f"{path.name} has no 'meas' struct.")
    missing = [name for name in _MEASUREMENTS if name not in meas]
    if missing:
        raise DataValidationError(f"{path.name}: 'meas' lacks field(s) {missing}.")
    frame = pd.DataFrame(
        {name: np.atleast_1d(np.asarray(meas[name], dtype=float)) for name in _MEASUREMENTS}
    )
    frame, n_identical, n_differing = _resolve_repeated_timestamps(frame, repeated_timestamps)

    data = from_dataframe(
        frame,
        MCMASTER_COLUMN_MAPPING,
        source=str(path),
        nominal_capacity_ah=nominal_capacity_ah,
        strict=strict,
    )
    processing = []
    if n_identical or n_differing:
        processing.append(
            f"repeated timestamps: kept last row of each repeat; dropped {n_identical} exact "
            f"duplicate row(s) and {n_differing} non-identical row(s)"
        )
    if n_differing:
        warnings.warn(
            f"{path.name}: dropped {n_differing} row(s) that shared a timestamp with a "
            "different reading (kept the later reading).",
            DataQualityWarning,
            stacklevel=2,
        )
    timestamps = np.atleast_1d(meas.get("TimeStamp", []))
    try:
        info = parse_test_filename(path.name)
    except ValueError:
        info = {}
    data.metadata.update(
        {
            "dataset": "McMaster cell test (LG 18650HG2 format)",
            "citation": LG_HG2_CITATION,
            "license": LG_HG2_LICENSE,
            "first_timestamp": str(timestamps[0]) if timestamps.size else None,
            "processing": processing,
            **{key: value for key, value in info.items() if key != "start"},
            "file_start": info["start"].isoformat() if "start" in info else None,
        }
    )
    return data
