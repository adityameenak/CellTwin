"""Adapter for the Stanford INR21700-M50T ageing dataset (Arbin ``.xlsx`` exports).

Source, licence and citation
----------------------------
Ten LG INR21700-M50T cells aged with a driving profile and periodically characterized,
published on OSF by the Stanford Energy Control Lab
(:data:`STANFORD_M50T_DATASET_URL`). The OSF project is marked **CC BY 4.0**; cite
:data:`STANFORD_M50T_CITATION`. CellTwin does not redistribute the files.

File structure (verified on cell G1 files of check-ups 1 and 11 and one ageing record)
-------------------------------------------------------------------------------------
Each workbook has information sheets and one or more ``Channel_*`` sheets with the
logged samples, of which these columns are read:

=========================  ======================================================
``Test_Time(s)``           seconds since the start of the test
``Voltage(V)``             terminal voltage [V]
``Current(A)``             current [A], **charge-positive** (discharge negative)
``Aux_Temperature(..)_1``  cell surface temperature [degC], optional
``Cycle_Index``            cycler cycle counter, optional
=========================  ======================================================

The degree sign in the temperature column's name is garbled in the files, so the column
is found by its ``Aux_Temperature`` prefix. ``Channel_*`` sheets are read in workbook
order. Empty cells stay missing; nothing is filled, dropped or reordered.

The ``.xlsx`` files are read with the standard library, so no spreadsheet package is
needed. Large records take a while: tens of seconds for a few hundred thousand rows.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError, iterparse

import pandas as pd

from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe
from celltwin.exceptions import DataValidationError

STANFORD_M50T_CITATION = (
    'Pozzato, G., Allam, A., Onori, S. (2022). "Lithium-ion battery aging dataset based '
    'on electric vehicle real-driving profiles", Data in Brief 41, 107995, '
    "doi: 10.1016/j.dib.2022.107995"
)
STANFORD_M50T_DATASET_URL = "https://osf.io/qsabn/?view_only=2a03b6c78ef14922a3e244f3d549de78"
"""The link published with the data article."""
STANFORD_M50T_LICENSE = "CC BY 4.0"
STANFORD_M50T_NOMINAL_CAPACITY_AH = 4.85

_TIME, _VOLTAGE, _CURRENT = "Test_Time(s)", "Voltage(V)", "Current(A)"
_CYCLE, _TEMPERATURE_PREFIX = "Cycle_Index", "Aux_Temperature"
_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELATION_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _sheet_members(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    """``(sheet name, archive member)`` in workbook order."""
    targets = {}
    with archive.open("xl/_rels/workbook.xml.rels") as stream:
        for _, element in iterparse(stream):
            if element.tag.endswith("Relationship"):
                target = element.attrib["Target"].lstrip("/")
                targets[element.attrib["Id"]] = (
                    target if target.startswith("xl/") else f"xl/{target}"
                )
    with archive.open("xl/workbook.xml") as stream:
        return [
            (element.attrib["name"], targets[element.attrib[_RELATION_ID]])
            for _, element in iterparse(stream)
            if element.tag == f"{_MAIN}sheet"
        ]


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    strings = []
    with archive.open("xl/sharedStrings.xml") as stream:
        for _, element in iterparse(stream):
            if element.tag == f"{_MAIN}si":
                strings.append("".join(t.text or "" for t in element.iter(f"{_MAIN}t")))
                element.clear()
    return strings


def _column_index(reference: str) -> int:
    match = re.match(r"[A-Z]+", reference)
    if match is None:
        raise DataValidationError(f"Invalid cell reference {reference!r}.")
    index = 0
    for letter in match.group():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _cell_value(cell: Any, strings: list[str]) -> float | str | None:
    kind = cell.get("t")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(f"{_MAIN}t"))
    value = cell.find(f"{_MAIN}v")
    if value is None or value.text is None:
        return None
    if kind == "s":
        return strings[int(value.text)]
    if kind in ("str", "e"):  # formula text or error code: left for validation to report
        return str(value.text)
    return float(value.text)


def _rows(
    archive: zipfile.ZipFile, member: str, strings: list[str]
) -> Iterator[dict[int, float | str | None]]:
    """Each row as ``{column index: value}``; empty cells may be absent."""
    with archive.open(member) as stream:
        for _, element in iterparse(stream):
            if element.tag != f"{_MAIN}row":
                continue
            row = {}
            position = -1
            for cell in element.findall(f"{_MAIN}c"):
                reference = cell.get("r")  # optional: without it cells are consecutive
                position = position + 1 if reference is None else _column_index(reference)
                row[position] = _cell_value(cell, strings)
            element.clear()
            yield row


def _read_channel_sheets(path: Path) -> tuple[pd.DataFrame, list[str]]:
    with zipfile.ZipFile(path) as archive:
        members = [(n, m) for n, m in _sheet_members(archive) if n.startswith("Channel")]
        if not members:
            raise DataValidationError(f"{path.name} has no 'Channel' sheet.")
        strings = _shared_strings(archive)
        header: list[str] | None = None
        columns: dict[str, list[float | str | None]] = {}
        wanted: dict[int, str] = {}
        for name, member in members:
            rows = _rows(archive, member, strings)
            first = next(rows, {})
            names = [str(first[k]) for k in sorted(first)]
            if header is None:
                header = names
                positions = {str(value): index for index, value in first.items()}
                missing = [c for c in (_TIME, _VOLTAGE, _CURRENT) if c not in positions]
                if missing:
                    raise DataValidationError(
                        f"{path.name}: sheet {name} lacks column(s) {missing}."
                    )
                keep = [_TIME, _VOLTAGE, _CURRENT]
                keep += [_CYCLE] if _CYCLE in positions else []
                keep += [c for c in positions if c.startswith(_TEMPERATURE_PREFIX)][:1]
                wanted = {positions[c]: c for c in keep}
                columns = {c: [] for c in keep}
            elif names != header:
                raise DataValidationError(f"{path.name}: sheet {name} has different columns.")
            for row in rows:
                for index, column in wanted.items():
                    columns[column].append(row.get(index))
    return pd.DataFrame(columns), [name for name, _ in members]


def load_stanford_test(
    path: str | Path,
    *,
    nominal_capacity_ah: float = STANFORD_M50T_NOMINAL_CAPACITY_AH,
    strict: bool = True,
) -> CyclingData:
    """Load one workbook of the dataset as discharge-positive :class:`CyclingData`.

    Parameters
    ----------
    path
        Capacity, HPPC or cycling ``.xlsx`` file (not the EIS files).
    nominal_capacity_ah
        Used only to flag implausible currents during validation.
    strict
        Passed to :func:`celltwin.data.from_dataframe`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    try:
        frame, sheets = _read_channel_sheets(path)
    except (zipfile.BadZipFile, ParseError, KeyError, IndexError) as error:
        raise DataValidationError(
            f"{path.name} is not a readable .xlsx workbook: {error}"
        ) from error
    if frame.empty:
        raise DataValidationError(f"{path.name}: the 'Channel' sheet(s) hold no data.")
    temperature = next((c for c in frame.columns if c.startswith(_TEMPERATURE_PREFIX)), None)
    mapping = ColumnMapping(
        time=_TIME,
        current=_CURRENT,
        voltage=_VOLTAGE,
        temperature=temperature,
        cycle_number=_CYCLE if _CYCLE in frame.columns else None,
        current_sign_convention="charge_positive",
    )
    data = from_dataframe(
        frame, mapping, source=str(path), nominal_capacity_ah=nominal_capacity_ah, strict=strict
    )
    data.metadata.update(
        {
            "dataset": "Stanford INR21700-M50T ageing dataset",
            "citation": STANFORD_M50T_CITATION,
            "license": STANFORD_M50T_LICENSE,
            "sheets": sheets,
        }
    )
    return data
