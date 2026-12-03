"""Adapter for the Stanford INR21700-M50T ageing dataset (Arbin ``.xlsx`` exports).

Format tests use small synthetic workbooks written here; their values are invented.
Tests marked ``real_stanford`` use downloaded files (``datasets/external/stanford_m50t``
or ``$CELLTWIN_STANFORD_DIR``) and are skipped when those are absent.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest

from celltwin import CapacityEstimator, TheveninParameters
from celltwin.data.adapters import (
    STANFORD_M50T_NOMINAL_CAPACITY_AH,
    load_stanford_test,
)
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import DataValidationError

HEADER = [
    "Date_Time",
    "Test_Time(s)",
    "Step_Index",
    "Cycle_Index",
    "Voltage(V)",
    "Current(A)",
    "Aux_Temperature(¡æ)_1",  # the degree sign is garbled in the real files
]


def _letters(column: int) -> str:
    name = ""
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        name = chr(65 + rest) + name
    return name


def write_workbook(path, sheets, *, shared_strings=False, references=True):
    """Minimal ``.xlsx``: ``sheets`` maps a name to rows; None is an empty cell."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    strings: list[str] = []

    def cell(value, row, column):
        reference = f' r="{_letters(column)}{row}"' if references else ""
        if value is None:
            return "" if references else f"<c{reference}/>"
        if isinstance(value, str):
            if shared_strings:
                strings.append(value)
                return f'<c{reference} t="s"><v>{len(strings) - 1}</v></c>'
            return f'<c{reference} t="inlineStr"><is><t>{escape(value)}</t></is></c>'
        return f"<c{reference}><v>{value!r}</v></c>"

    with zipfile.ZipFile(path, "w") as archive:
        listed, relations = [], []
        for index, (name, rows) in enumerate(sheets.items(), start=1):
            body = "".join(
                f'<row r="{r}">' + "".join(cell(v, r, c) for c, v in enumerate(row)) + "</row>"
                for r, row in enumerate(rows, start=1)
            )
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml",
                f'<worksheet xmlns="{main}"><sheetData>{body}</sheetData></worksheet>',
            )
            listed.append(f'<sheet name="{name}" sheetId="{index}" r:id="rId{index}"/>')
            relations.append(
                f'<Relationship Id="rId{index}" Type="{office}/worksheet" '
                f'Target="worksheets/sheet{index}.xml"/>'
            )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{office}"><sheets>{"".join(listed)}</sheets>'
            "</workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{package}">{"".join(relations)}</Relationships>',
        )
        if strings:
            items = "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
            archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{items}</sst>')
    return path


def rows(start, count, current=-1.0):
    """Cycler rows; the cycler's current is negative on discharge."""
    return [
        [44230.5, float(t), 2.0, 1.0, 4.0 - 0.001 * t, current, 23.0]
        for t in range(start, start + count)
    ]


@pytest.mark.parametrize("shared_strings", [False, True])
@pytest.mark.parametrize("references", [True, False])
def test_channel_sheets_are_read_in_order_with_discharge_positive(
    tmp_path, shared_strings, references
):
    path = write_workbook(
        tmp_path / "test.xlsx",
        {
            "Global_Info": [["TEST REPORT"]],
            "RawData_3_1": [["Test_Time(s)", "Voltage(V)"], [0.0, 9.9]],
            "Channel_3_1": [HEADER, *rows(0, 3)],
            "Channel_3_2": [HEADER, *rows(3, 2, current=0.5)],
        },
        shared_strings=shared_strings,
        references=references,
    )
    data = load_stanford_test(path)
    np.testing.assert_array_equal(data.time_s, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(data.current_a, [1, 1, 1, -0.5, -0.5])
    np.testing.assert_allclose(data.voltage_v, 4.0 - 0.001 * np.arange(5))
    np.testing.assert_array_equal(data.temperature_c, [23.0] * 5)
    np.testing.assert_array_equal(data.cycle_number, [1] * 5)
    assert data.metadata["license"] == "CC BY 4.0"
    assert "Pozzato" in data.metadata["citation"]
    assert data.metadata["sheets"] == ["Channel_3_1", "Channel_3_2"]


def test_empty_cells_stay_missing(tmp_path):
    body = rows(0, 4)
    body[1][4] = None  # voltage
    body[3][6] = None  # temperature, the last column
    path = write_workbook(tmp_path / "gap.xlsx", {"Channel_1": [HEADER, *body]})
    data = load_stanford_test(path, strict=False)
    assert np.isnan(data.voltage_v[1])
    assert np.isnan(data.temperature_c[3])
    assert len(data) == 4


@pytest.mark.parametrize(
    ("sheets", "message"),
    [
        ({"Global_Info": [["x"]]}, "no 'Channel' sheet"),
        ({"Channel_1": [HEADER[:4], [1.0, 0.0, 1.0, 1.0]]}, "lacks column"),
        ({"Channel_1": [HEADER]}, "no data"),
        (
            {"Channel_1": [HEADER, *rows(0, 2)], "Channel_2": [HEADER[::-1], *rows(2, 2)]},
            "different columns",
        ),
    ],
)
def test_unexpected_layouts_are_rejected(tmp_path, sheets, message):
    path = write_workbook(tmp_path / "bad.xlsx", sheets)
    with pytest.raises(DataValidationError, match=message):
        load_stanford_test(path)


def test_unreadable_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_stanford_test(tmp_path / "absent.xlsx")
    truncated = tmp_path / "cut.xlsx"
    truncated.write_bytes(b"PK\x03\x04 not a whole workbook")
    with pytest.raises(DataValidationError, match="not a readable"):
        load_stanford_test(truncated)


# --- downloaded files ----------------------------------------------------------------

REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.environ.get("CELLTWIN_STANFORD_DIR", REPOSITORY / "datasets/external/stanford_m50t")
)
CAPACITY = "Capacity_test/INR21700_M50T_T23_Aging_0_05C_G1_Channel_3.xlsx"
HPPC = "HPPC_test/INR21700_M50T_T23_Aging_HPPC_G1_Channel_3.xlsx"
FILES = [
    ROOT / "diagnostic_tests" / d / f for d in ("Diag_1", "Diag_11") for f in (CAPACITY, HPPC)
]
real_stanford = pytest.mark.skipif(
    not all(path.is_file() for path in FILES), reason="Stanford files not downloaded"
)
ALL_FILES = [
    (
        ROOT / "diagnostic_tests" / f"Diag_{k}" / CAPACITY,
        ROOT / "diagnostic_tests" / f"Diag_{k}" / HPPC,
    )
    for k in range(1, 12)
]
real_stanford_all = pytest.mark.skipif(
    not all(path.is_file() for pair in ALL_FILES for path in pair),
    reason="Not all eleven Stanford check-ups downloaded",
)


def c20_discharge(path):
    data = load_stanford_test(path)
    return pseudo_ocv_from_low_rate_test(
        data.time_s, data.current_a, data.voltage_v, method="discharge"
    )


def estimate_capacity(path, curve):
    data = load_stanford_test(path)
    nominal = STANFORD_M50T_NOMINAL_CAPACITY_AH
    estimator = CapacityEstimator(
        TheveninParameters(0.03, 0.02, 1500.0, nominal), curve, prior_std_ah=1.0
    )
    for sample in zip(data.time_s, data.current_a, data.voltage_v, strict=True):
        estimator.step(*map(float, sample))
    estimator.finalize()
    return estimator.estimate()


@real_stanford
def test_real_capacity_estimate_follows_the_aged_cell():
    """Regression of the numbers in docs/datasets/stanford_m50t.md."""
    new_c20, new_hppc, aged_c20, aged_hppc = FILES
    new, aged = c20_discharge(new_c20), c20_discharge(aged_c20)
    assert new.discharge_capacity_ah == pytest.approx(4.903, abs=0.001)
    assert aged.discharge_capacity_ah == pytest.approx(4.600, abs=0.001)
    assert estimate_capacity(new_hppc, new.curve).capacity_ah == pytest.approx(4.883, abs=0.001)
    estimate = estimate_capacity(aged_hppc, new.curve)
    assert estimate.capacity_ah == pytest.approx(4.530, abs=0.001)
    assert estimate.std_ah == pytest.approx(0.145, abs=0.001)


@real_stanford_all
def test_real_capacity_over_all_check_ups():
    """Regression of the table in docs/datasets/stanford_m50t.md."""
    new = c20_discharge(ALL_FILES[0][0])
    measured = [c20_discharge(c20).discharge_capacity_ah for c20, _ in ALL_FILES]
    estimated = [estimate_capacity(hppc, new.curve).capacity_ah for _, hppc in ALL_FILES]
    assert measured == pytest.approx(
        [4.903, 4.838, 4.774, 4.722, 4.706, 4.700, 4.683, 4.660, 4.644, 4.624, 4.600], abs=0.001
    )
    assert estimated == pytest.approx(
        [4.883, 4.819, 4.663, 4.595, 4.592, 4.598, 4.582, 4.558, 4.514, 4.537, 4.530], abs=0.001
    )


@real_stanford
@pytest.mark.filterwarnings(
    "ignore::celltwin.exceptions.CellTwinWarning"
)  # weak fit, noted in docs
def test_real_tracker_with_a_hysteresis_model(monkeypatch):
    """Regression of the tracker numbers in docs/datasets/stanford_m50t.md."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "examples"))
    example = pytest.importorskip("stanford_aged_resistance")
    new_c20, new_hppc, _, aged_hppc = FILES
    new, aged = (example.pulse_test(load_stanford_test(path)) for path in (new_hppc, aged_hppc))
    cell, noise, _, _ = example.calibrate(
        new, c20_discharge(new_c20), example.STRUCTURES["hysteresis"]
    )
    first, last = (example.track(cell, noise, data) for data in (new, aged))
    # capacity reads high here, although without hysteresis the same records read low
    assert first["capacity_ah"] == pytest.approx(4.968, abs=0.003)
    assert last["capacity_ah"] == pytest.approx(4.813, abs=0.003)
    assert last["factor"] / first["factor"] == pytest.approx(0.926, abs=0.003)
    ratios = example.pulse_resistances(aged).r_1s_ohm / example.pulse_resistances(new).r_1s_ohm
    assert ratios.median() == pytest.approx(0.870, abs=0.002)
