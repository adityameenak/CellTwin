"""Data import, unit conversion, sign convention and validation."""

import warnings

import numpy as np
import pandas as pd
import pytest

from celltwin.data import ColumnMapping, CyclingData, from_dataframe, load_csv
from celltwin.data.validation import Severity, validate_cycling_frame
from celltwin.exceptions import DataQualityWarning, DataValidationError


def _vendor_frame() -> pd.DataFrame:
    """A cycler export with vendor column names, mA, ms, kelvin, charge-positive."""
    return pd.DataFrame(
        {
            "Test_Time(ms)": [0.0, 1000.0, 2000.0, 3000.0],
            "Current(mA)": [0.0, -1500.0, -1500.0, 0.0],  # charge-positive: these are discharge
            "Voltage(mV)": [3700.0, 3650.0, 3640.0, 3680.0],
            "Temp(K)": [298.15, 298.65, 299.15, 299.15],
            "Cycle": [1, 1, 1, 1],
            "DChg_Cap(mAh)": [0.0, 0.42, 0.83, 1.25],
        }
    )


def _vendor_mapping() -> ColumnMapping:
    return ColumnMapping(
        time="Test_Time(ms)",
        current="Current(mA)",
        voltage="Voltage(mV)",
        temperature="Temp(K)",
        cycle_number="Cycle",
        discharge_capacity="DChg_Cap(mAh)",
        time_unit="ms",
        current_unit="mA",
        voltage_unit="mV",
        temperature_unit="K",
        capacity_unit="mAh",
        current_sign_convention="charge_positive",
    )


def test_column_mapping_units_and_sign_conversion():
    data = from_dataframe(_vendor_frame(), _vendor_mapping())
    np.testing.assert_allclose(data.time_s, [0.0, 1.0, 2.0, 3.0])
    # charge-positive source negated: negative source current is discharge (+) internally
    np.testing.assert_allclose(data.current_a, [0.0, 1.5, 1.5, 0.0])
    np.testing.assert_allclose(data.voltage_v, [3.70, 3.65, 3.64, 3.68])
    np.testing.assert_allclose(data.temperature_c, [25.0, 25.5, 26.0, 26.0])
    np.testing.assert_allclose(data.frame["discharge_capacity_ah"], [0.0, 4.2e-4, 8.3e-4, 1.25e-3])
    assert data.metadata["current_sign_flipped_on_import"] is True
    assert data.metadata["current_sign_convention"] == "discharge_positive"
    assert data.validation is not None
    assert data.validation.is_valid


def test_load_csv_roundtrip(tmp_path):
    original = CyclingData.from_arrays(
        [0.0, 1.0, 2.5], [1.0, 1.0, 0.0], [3.9, 3.88, 3.95], temperature_c=[25.0, 25.0, 25.1]
    )
    path = original.to_csv(tmp_path / "data.csv")
    loaded = load_csv(path)
    pd.testing.assert_frame_equal(loaded.frame, original.frame)
    assert loaded.source == str(path)


def test_load_csv_with_mapping_and_separator(tmp_path):
    path = tmp_path / "vendor.csv"
    _vendor_frame().to_csv(path, sep=";", index=False)
    data = load_csv(path, _vendor_mapping(), sep=";")
    assert len(data) == 4


def test_datetime_timestamps_converted_to_elapsed_seconds():
    frame = pd.DataFrame(
        {
            "stamp": ["2024-01-01 10:00:00", "2024-01-01 10:00:01.5", "2024-01-01 10:01:00"],
            "I": [0.0, 1.0, 1.0],
            "V": [3.7, 3.6, 3.6],
        }
    )
    mapping = ColumnMapping(time="stamp", current="I", voltage="V", time_unit="datetime")
    np.testing.assert_allclose(from_dataframe(frame, mapping).time_s, [0.0, 1.5, 60.0])


def test_missing_source_column_lists_available_columns():
    with pytest.raises(DataValidationError, match="Available columns"):
        from_dataframe(pd.DataFrame({"t": [0, 1], "I": [0, 0]}))


def test_invalid_mapping_units_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        ColumnMapping(current_unit="kA")
    with pytest.raises(ValueError, match="current_sign_convention"):
        ColumnMapping(current_sign_convention="positive")  # type: ignore[arg-type]


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_csv("does-not-exist.csv")


# ---------------------------------------------------------------------- validation
def _frame(**overrides) -> pd.DataFrame:
    base = {
        "time_s": [0.0, 1.0, 2.0, 3.0, 4.0],
        "current_a": [0.0, 1.0, 1.0, 1.0, 0.0],
        "voltage_v": [3.7, 3.6, 3.59, 3.58, 3.65],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_clean_frame_has_no_issues():
    report = validate_cycling_frame(_frame())
    assert report.is_valid
    assert not report.issues


def test_missing_current_is_error_and_never_filled():
    frame = _frame(current_a=[0.0, np.nan, 1.0, 1.0, 0.0])
    with pytest.raises(DataValidationError, match="missing_values"):
        from_dataframe(frame)
    with pytest.warns(DataQualityWarning):
        data = from_dataframe(frame, strict=False)
    assert np.isnan(data.current_a[1])  # kept, not interpolated
    assert len(data) == 5  # nothing dropped


def test_missing_voltage_is_warning():
    report = validate_cycling_frame(_frame(voltage_v=[3.7, np.nan, 3.59, 3.58, 3.65]))
    assert report.is_valid
    [issue] = report.warnings
    assert issue.code == "missing_values"
    assert issue.example_rows == (1,)


def test_duplicate_timestamps_and_rows():
    frame = pd.concat([_frame(), _frame().iloc[[2]]], ignore_index=True).sort_values(
        "time_s", kind="stable"
    )
    frame = frame.reset_index(drop=True)
    report = validate_cycling_frame(frame)
    assert report.has("duplicate_rows")
    assert report.has("duplicate_timestamps")
    assert not report.is_valid


def test_non_monotonic_time_is_error():
    report = validate_cycling_frame(_frame(time_s=[0.0, 1.0, 2.0, 1.5, 4.0]))
    issue = next(i for i in report.errors if i.code == "non_monotonic_time")
    assert issue.example_rows == (3,)


def test_time_gap_is_info():
    report = validate_cycling_frame(_frame(time_s=[0.0, 1.0, 2.0, 3.0, 500.0]))
    assert report.is_valid
    assert report.infos[0].code == "time_gap"


def test_out_of_range_values_flagged():
    report = validate_cycling_frame(
        _frame(voltage_v=[3700.0] * 5, current_a=[0.0, 80.0, 1.0, 1.0, 0.0]),
        nominal_capacity_ah=2.0,
    )
    codes = {issue.code for issue in report.warnings}
    assert {"voltage_out_of_range", "implausible_current"} <= codes


def test_unparseable_values_reported():
    frame = _frame()
    frame["voltage_v"] = ["3.7", "3.6", "bad", "3.58", "3.65"]
    with pytest.warns(DataQualityWarning):
        data = from_dataframe(frame)
    assert data.validation.has("unparseable_values")
    assert np.isnan(data.voltage_v[2])


def test_report_summary_lists_issue_severity():
    report = validate_cycling_frame(_frame(time_s=[0.0, 1.0, 1.0, 3.0, 4.0]))
    assert "ERROR" in report.summary()
    assert report.errors[0].severity is Severity.ERROR


def test_from_arrays_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="equal length"):
        CyclingData.from_arrays([0.0, 1.0], [0.0], [3.7, 3.7])


def test_content_hash_detects_identical_data():
    a = CyclingData.from_arrays([0.0, 1.0], [0.0, 1.0], [3.7, 3.6])
    b = CyclingData.from_arrays([0.0, 1.0], [0.0, 1.0], [3.7, 3.6])
    c = CyclingData.from_arrays([0.0, 1.0], [0.0, 1.0], [3.7, 3.61])
    assert a.content_hash() == b.content_hash() != c.content_hash()


def test_select_cycles_and_slice_time():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = CyclingData.from_arrays(
            [0.0, 1.0, 2.0, 3.0], [1.0, 1.0, -1.0, -1.0], [3.7] * 4, cycle_number=[1, 1, 2, 2]
        )
    assert len(data.select_cycles(2)) == 2
    assert len(data.slice_time(0.5, 2.5)) == 2
    with pytest.raises(ValueError, match="No samples"):
        data.select_cycles(5)
