"""NASA PCoE Battery Data Set adapter.

Most tests use a small synthetic ``.mat`` file that reproduces the *structure* of the
NASA files (a struct array ``cycle`` with type/ambient_temperature/time/data fields).
Its values are invented. Tests marked ``real_nasa`` run against the actual files when
they are present (``datasets/external/nasa/raw/FY08Q4`` or ``$CELLTWIN_NASA_DIR``) and
are skipped otherwise.
"""

from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from celltwin.data import cycle_statistics, discharge_capacity_to_cutoff
from celltwin.data.adapters import (
    NASA_CITATION,
    load_nasa_battery,
    matlab_datevec_to_datetime,
)
from celltwin.exceptions import DataQualityWarning, DataValidationError

REPOSITORY = Path(__file__).resolve().parents[1]
REAL_NASA_DIR = Path(
    os.environ.get("CELLTWIN_NASA_DIR", REPOSITORY / "datasets/external/nasa/raw/FY08Q4")
)


def _nasa_capacity_reference(time, current_charge_positive, voltage, cutoff=2.7):
    """Independent re-implementation of NASA's Capacity convention (plain NumPy)."""
    discharge = np.clip(-current_charge_positive, 0.0, None)
    below = np.flatnonzero((voltage < cutoff) & (discharge > 1e-3))
    end = below[0] if below.size else time.size - 1
    return np.trapezoid(discharge[: end + 1], time[: end + 1]) / 3600.0


def _charge(start):
    t = np.arange(0.0, 3000.0, 15.0)
    return {
        "type": "charge",
        "ambient_temperature": 24.0,
        "time": np.array(start, dtype=float),
        "data": {
            "Voltage_measured": np.linspace(3.5, 4.2, t.size),
            "Current_measured": np.full(t.size, 1.5),  # charge-positive source
            "Temperature_measured": np.full(t.size, 25.0),
            "Current_charge": np.full(t.size, 1.5),
            "Voltage_charge": np.linspace(3.6, 4.3, t.size),
            "Time": t,
        },
    }


def _discharge(start, capacity=None, end_voltage=2.5):
    """Discharge operation; ``capacity=None`` computes it with NASA's convention."""
    t = np.concatenate(([0.0], np.arange(10.0, 3610.0, 17.0)))
    current = np.concatenate(([0.0], np.full(t.size - 1, -2.0)))  # discharge negative
    voltage = np.concatenate(([4.19], np.linspace(4.0, end_voltage, t.size - 1)))
    reported = _nasa_capacity_reference(t, current, voltage) if capacity is None else capacity
    return {
        "type": "discharge",
        "ambient_temperature": 24.0,
        "time": np.array(start, dtype=float),
        "data": {
            "Voltage_measured": voltage,
            "Current_measured": current,
            "Temperature_measured": np.linspace(24.0, 36.0, t.size),
            "Current_load": np.full(t.size, -0.0006),
            "Voltage_load": np.zeros(t.size),
            "Time": t,
            "Capacity": reported,
        },
    }


def _impedance(start, re, rct):
    spectrum = np.array([0.07 - 0.001j, 0.068 - 0.002j])
    return {
        "type": "impedance",
        "ambient_temperature": 24.0,
        "time": np.array(start, dtype=float),
        "data": {
            "Sense_current": spectrum,
            "Battery_current": spectrum,
            "Current_ratio": spectrum,
            "Battery_impedance": spectrum,
            "Rectified_Impedance": spectrum,
            "Re": re,
            "Rct": rct,
        },
    }


def _write_mat(path: Path, operations: list[dict], battery_id: str = "B9999") -> Path:
    dtype = [("type", "O"), ("ambient_temperature", "O"), ("time", "O"), ("data", "O")]
    cycles = np.empty((1, len(operations)), dtype=dtype)
    for k, op in enumerate(operations):
        cycles[0, k] = (op["type"], op["ambient_temperature"], op["time"], op["data"])
    savemat(path, {battery_id: {"cycle": cycles}})
    return path


@pytest.fixture
def nasa_like_file(tmp_path) -> Path:
    operations = [
        _charge([2008, 4, 2, 13, 8, 17.921]),
        _discharge([2008, 4, 2, 15, 25, 41.593]),
        _impedance([2008, 4, 2, 16, 30, 0.0], re=0.0447, rct=0.0695),
        _charge([2008, 4, 3, 9, 0, 0.0]),
        _discharge([2008, 4, 3, 11, 0, 0.0], capacity=np.array([])),  # missing Capacity
        _impedance([2008, 4, 3, 12, 0, 0.0], re=0.05 - 0.03j, rct=0.05 + 0.03j),  # failed fit
    ]
    return _write_mat(tmp_path / "B9999.mat", operations)


def test_structure_and_metadata(nasa_like_file):
    record = load_nasa_battery(nasa_like_file)
    assert record.battery_id == "B9999"
    assert record.counts() == {"charge": 2, "discharge": 2, "impedance": 2}
    first = record.operation(1)
    assert first.type == "charge"
    assert first.start_time == datetime(2008, 4, 2, 13, 8, 17, 921000)
    assert record.operation(2).ambient_temperature_c == 24.0
    with pytest.raises(IndexError):
        record.operation(7)


def test_discharge_converted_to_discharge_positive(nasa_like_file):
    record = load_nasa_battery(nasa_like_file)
    data = record.cycling_data(2)
    assert np.median(data.current_a) == pytest.approx(2.0)  # source was -2.0 A
    assert data.metadata["current_sign_flipped_on_import"] is True
    assert data.metadata["operation_type"] == "discharge"
    assert data.metadata["citation"] == NASA_CITATION
    np.testing.assert_array_equal(data.cycle_number, 2.0)
    assert data.validation.is_valid
    raw = record.operation(2).data
    np.testing.assert_allclose(data.voltage_v, raw["Voltage_measured"])  # no other changes
    np.testing.assert_allclose(data.time_s, raw["Time"])


def test_charge_is_negative_current(nasa_like_file):
    data = load_nasa_battery(nasa_like_file).cycling_data(1)
    assert np.all(data.current_a < 0)
    assert cycle_statistics(data)["charge_capacity_ah"].iloc[0] > 0


def test_impedance_operations_are_not_time_series(nasa_like_file):
    with pytest.raises(ValueError, match="impedance"):
        load_nasa_battery(nasa_like_file).cycling_data(3)


def test_discharge_summary_reproduces_reported_capacity(nasa_like_file):
    summary = load_nasa_battery(nasa_like_file).discharge_summary()
    assert list(summary["cycle_number"]) == [2, 5]
    first = summary.iloc[0]
    assert first.reached_cutoff
    assert first.capacity_to_cutoff_ah == pytest.approx(first.reported_capacity_ah, rel=1e-12)
    assert first.total_discharge_ah > first.capacity_to_cutoff_ah  # discharged below 2.7 V
    assert np.isnan(summary.iloc[1].reported_capacity_ah)  # missing value kept missing
    assert summary.iloc[1].capacity_to_cutoff_ah > 0


def test_impedance_summary_rejects_complex_fits(nasa_like_file):
    summary = load_nasa_battery(nasa_like_file).impedance_summary()
    assert summary.iloc[0].re_ohm == pytest.approx(0.0447)
    assert summary.iloc[0].rct_ohm == pytest.approx(0.0695)
    assert np.isnan(summary.iloc[1].re_ohm)
    assert np.isnan(summary.iloc[1].rct_ohm)


def test_missing_current_is_reported_not_filled(tmp_path):
    op = _charge([2008, 1, 1, 0, 0, 0.0])
    op["data"]["Current_measured"][3] = np.nan
    record = load_nasa_battery(_write_mat(tmp_path / "B9998.mat", [op], "B9998"))
    with pytest.raises(DataValidationError, match="missing_values"):
        record.cycling_data(1)
    with pytest.warns(DataQualityWarning):
        data = record.cycling_data(1, strict=False)
    assert np.isnan(data.current_a[3])
    assert len(data) == op["data"]["Time"].size


def test_single_operation_file(tmp_path):
    path = _write_mat(tmp_path / "B9997.mat", [_discharge([2008, 1, 1, 0, 0, 0.0])], "B9997")
    record = load_nasa_battery(path)
    assert record.counts()["discharge"] == 1


def test_invalid_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_nasa_battery(tmp_path / "missing.mat")
    savemat(tmp_path / "bad.mat", {"B1": {"not_cycle": 1}})
    with pytest.raises(DataValidationError, match="no 'cycle'"):
        load_nasa_battery(tmp_path / "bad.mat")
    savemat(tmp_path / "two.mat", {"B1": {"cycle": 1}, "B2": {"cycle": 2}})
    with pytest.raises(DataValidationError, match="one top-level"):
        load_nasa_battery(tmp_path / "two.mat")


def test_datevec_conversion():
    assert matlab_datevec_to_datetime([2008, 4, 2, 15, 25, 41.5]) == datetime(
        2008, 4, 2, 15, 25, 41, 500000
    )
    with pytest.raises(DataValidationError):
        matlab_datevec_to_datetime([2008, 4, 2])


def test_capacity_to_cutoff_ignores_rest_recovery():
    time = np.arange(0.0, 50.0, 10.0)
    current = np.array([2.0, 0.0, 2.0, 2.0, 2.0])
    voltage = np.array([3.0, 2.6, 2.8, 2.6, 2.5])  # 2.6 V at rest must not trigger
    result = discharge_capacity_to_cutoff(time, current, voltage, cutoff_v=2.7)
    assert result.reached_cutoff
    assert result.end_index == 3
    assert result.capacity_ah == pytest.approx((10 + 10 + 20) / 3600.0)  # trapezoid to idx 3


# ---------------------------------------------------------------------- real data
real_nasa = pytest.mark.skipif(
    not (REAL_NASA_DIR / "B0005.mat").is_file(),
    reason="NASA Battery Data Set not downloaded (see docs/datasets/nasa.md)",
)


@real_nasa
def test_real_b0005_structure_and_sign():
    record = load_nasa_battery(REAL_NASA_DIR / "B0005.mat")
    assert record.counts() == {"charge": 170, "discharge": 168, "impedance": 278}
    discharge = record.cycling_data(record.operations_of_type("discharge")[0].cycle_number)
    assert np.median(discharge.current_a) == pytest.approx(2.0, rel=0.02)


@real_nasa
@pytest.mark.parametrize("battery", ["B0005", "B0006", "B0007", "B0018"])
def test_real_integrated_capacity_matches_nasa(battery):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        summary = load_nasa_battery(REAL_NASA_DIR / f"{battery}.mat").discharge_summary()
    valid = summary[summary.reported_capacity_ah > 0]
    relative = (valid.capacity_to_cutoff_ah / valid.reported_capacity_ah - 1).abs()
    assert len(valid) == len(summary)
    assert relative.max() < 1e-4
