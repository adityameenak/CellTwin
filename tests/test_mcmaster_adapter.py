"""McMaster (LG 18650HG2 format) adapter and pseudo-OCV extraction.

Adapter tests use small synthetic ``.mat`` files reproducing the ``meas`` struct layout;
their values are invented. Tests marked ``real_lg`` use the downloaded 25 degC files
(``datasets/external/kollmeyer_lg_hg2/25degC`` or ``$CELLTWIN_LG_HG2_DIR``) and are
skipped when absent.
"""

from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from celltwin.data.adapters import (
    LG_HG2_CITATION,
    find_test,
    list_tests,
    load_mcmaster_test,
    parse_test_filename,
)
from celltwin.data.synthetic import synthetic_ocv
from celltwin.estimation import pseudo_ocv_from_low_rate_test
from celltwin.exceptions import DataQualityWarning, DataValidationError

REPOSITORY = Path(__file__).resolve().parents[1]
REAL_LG_DIR = Path(
    os.environ.get("CELLTWIN_LG_HG2_DIR", REPOSITORY / "datasets/external/kollmeyer_lg_hg2/25degC")
)


def _write_meas(path: Path, time, current, voltage, temperature=None) -> Path:
    n = len(time)
    meas = {
        "Time": np.asarray(time, float),
        "TimeStamp": np.array(["10/25/2018 7:39:39 AM"] * n, dtype=object),
        "Voltage": np.asarray(voltage, float),
        "Current": np.asarray(current, float),
        "Ah": np.zeros(n),
        "Wh": np.zeros(n),
        "Power": np.asarray(voltage, float) * np.asarray(current, float),
        "Battery_Temp_degC": np.full(n, 24.0) if temperature is None else temperature,
    }
    savemat(path, {"meas": meas})
    return path


@pytest.fixture
def pulse_file(tmp_path) -> Path:
    # charge-positive source: a -3 A discharge pulse; rows 2/3 exact duplicate,
    # rows 6/7 share a timestamp with different current readings
    time = [0.0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5, 0.5, 0.6]
    current = [0.0, 0.0, -3.0, -3.0, -3.0, -3.0, -2.9985, -3.0011, 0.0]
    voltage = [4.18, 4.18, 4.14, 4.14, 4.13, 4.12, 4.11, 4.11, 4.15]
    return _write_meas(
        tmp_path / "10-25-18_07.39 549_HPPC_25degC_LGHG2.mat", time, current, voltage
    )


def test_filename_parsing():
    info = parse_test_filename("10-28-18_13.10 551_Cap_1C_25degC_LGHG2.mat")
    assert info == {
        "start": datetime(2018, 10, 28, 13, 10),
        "run": 551,
        "test": "Cap_1C",
        "ambient_temperature_c": 25.0,
        "cell": "LGHG2",
    }
    charge = parse_test_filename("10-28-18_11.04 551_Charge1.mat")
    assert charge["test"] == "Charge1"
    assert charge["ambient_temperature_c"] is None
    assert (
        parse_test_filename("01-02-19_08.00 600_UDDS_n10degC_LGHG2.mat")["ambient_temperature_c"]
        == -10.0
    )
    with pytest.raises(ValueError, match="convention"):
        parse_test_filename("random.mat")


def test_sign_conversion_and_repeated_timestamps(pulse_file):
    with pytest.warns(DataQualityWarning, match="dropped 1 row"):
        data = load_mcmaster_test(pulse_file)
    np.testing.assert_allclose(data.time_s, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert np.all(np.diff(data.time_s) > 0)
    assert data.current_a[2] == pytest.approx(3.0)  # discharge is positive internally
    assert data.current_a[5] == pytest.approx(3.0011)  # later reading kept
    assert "1 exact duplicate row(s) and 1 non-identical" in data.metadata["processing"][0]
    assert data.metadata["test"] == "HPPC"
    assert data.metadata["ambient_temperature_c"] == 25.0
    assert data.metadata["citation"] == LG_HG2_CITATION
    assert data.validation.is_valid


def test_repeated_timestamps_can_be_rejected(pulse_file):
    with pytest.raises(DataValidationError, match="repeated timestamp"):
        load_mcmaster_test(pulse_file, repeated_timestamps="raise")


def test_listing_and_lookup(tmp_path, pulse_file):
    _write_meas(
        tmp_path / "10-26-18_09.29 549_C20DisCh_25degC_LGHG2.mat", [0, 1], [0, 0], [4.1, 4.1]
    )
    tests = list_tests(tmp_path)
    assert list(tests["test"]) == ["HPPC", "C20DisCh"]
    assert find_test(tmp_path, "C20DisCh").name.startswith("10-26-18")
    with pytest.raises(FileNotFoundError, match="Available tests"):
        find_test(tmp_path, "UDDS")


def test_invalid_files(tmp_path):
    savemat(tmp_path / "x.mat", {"other": {"Time": [0, 1]}})
    with pytest.raises(DataValidationError, match="no 'meas'"):
        load_mcmaster_test(tmp_path / "x.mat")
    savemat(tmp_path / "y.mat", {"meas": {"Time": [0.0, 1.0]}})
    with pytest.raises(DataValidationError, match="lacks field"):
        load_mcmaster_test(tmp_path / "y.mat")
    with pytest.raises(FileNotFoundError):
        load_mcmaster_test(tmp_path / "missing.mat")


# ---------------------------------------------------------------------- pseudo-OCV
def _low_rate_test(capacity_ah=3.0, offset_v=0.02, rate=1 / 20):
    """Discharge then charge with a symmetric overpotential of ``offset_v``."""
    current = rate * capacity_ah
    duration = capacity_ah / current * 3600.0
    t_dis = np.linspace(0.0, duration, 2001)
    soc_dis = 1.0 - t_dis / duration
    t_chg = duration + 3600.0 + t_dis
    soc_chg = t_dis / duration
    time = np.concatenate((t_dis, t_chg))
    current_a = np.concatenate((np.full(t_dis.size, current), np.full(t_chg.size, -current)))
    voltage = np.concatenate(
        (synthetic_ocv(soc_dis) - offset_v, synthetic_ocv(soc_chg) + offset_v)
    )
    return time, current_a, voltage


def test_pseudo_ocv_recovers_symmetric_case():
    time, current, voltage = _low_rate_test()
    result = pseudo_ocv_from_low_rate_test(time, current, voltage)
    grid = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose(result.curve(grid), synthetic_ocv(grid), atol=2e-3)
    assert result.discharge_capacity_ah == pytest.approx(3.0, rel=1e-9)
    np.testing.assert_allclose(result.branch_gap_v, 0.04, atol=2e-3)
    assert result.curve.is_monotonic


def test_pseudo_ocv_single_branch_and_errors():
    time, current, voltage = _low_rate_test(offset_v=0.0)
    discharge_only = pseudo_ocv_from_low_rate_test(time, current, voltage, method="discharge")
    assert np.isnan(discharge_only.charge_capacity_ah)
    half = time.size // 2
    with pytest.raises(ValueError, match="No charge segment"):
        pseudo_ocv_from_low_rate_test(time[:half], current[:half], voltage[:half])
    with pytest.raises(ValueError, match="method"):
        pseudo_ocv_from_low_rate_test(time, current, voltage, method="median")  # type: ignore[arg-type]


# ---------------------------------------------------------------------- real data
real_lg = pytest.mark.skipif(
    not REAL_LG_DIR.is_dir() or not any(REAL_LG_DIR.glob("*HPPC*.mat")),
    reason="LG 18650HG2 25 degC data not downloaded (see docs/datasets/lg_hg2.md)",
)


@real_lg
def test_real_c20_pseudo_ocv():
    c20 = load_mcmaster_test(find_test(REAL_LG_DIR, "C20DisCh"))
    result = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v)
    assert result.discharge_capacity_ah == pytest.approx(2.779, abs=0.01)
    assert result.curve.is_monotonic
    assert 3.70 < float(result.curve(0.5)) < 3.78


@real_lg
def test_real_hppc_is_discharge_positive_and_strictly_increasing():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        hppc = load_mcmaster_test(find_test(REAL_LG_DIR, "HPPC"))
    assert hppc.validation.is_valid
    assert np.all(np.diff(hppc.time_s) > 0)
    assert hppc.current_a.max() == pytest.approx(18.0, abs=0.2)  # 6C discharge pulses
    assert hppc.current_a.min() == pytest.approx(-6.0, abs=0.2)  # 2C charge pulses
