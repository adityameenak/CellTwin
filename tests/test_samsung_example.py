"""The Samsung 50E ageing example: its CSV loader and the documented results.

The format test uses a small synthetic file written here; its values are invented.
Tests marked ``real_samsung`` use the downloaded files (``datasets/external/samsung_50e``
or ``$CELLTWIN_SAMSUNG_DIR``) and are skipped when those are absent.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from celltwin import SOCDependentParameters
from celltwin.data import CyclingData

REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.environ.get(
        "CELLTWIN_SAMSUNG_DIR",
        REPOSITORY / "datasets/external/samsung_50e/TP_z17_01_47632522/data/TP_z17_01",
    )
)
NEEDED = ("01_ET_T23", "02_ZYK", "03_CU", "30_ZYK", "31_AT_T23")
real_samsung = pytest.mark.skipif(
    not all((ROOT / f"TP_z17_01_{name}.csv").is_file() for name in NEEDED),
    reason="Samsung 50E files not downloaded",
)


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(REPOSITORY / "examples"))
    return pytest.importorskip("samsung_50e_ageing")


def test_loader_signs_times_and_repeated_stamps(example, tmp_path):
    (tmp_path / "TP_z17_01_demo.csv").write_text(
        "run_time,c_vol,c_cur,c_surf_temp,amb_temp,step_type\n"
        "25:00:00.000,3.70,0.0,23.0,,0\n"
        "25:00:01.000,3.65,-2.0,23.0,,42\n"
        "25:00:01.000,3.64,-2.0,23.0,,42\n"
        "25:00:02.500,3.75,1.0,23.0,,41\n"
    )
    (data, step), dropped = example.load(tmp_path, "demo")
    assert dropped == 1
    # discharge-positive, from the cycler's charge-positive current
    assert data.current_a == pytest.approx([0.0, 2.0, -1.0])
    assert np.diff(data.time_s) == pytest.approx([1.0, 1.5])
    assert data.voltage_v == pytest.approx([3.70, 3.65, 3.75])
    assert list(step) == [0, 42, 41]


@real_samsung
@pytest.mark.filterwarnings(
    "ignore::celltwin.exceptions.CellTwinWarning"
)  # weak fit, noted in docs
def test_real_resistance_and_capacity_on_the_aged_cell(example):
    """Regression of numbers in docs/datasets/samsung_50e.md."""
    first = example.load(ROOT, example.FIRST)[0]
    cell, noise, rmse, _ = example.calibrate(first)
    assert cell.parameters.capacity_ah == pytest.approx(4.920, abs=0.001)
    assert 1e3 * rmse == pytest.approx(30.6, abs=0.2)

    early, late = (example.load(ROOT, name)[0] for name in ("02_ZYK", "30_ZYK"))
    results = [
        example.track(cell, noise, record, example.cycling_tracker(cell, noise, 0.5))
        for record in (early, late)
    ]
    growth = results[1].resistance_scale[-1] / results[0].resistance_scale[-1]
    assert growth == pytest.approx(1.217, abs=0.003)
    no_model = example.switch_off_resistance(late) / example.switch_off_resistance(early)
    assert no_model == pytest.approx(1.242, abs=0.003)

    # check-up pulses of the same two blocks, and the capacity reading about 3 % high
    before, after = (example.load(ROOT, name)[0] for name in ("03_CU", "31_AT_T23"))
    pulses = [example.pulse_reference(record) for record in (before, after)]
    assert pulses[1]["r_1s_mohm"] / pulses[0]["r_1s_mohm"] == pytest.approx(1.243, abs=0.002)
    result = example.track(cell, noise, before, cell.parameter_tracker(noise))
    assert pulses[0]["capacity_ah"] == pytest.approx(4.808, abs=0.001)
    assert result.capacity_ah[-1] == pytest.approx(4.949, abs=0.003)


def test_rehearsal_stops_at_a_hole_in_the_log(example):
    rehearsal = pytest.importorskip("samsung_50e_rehearsal")
    time = np.array([0.0, 10.0, 20.0, 1520.0, 3000.0, 3010.0])
    current = np.array([0.0, 2.0, 2.0, 0.0, 0.0, 0.0])  # the long step at 20 s is under load
    data = CyclingData.from_arrays(time, current, np.full(6, 3.7))
    record = rehearsal.Record("03_CU", data, np.zeros(6), -1.0, 0.0)
    assert rehearsal.first_hole(record) == 20.0
    index, start = rehearsal.prediction_samples(record)
    assert start == 0
    assert time[index].max() <= 20.0
    # a long step at rest is not a hole
    record.data = CyclingData.from_arrays(time, np.zeros(6), np.full(6, 3.7))
    assert rehearsal.first_hole(record) == np.inf
    assert rehearsal.line_through([0.0, 10.0], [5.0, 4.0], 20.0) == pytest.approx(3.0)
    assert rehearsal.line_through([0.0], [5.0], 20.0) == 5.0


def test_rehearsal_places_each_set_at_its_fitted_temperature(example):
    rehearsal = pytest.importorskip("samsung_50e_rehearsal")
    # C/20 discharge (step 32) ends at the second sample; only later samples are fitted
    time = np.arange(6.0) * 100.0
    temperature = np.array([5.0, 6.0, 20.0, 22.0, 24.0, 90.0])
    data = CyclingData.from_arrays(
        time, np.zeros(6), np.full(6, 3.7), temperature_c=temperature[[0, 1, 2, 3, 4, 4]]
    )
    step = np.array([32, 32, 501, 501, 501, 501])
    assert rehearsal.fitted_temperature((data, step)) == pytest.approx(23.0)


def test_rehearsal_rejects_pinned_tables_and_reads_pulse_ends(example):
    rehearsal = pytest.importorskip("samsung_50e_rehearsal")
    table = SOCDependentParameters(
        [0.0, 1.0], [0.01, 0.01], [0.02, 0.02], [1000.0, 1000.0], capacity_ah=5.0
    )
    assert not rehearsal.pinned_at_limit(table)
    for edge in rehearsal.DEFAULT_BOUNDS["R1"]:
        assert rehearsal.pinned_at_limit(table.with_values(r1_ohm=np.array([edge, 0.02])))
    # a 2 A discharge pulse at 50 % SOC that drops 40 mV by its end
    time = np.arange(5.0)
    current = np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    voltage = np.array([3.70, 3.68, 3.67, 3.66, 3.70])
    data = CyclingData.from_arrays(time, current, voltage)
    step = np.array([0, 5021, 5021, 5021, 0])
    assert rehearsal.pulse_end_resistance((data, step)) == pytest.approx(0.020)
