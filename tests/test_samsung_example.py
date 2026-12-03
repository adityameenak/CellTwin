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
