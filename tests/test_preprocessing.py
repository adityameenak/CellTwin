"""Coulomb counting, capacity integration, operating mode and cycle statistics."""

import numpy as np
import pytest

from celltwin.data import (
    CyclingData,
    annotate_cycling_data,
    coulomb_count_soc,
    cumulative_charge_ah,
    cumulative_throughput_ah,
    cycle_statistics,
    identify_operating_mode,
    label_steps,
    remove_exact_duplicate_rows,
)
from celltwin.exceptions import DataValidationError


def test_constant_current_capacity_is_exact_for_irregular_sampling(rng):
    time = np.sort(np.concatenate(([0.0, 3600.0], rng.uniform(0.0, 3600.0, 500))))
    current = np.full(time.size, 2.0)  # 2 A for 1 h = 2 Ah
    for method in ("trapezoid", "zoh"):
        charge = cumulative_charge_ah(time, current, method=method)
        assert charge[0] == 0.0
        assert charge[-1] == pytest.approx(2.0, rel=1e-12)


def test_trapezoid_exact_for_linear_ramp():
    time = np.array([0.0, 10.0, 25.0, 100.0])  # irregular
    current = 0.03 * time  # I = 0.03 t -> Q = 0.015 t^2 A*s
    charge = cumulative_charge_ah(time, current, method="trapezoid")
    np.testing.assert_allclose(charge, 0.015 * time**2 / 3600.0, rtol=1e-12)


def test_zoh_holds_previous_sample():
    time = np.array([0.0, 10.0, 20.0])
    current = np.array([1.0, 3.0, 0.0])
    np.testing.assert_allclose(cumulative_charge_ah(time, current, "zoh") * 3600, [0, 10, 40])


def test_charge_is_negative_net_discharge():
    time = np.array([0.0, 1800.0, 3600.0])
    current = np.full(3, -1.0)
    assert cumulative_charge_ah(time, current)[-1] == pytest.approx(-1.0)


def test_throughput_separates_charge_and_discharge():
    time = np.array([0.0, 3600.0, 3600.0 + 1e-9, 7200.0])
    current = np.array([1.0, 1.0, -0.5, -0.5])
    discharge, charge = cumulative_throughput_ah(time, current, method="zoh")
    assert discharge[-1] == pytest.approx(1.0)
    assert charge[-1] == pytest.approx(0.5, rel=1e-6)
    assert np.all(np.diff(discharge) >= 0)
    assert np.all(np.diff(charge) >= 0)


def test_coulomb_count_soc_round_trip_conserves_charge():
    time = np.arange(0.0, 7201.0, 1.0)
    current = np.where(time < 3600.0, 1.25, -1.25)  # discharge 1.25 Ah then charge 1.25 Ah
    soc = coulomb_count_soc(time, current, capacity_ah=2.5, initial_soc=0.9, method="zoh")
    assert soc[3600] == pytest.approx(0.4)
    assert soc[-1] == pytest.approx(0.9, abs=1e-12)


def test_integration_rejects_bad_input():
    with pytest.raises(DataValidationError, match="strictly increasing"):
        cumulative_charge_ah([0.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(DataValidationError, match="non-finite"):
        cumulative_charge_ah([0.0, 1.0, 2.0], [1.0, np.nan, 1.0])
    with pytest.raises(ValueError, match="initial_soc"):
        coulomb_count_soc([0.0, 1.0], [1.0, 1.0], 2.0, 1.5)
    with pytest.raises(ValueError, match="integration method"):
        cumulative_charge_ah([0.0, 1.0], [1.0, 1.0], method="simpson")  # type: ignore[arg-type]


def test_operating_mode_and_steps():
    current = np.array([0.0, 0.0005, 1.0, 1.0, -0.5, 0.0])
    mode = identify_operating_mode(current, rest_threshold_a=1e-3)
    np.testing.assert_array_equal(mode, [0, 0, 1, 1, -1, 0])
    np.testing.assert_array_equal(label_steps(mode), [0, 0, 1, 1, 2, 3])
    with pytest.raises(DataValidationError):
        identify_operating_mode([0.0, np.nan])


def _two_cycle_data() -> CyclingData:
    # cycle 1: 1 h discharge at 2 A then 1 h charge at 1.8 A; cycle 2 repeats
    time = np.arange(0.0, 4 * 3600.0 + 1, 60.0)
    phase = (time // 3600).astype(int)
    current = np.where(phase % 2 == 0, 2.0, -1.8)
    current[-1] = 0.0
    cycle = np.where(time < 2 * 3600.0, 1.0, 2.0)
    voltage = np.where(current > 0, 3.6, 4.0)
    return CyclingData.from_arrays(time, current, voltage, cycle_number=cycle)


def test_cycle_statistics_capacities_and_efficiency():
    stats = cycle_statistics(_two_cycle_data(), method="zoh")
    assert list(stats["cycle_number"]) == [1.0, 2.0]
    np.testing.assert_allclose(stats["discharge_capacity_ah"], [2.0, 2.0])
    np.testing.assert_allclose(stats["charge_capacity_ah"], [1.8, 1.8])
    np.testing.assert_allclose(stats["coulombic_efficiency"], [2.0 / 1.8] * 2)
    np.testing.assert_allclose(stats["discharge_energy_wh"], [7.2, 7.2])
    np.testing.assert_allclose(stats["charge_energy_wh"], [7.2, 7.2])
    # total over cycles equals whole-record throughput
    discharge, _ = cumulative_throughput_ah(
        _two_cycle_data().time_s, _two_cycle_data().current_a, "zoh"
    )
    assert stats["discharge_capacity_ah"].sum() == pytest.approx(discharge[-1])


def test_cycle_statistics_requires_cycle_numbers():
    data = CyclingData.from_arrays([0.0, 1.0], [1.0, 1.0], [3.7, 3.6])
    with pytest.raises(ValueError, match="cycle_number"):
        cycle_statistics(data)


def test_annotate_adds_derived_columns():
    annotated = annotate_cycling_data(_two_cycle_data())
    for column in ("operating_mode", "step_index", "net_discharge_ah", "charge_throughput_ah"):
        assert column in annotated.frame.columns


def test_duplicate_removal_is_explicit_and_recorded():
    import pandas as pd

    frame = pd.DataFrame(
        {"time_s": [0.0, 1.0, 1.0, 2.0], "current_a": [1.0, 1.0, 1.0, 1.0], "voltage_v": [3.7] * 4}
    )
    data = CyclingData(frame)
    cleaned, n_removed = remove_exact_duplicate_rows(data)
    assert n_removed == 1
    assert len(cleaned) == 3
    assert "removed 1" in cleaned.metadata["processing"][0]
    assert len(data) == 4  # original untouched
