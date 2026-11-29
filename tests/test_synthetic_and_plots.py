import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from celltwin.data import cycle_statistics, load_csv
from celltwin.data.synthetic import (
    generate_cc_cycling_dataset,
    generate_hppc_dataset,
    sample_segments,
    write_reference_datasets,
)
from celltwin.models import TheveninModel
from celltwin.visualization import (
    plot_capacity_vs_cycle,
    plot_ocv_curve,
    plot_residuals,
    plot_simulation,
    plot_soc,
    plot_time_series,
    plot_voltage_comparison,
)


def test_synthetic_data_are_labelled_and_reproducible():
    a, b = generate_hppc_dataset(seed=3), generate_hppc_dataset(seed=3)
    c = generate_hppc_dataset(seed=4)
    assert a.metadata["synthetic"] is True
    assert "SYNTHETIC" in a.metadata["notice"]
    assert a.metadata["true_parameters"]["r0_ohm"] == 0.015
    assert a.content_hash() == b.content_hash() != c.content_hash()
    assert a.validation.is_valid


def test_sampling_is_irregular_and_includes_segment_starts(rng):
    time, current = sample_segments(
        [(10.0, 0.0), (100.0, 2.0), (5.0, -1.0)], jitter_fraction=0.3, rng=rng
    )
    assert np.all(np.diff(time) > 0)
    assert np.unique(np.round(np.diff(time), 6)).size > 3
    for start, value in ((0.0, 0.0), (10.0, 2.0), (110.0, -1.0)):
        k = int(np.flatnonzero(time == start)[0])
        assert current[k] == value


def test_cc_cycling_respects_voltage_limits_and_capacity():
    data = generate_cc_cycling_dataset(voltage_noise_std_v=0.0, n_cycles=2)
    assert data.voltage_v.min() >= 3.0 - 1e-12
    assert data.voltage_v.max() <= 4.2 + 1e-12
    stats = cycle_statistics(data)
    assert len(stats) == 2
    assert np.all(stats["discharge_capacity_ah"] < 3.0)


def test_reference_datasets_written(tmp_path):
    paths = write_reference_datasets(tmp_path)
    metadata = json.loads(paths["metadata"].read_text())
    assert "SYNTHETIC" in metadata["notice"]
    data = load_csv(paths["hppc_calibration"])
    assert len(data) > 1000
    assert data.has("temperature_c")


def test_all_plots_render(hppc_noisy, reference_ocv, true_params):
    model = TheveninModel(true_params, reference_ocv)
    sim = model.simulate(hppc_noisy.time_s, hppc_noisy.current_a, initial_soc=1.0)
    stats = cycle_statistics(generate_cc_cycling_dataset(n_cycles=2))
    figures = [
        plot_time_series(hppc_noisy),
        plot_simulation(sim),
        plot_soc(sim.time_s, sim.soc, time_unit="min"),
        plot_voltage_comparison(sim.time_s, hppc_noisy.voltage_v, sim.terminal_voltage_v),
        plot_voltage_comparison(
            sim.time_s, hppc_noisy.voltage_v, sim.terminal_voltage_v, residual_panel=False
        ),
        plot_residuals(sim.time_s, hppc_noisy.voltage_v, sim.terminal_voltage_v),
        plot_capacity_vs_cycle(stats),
        plot_ocv_curve(reference_ocv, style={"font.family": "serif"}),
    ]
    for figure in figures:
        labels = [ax.get_ylabel() for ax in figure.axes]
        assert all("[" in label for label in labels if label and label != "Count")  # units
    plt.close("all")
    with pytest.raises(ValueError, match="not in statistics"):
        plot_capacity_vs_cycle(stats, columns=("missing",))
