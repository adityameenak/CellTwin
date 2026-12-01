"""Calibrate, save, reload, predict and estimate SOC using reproducible SYNTHETIC data.

Works from any directory with CellTwin installed; no downloaded data are needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from celltwin import DigitalTwin, EKFNoise, ExtendedKalmanFilter
from celltwin.data.synthetic import (
    generate_dynamic_dataset,
    generate_hppc_dataset,
    synthetic_ocv_curve,
)


def main(output_dir: Path) -> None:
    """Run the complete SDK workflow and write its model and result tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = generate_hppc_dataset(seed=0, voltage_noise_std_v=1e-3)
    validation = generate_dynamic_dataset(seed=1, voltage_noise_std_v=1e-3)
    cell = DigitalTwin(3.0, chemistry="synthetic", name="SDK demonstration")
    cell.set_ocv_curve(synthetic_ocv_curve())
    fit = cell.fit(calibration, initial_soc=1.0)
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    print("SYNTHETIC calibration:", fit.metrics)
    before = cell.evaluate(validation, initial_soc=0.8)

    # This example explicitly replaces its own output on repeat runs.
    model_path = cell.save(output_dir / "model.json", overwrite=True)
    restored = DigitalTwin.load(model_path)
    after = restored.evaluate(validation, initial_soc=0.8)
    np.testing.assert_array_equal(
        before.simulation.terminal_voltage_v, after.simulation.terminal_voltage_v
    )
    print("Separate SYNTHETIC validation:", after.metrics)
    after.simulation.to_frame().to_csv(output_dir / "prediction.csv", index=False)

    # Noise is illustrative for this synthetic example; real model error is larger
    # and often correlated. See the state-estimation guide before using real data.
    noise = EKFNoise(voltage_std_v=3e-3)
    states = restored.estimate_states(
        validation, initial_soc=0.6, initial_soc_std=0.2, noise=noise
    )
    states.to_frame().to_csv(output_dir / "state_estimates.csv", index=False)
    print("Final estimated SOC:", states.soc[-1])

    online = restored.state_estimator(noise)
    online.reset(initial_soc=0.6, initial_soc_std=0.2)
    for k, (time_s, current_a, voltage_v) in enumerate(
        zip(validation.time_s, validation.current_a, validation.voltage_v, strict=True)
    ):
        online.step(float(time_s), float(current_a), float(voltage_v))
        if k == len(validation) // 2:
            checkpoint = online.save_checkpoint(output_dir / "ekf-checkpoint.json", overwrite=True)
            online = ExtendedKalmanFilter.load_checkpoint(checkpoint)
            # Continue with the NEXT sample; reset/run would discard restored state.
    np.testing.assert_allclose(online.state.mean, states.states[-1], rtol=0, atol=1e-12)
    print("Checkpoint-resumed online and batch estimates agree. Saved model:", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("sdk-output"))
    main(parser.parse_args().output_dir)
