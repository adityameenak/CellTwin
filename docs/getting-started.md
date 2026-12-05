# Getting started

## Installation

```bash
pip install celltwin
```

The synthetic datasets and examples used below are in the repository. To follow along,
install from a clone:

```bash
git clone https://github.com/adityameenak/CellTwin.git CellTwin
cd CellTwin
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

From an existing checkout, begin at the virtual-environment step. The editable dev
install above is for contributors.

CellTwin requires Python ≥ 3.11 and depends on NumPy, SciPy, pandas and Matplotlib.
The [electrochemical models](electrochemical.md) additionally need PyBaMM:
`pip install "celltwin[pybamm]"`, or `pip install -e ".[dev,pybamm]"` in a clone.

## A first calibration

The repository ships with [synthetic reference datasets](validation.md#synthetic-data)
generated from known parameters.

```python
from celltwin import DigitalTwin, OCVCurve

cell = DigitalTwin(nominal_capacity_ah=3.0, chemistry="NMC")
cell.load_data("datasets/synthetic/synthetic_hppc_calibration.csv")
cell.set_ocv_curve(OCVCurve.from_csv("datasets/synthetic/synthetic_ocv_curve.csv"))

fit = cell.fit(parameters=["R0", "R1", "C1"])
print(fit.summary())

evaluation = cell.evaluate("datasets/synthetic/synthetic_dynamic_validation.csv")
print(evaluation.summary())
```

What happens:

1. `load_data` reads the CSV, converts units, applies the sign convention and runs
   validation. With the default `strict=True`, data with errors (e.g. duplicate
   timestamps) are rejected with a full report.
2. `fit` infers the initial SOC from the voltage of the initial rest period through the
   inverse OCV (assuming the cell is relaxed). It then estimates R0, R1 and C1 by
   nonlinear least squares and reports estimates, standard errors, correlations and any
   identifiability warnings.
3. `evaluate` predicts the voltage of a *different* dataset and reports RMSE, MAE,
   maximum absolute error and bias.

## Working with lower-level components

Every step of `DigitalTwin` is available as a plain function or class:

```python
import numpy as np
from celltwin import TheveninModel, TheveninParameters, OCVCurve, fit_thevenin

ocv = OCVCurve(soc=[0.0, 0.5, 1.0], voltage_v=[3.0, 3.7, 4.2])
params = TheveninParameters(r0_ohm=0.015, r1_ohm=0.01, c1_farad=2000.0, capacity_ah=3.0)
model = TheveninModel(params, ocv)

time_s = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0])  # irregular is fine
current_a = np.full(time_s.size, 3.0)  # 1C discharge
result = model.simulate(time_s, current_a, initial_soc=0.9)
print(result.to_frame())
```

## Running the full example

```bash
python examples/end_to_end_synthetic.py
```

The script prints validation reports, cycle statistics, calibration and validation
results, and a deliberately poorly excited fit that triggers identifiability warnings.
Figures go to `examples/output/`.

## Complete SDK workflow (no external datasets)

```bash
python examples/sdk_quickstart.py --output-dir sdk-output
```

This standalone script generates labelled synthetic calibration and validation data,
fits a model, saves it to JSON, reloads it, checks that predictions are identical,
and runs both batch and online EKF state estimation. It requires no files from the
repository at runtime, so a copied script also works with an installed wheel.
Outputs are `model.json`, `prediction.csv`, `state_estimates.csv` and a mid-run
`ekf-checkpoint.json`. The online filter resumes from that checkpoint. Repeat runs
explicitly overwrite the example's own outputs.

The central persistence and estimation calls are:

```python
from celltwin import DigitalTwin, EKFNoise

cell.save("cell-model.json")  # after the calibration above
restored = DigitalTwin.load("cell-model.json")
data = restored.load_data("datasets/synthetic/synthetic_dynamic_validation.csv")
estimates = restored.estimate_states(
    data,
    initial_soc=0.6,
    initial_soc_std=0.2,
    noise=EKFNoise(voltage_std_v=0.003),
)
print(estimates.to_frame())

online = restored.state_estimator(EKFNoise(voltage_std_v=0.003))
online.reset(initial_soc=0.6, initial_soc_std=0.2)
for t, i, v in zip(data.time_s, data.current_a, data.voltage_v, strict=True):
    estimate = online.step(float(t), float(i), float(v))
```

The noise setting is illustrative for these synthetic records. Real measurements
require appropriate model-error/noise characterization; see [state estimation](state-estimation.md).
Positive current is discharge. Nonlinear kinetic terms and temperature-dependent
parameters require measured temperature as well. Lower-level EKF calls accept missing
voltage as NaN and skip that update; CSV/DataFrame ingestion still applies its validation
policy (`strict=False` reports rather than rejects invalid measurements).

See [model persistence](persistence.md) for snapshot scope, errors and version compatibility.
The original [scientific example](#running-the-full-example) additionally generates plots
and demonstrates identifiability diagnostics. Synthetic recovery verifies implementation;
it does not establish accuracy on a new physical cell.
