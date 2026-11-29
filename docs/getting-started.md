# Getting started

## Installation

```bash
git clone <repository-url> CellTwin
cd CellTwin
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

CellTwin requires Python ≥ 3.11 and depends on NumPy, SciPy, pandas and Matplotlib.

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
