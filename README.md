# CellTwin

**Calibrated lithium-ion battery models from experimental cycling data.**

CellTwin is an open-source scientific Python package that takes raw battery cycling
data through to a calibrated, validated predictive model: data ingestion and
validation, equivalent-circuit simulation, parameter estimation with identifiability
diagnostics, and prediction on independent data.

> **Status: v0.3.0 (alpha).** The model changes with new observations: an extended
> Kalman filter updates its states, capacity and resistance are
> [tracked](https://github.com/adityameenak/CellTwin/blob/main/docs/parameter-tracking.md) and kept in a history, and parameters can be
> [recalibrated on request](https://github.com/adityameenak/CellTwin/blob/main/docs/digital-twin.md), with predictions that carry
> uncertainty. Separate [thermal](https://github.com/adityameenak/CellTwin/blob/main/docs/thermal.md) and [ageing](https://github.com/adityameenak/CellTwin/blob/main/docs/ageing.md) models
> are available but not part of the twin; ageing forecasts are not yet reliable, and
> following an ageing cell has not been validated.

---

## Why CellTwin?

Battery researchers routinely hold large amounts of cycling data and need models that
reproduce them. The path from a cycler export to a trustworthy model is usually ad hoc:

- vendor-specific column names, units and **current sign conventions**;
- missing samples and duplicate or non-monotonic timestamps that are silently "fixed";
- parameter fits reported without uncertainty or any check that the data can
  actually identify the parameters;
- accuracy quoted on the same data used for fitting.

CellTwin makes each step explicit and checked. It never fills, interpolates or drops
measurements behind your back. It reports when parameters are not identifiable, and
it separates calibration data from validation data. It complements physics-based
frameworks such as [PyBaMM](https://pybamm.org) rather than replacing them: two of its
models can be run [optionally](https://github.com/adityameenak/CellTwin/blob/main/docs/electrochemical.md).

## Installation

CellTwin requires Python 3.11 or newer:

```bash
pip install celltwin
```

The examples, the synthetic datasets used in the quick start below and the tests are in
the repository. To run them, install from a clone instead:

```bash
git clone https://github.com/adityameenak/CellTwin.git CellTwin
cd CellTwin
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Runtime dependencies: NumPy, SciPy, pandas and Matplotlib. The optional
[electrochemical models](https://github.com/adityameenak/CellTwin/blob/main/docs/electrochemical.md) also need PyBaMM
(`pip install "celltwin[pybamm]"`, or `pip install -e ".[dev,pybamm]"` in a clone).

## SDK workflow and model reuse

Run `python examples/sdk_quickstart.py --output-dir sdk-output` for a reproducible,
fully synthetic calibration → save/load → prediction → batch/online EKF workflow.
It works with an installed package and does not require downloaded datasets.

```python
cell.save("cell-model.json")  # after setting OCV and fitting or setting parameters
restored = DigitalTwin.load("cell-model.json")
```

Snapshots preserve all supported model parameter types, OCV and operating settings.
Model snapshots exclude raw data, fit/result history and live EKF state. Separate
`ExtendedKalmanFilter.save_checkpoint()` / `load_checkpoint()` methods persist a live
filter, including full covariance and previous inputs, for resuming with `step()`. See
[the persistence guide](https://github.com/adityameenak/CellTwin/blob/main/docs/persistence.md). Thermal, ageing and electrochemical
settings have their own `save` and `load`. CellTwin remains alpha, with no stable
1.x API promise. The package includes typing metadata and automated type checks.

## Quick start

```python
from celltwin import DigitalTwin, OCVCurve

cell = DigitalTwin(nominal_capacity_ah=3.0, chemistry="NMC")

# 1. Calibration data: canonical columns time_s, current_a (+ = discharge), voltage_v
cell.load_data("datasets/synthetic/synthetic_hppc_calibration.csv")

# 2. Known OCV-SOC relation (e.g. from a C/20 test or GITT)
cell.set_ocv_curve(OCVCurve.from_csv("datasets/synthetic/synthetic_ocv_curve.csv"))

# 3. Estimate R0, R1, C1 (initial SOC is inferred from the initial rest voltage)
fit = cell.fit(model="thevenin", parameters=["R0", "R1", "C1"])
print(fit.summary())  # estimates, standard errors, correlations, warnings

# 4. Assess prediction on *independent* data
evaluation = cell.evaluate("datasets/synthetic/synthetic_dynamic_validation.csv")
print(evaluation.metrics)  # RMSE, MAE, max |error|, bias

# 5. Simulate any current profile (here: 10 min at 0.5C discharge)
import numpy as np

time_s = np.arange(0.0, 600.0, 1.0)
result = cell.simulate(current=np.full(time_s.size, 1.5), time=time_s, initial_soc=0.8)

cell.plot_results()
```

Files from other cyclers are mapped with a `ColumnMapping`:

```python
from celltwin import ColumnMapping, load_csv

mapping = ColumnMapping(
    time="Test_Time(s)",
    current="Current(mA)",
    voltage="Voltage(V)",
    temperature="Aux_Temperature(C)",
    cycle_number="Cycle_Index",
    current_unit="mA",
    current_sign_convention="charge_positive",
)
data = load_csv("cell_01.csv", mapping, nominal_capacity_ah=2.0)
print(data.validation.summary())
```

The complete workflow, including cycle statistics and an identifiability failure case,
is in [`examples/end_to_end_synthetic.py`](https://github.com/adityameenak/CellTwin/blob/main/examples/end_to_end_synthetic.py):

```bash
python examples/end_to_end_synthetic.py
```

## Conventions

| Convention | Value |
|---|---|
| Current sign | **positive = discharge**, negative = charge (other conventions are converted on import) |
| SOC | dimensionless, 0 to 1 |
| SI units | time [s], current [A], voltage [V], resistance [Ohm], capacitance [F] |
| Non-SI engineering units | charge [Ah] (1 Ah = 3600 C), energy [Wh], temperature [°C] |

Column names carry their unit as a suffix (`time_s`, `current_a`, `charge_capacity_ah`).

## Mathematical foundations

### First-order Thevenin equivalent circuit

An open-circuit voltage source in series with an ohmic resistance $R_0$ and one
parallel $R_1C_1$ branch. With current $I$ positive during discharge:

$$
\frac{d\,\mathrm{SOC}}{dt} = -\frac{I}{3600\,Q}, \qquad
\frac{dV_p}{dt} = -\frac{V_p}{R_1 C_1} + \frac{I}{C_1}, \qquad
V = \mathrm{OCV}(\mathrm{SOC}) - I R_0 - V_p
$$

| Symbol | Unit | Physical meaning |
|---|---|---|
| $\mathrm{OCV}(\mathrm{SOC})$ | V | Equilibrium voltage of the electrode pair; a thermodynamic property, supplied as data |
| $R_0$ | Ohm | Ohmic resistance: current collectors, electrodes, electrolyte, contacts; causes the instantaneous voltage step when current changes |
| $R_1$ | Ohm | Polarization resistance: lumped charge-transfer and short-time mass-transport losses; sets the quasi-steady overpotential $I R_1$ |
| $C_1$ | F | Polarization capacitance: lumped double-layer and short-time diffusion dynamics |
| $\tau_1 = R_1 C_1$ | s | Relaxation time constant of the polarization voltage |
| $Q$ | Ah | Usable capacity relating charge throughput to SOC |
| $V_p$ | V | Polarization voltage across the RC branch (a state) |

### Exact discretization

Both state equations are linear, so CellTwin integrates them **exactly** between
samples rather than with a finite-difference scheme. With $\Delta t_k = t_{k+1} - t_k$
and $a_k = e^{-\Delta t_k/\tau_1}$, under a zero-order hold on current:

$$
V_{p,k+1} = a_k V_{p,k} + R_1 (1-a_k) I_k, \qquad
\mathrm{SOC}_{k+1} = \mathrm{SOC}_k - \frac{I_k\,\Delta t_k}{3600\,Q}
$$

This is unconditionally stable for any step size and handles irregularly sampled
experimental data with no resampling. A first-order-hold variant
(`current_interpolation="linear"`) is exact for piecewise-linear current.

### Parameter estimation

Parameters are estimated by bounded nonlinear least squares on terminal voltage
(`scipy.optimize.least_squares`, trust-region reflective). Resistances and capacitance
are optimized as logarithms, which keeps them positive and well scaled. Capacity and
the OCV curve are known inputs. From the Jacobian $J$ at the optimum, CellTwin reports:

- standard errors from $\mathrm{Cov}(\hat\theta) \approx s^2 (J^\top J)^{-1}$;
- the parameter correlation matrix, condition number and numerical rank;
- RMS voltage sensitivities;
- an `IdentifiabilityWarning` for rank deficiency, |correlation| > 0.95, relative
  standard error > 50 %, estimates on a bound, negligible sensitivity, or an RC time
  constant shorter than the sampling interval or longer than half the record.

These statistics assume i.i.d. Gaussian residuals and a correct model. With real cells
they are optimistic, and uncertainty in fixed inputs (initial SOC, OCV, capacity) is
not propagated. Predictive accuracy must be judged on separate validation data.

### Model assumptions

Parameters are constant, tabulated over SOC, or calibrated at several temperatures
and scheduled on the measured cell temperature. Current dependence enters only through
the optional charge-transfer and concentration terms, and age only through the factors
that parameter tracking estimates. There are one or two RC time constants, optional
one-state hysteresis, and Coulombic efficiency of 1 in the SOC equation. The calibration record is assumed to
start from a relaxed state ($V_p = 0$).

Further detail: [`docs/theory.md`](https://github.com/adityameenak/CellTwin/blob/main/docs/theory.md),
[`docs/parameter-estimation.md`](https://github.com/adityameenak/CellTwin/blob/main/docs/parameter-estimation.md).

## Supported functionality (v0.3.0)

| Area | Capabilities |
|---|---|
| Data | CSV/DataFrame import, configurable column mapping, unit conversion (time, current, voltage, capacity, temperature, absolute timestamps), sign-convention conversion, validation report (missing values, duplicates, non-monotonic time, gaps, implausible ranges), standardized `CyclingData` representation |
| Dataset adapters | LG 18650HG2 / McMaster format (`.mat`): C/20, HPPC and drive-cycle tests as `CyclingData`, with documented handling of repeated timestamps ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/lg_hg2.md)). NASA PCoE Li-ion Battery Data Set (`.mat`): charge/discharge operations as `CyclingData`, capacity and EIS (Re, Rct) summaries. Raw data are downloaded by the user, never redistributed ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/nasa.md)). Stanford INR21700-M50T ageing dataset (`.xlsx`): capacity and pulse tests as `CyclingData` ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/stanford_m50t.md)) |
| Preprocessing | Charge/discharge/rest identification, step labelling, Coulomb counting (trapezoid / zero-order hold), charge and discharge throughput, capacity to a voltage cut-off, per-cycle capacity, energy, Coulombic and energy efficiency |
| Models | Thevenin ECM with one or two RC branches, optional one-state hysteresis an optional Butler-Volmer charge-transfer overpotential (current-dependent resistance) and an optional concentration (diffusion) overpotential; constant, SOC-dependent (look-up table) or temperature-dependent (piecewise-Arrhenius, scheduled on measured cell temperature) parameters; user-supplied OCV-SOC curve (PCHIP or linear), exact solver for irregular sampling, voltage/SOC operating limits with warn/stop/raise behaviour |
| Estimation | Pseudo-OCV extraction from low-rate (C/20) discharge/charge tests. R0, R1, C1, R2, C2, hysteresis magnitude and rate, exchange current I0, limiting current and diffusion time constant, and initial SOC by bounded least squares; SOC-dependent tables with optional smoothness penalty; Arrhenius analysis and a global Arrhenius fit across temperatures; standard errors, correlations, identifiability warnings; RMSE, MAE, max error, bias |
| State estimation | Extended Kalman filter for SOC and all model states (RC voltages, hysteresis, diffusion), optionally the current-sensor offset, with every model type; same exact discretization as the simulator; Joseph-form update; batch (`run`) and sample-by-sample (`step`) use; missing voltages skipped, never filled; noise model with a correlation time for autocorrelated model error, identified from open-loop residuals (`EKFNoise.from_residuals`) |
| Parameter tracking | Online total capacity and fast-resistance factor, applied to the running filter; a persistent history with state-of-health ratios against a baseline ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/parameter-tracking.md)) |
| Digital twin | Sequential ingestion of records, recalibration adopted only if it predicts a held-out record better, rollback, prediction with uncertainty ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/digital-twin.md)) |
| Thermal | Lumped energy balance, fitting and coupled electrothermal simulation ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/thermal.md)) |
| Ageing | Semi-empirical calendar and cycle laws, fitting and bootstrap forecasts; forecasts are not reliable ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/ageing.md)) |
| Electrochemical (optional) | PyBaMM SPM and SPMe adapted to a cell, with fitting ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/electrochemical.md)) |
| Persistence | Versioned JSON for models, EKF checkpoints, cell history, thermal, ageing and electrochemical settings ([docs](https://github.com/adityameenak/CellTwin/blob/main/docs/persistence.md)) |
| Validation | Separate evaluation datasets with automatic detection of calibration-data reuse and temperature mismatch |
| Visualization | Voltage/current/temperature vs time, SOC, model states, measured vs simulated voltage with residuals, residual histograms, capacity vs cycle, OCV vs SOC |
| Synthetic data | Reproducible, clearly labelled HPPC-style, dynamic and constant-current datasets from known parameters |

## Example visualizations

All figures below come from **synthetic data** generated by the same model structure
(see [Scientific validation](#scientific-validation)).

| Calibration fit (HPPC-style pulses) | Prediction on independent dynamic profile |
|---|---|
| ![Calibration fit](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/calibration_fit.png) | ![Validation prediction](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/validation_prediction.png) |

| Fitted model states | OCV-SOC curve |
|---|---|
| ![Model states](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/calibration_states.png) | ![OCV curve](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/ocv_curve.png) |

## Scientific validation

The implementation is verified against **synthetic data with known parameters**
(`celltwin.data.synthetic`; every dataset is labelled `synthetic` in its metadata).
The automated test suite checks:

- the solver against closed-form RC responses (current step, relaxation, current ramp)
  on irregular time grids, to ~1e-12 relative error;
- exact SOC conservation for zero-net-charge profiles and agreement with independent
  Coulomb counting;
- numerical stability for step sizes from 1e-9 s to 1e6 s;
- exact parameter recovery (relative error < 1e-6) from noise-free pulse data;
- recovery within the reported uncertainty from noisy data, and Monte Carlo coverage
  of the 2-sigma intervals over 30 noise realizations;
- identifiability warnings for data that cannot resolve the RC dynamics, and rank
  deficiency for zero-current data;
- detection of a wrong current sign convention, invalid inputs and data-quality issues.

### Equivalent-circuit model on experimental data: LG 18650HG2, 25 °C

The 1RC model was calibrated and validated on the
[LG 18650HG2 dataset](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/lg_hg2.md) (Kollmeyer, Naguib and Skells, McMaster
University, CC BY 4.0):

- **OCV**: pseudo-OCV from the C/20 discharge/charge test.
- **Calibration**: R0, R1 and C1 fitted on the HPPC pulse test.
- **Validation**: 11 drive cycles the model never saw (UDDS, LA92, US06, Mixed1–8),
  sampled at 0.1 s.

| Prediction RMSE (median of 11 cycles) | SOC 0.8–1 | 0.5–0.8 | 0.2–0.5 | 0–0.2 | Whole cycle |
|---|---|---|---|---|---|
| CellTwin 1RC, constant parameters | 18.3 mV | 22.3 mV | 14.7 mV | 66.2 mV | 34.0 mV |

**Model structure.** Twelve candidate models were fitted on the same HPPC test:
SOC-dependent tables, one-state hysteresis, a second RC branch, a Butler-Volmer
charge-transfer term and a concentration overpotential. One was selected on
four tuning cycles (Mixed1–4) and reported on the other seven, so selection never sees
the test data.

| Median RMSE, 7 test cycles | Whole cycle | SOC > 0.2 | SOC < 0.2 | US06 |
|---|---|---|---|---|
| 1RC, constant parameters (baseline) | 34.0 mV | 19.1 mV | 71.7 mV | 42.3 mV |
| 1RC + hysteresis + R0(SOC) (selected) | 27.5 mV | 11.8 mV | 64.4 mV | 25.6 mV |

The selected model improves all seven test cycles, cutting the error above 20 % SOC
and on US06 by almost 40 %. Hysteresis gives most of the gain; its fitted magnitude
(22 mV) matches the measured C/20 charge/discharge gap. A second RC branch fits the
calibration data better but predicts worse, and full R1/C1 tables do worse on the
tuning cycles and at low SOC. Neither a Butler-Volmer charge-transfer term nor an
added concentration overpotential is selected at 25 °C (tuning median 28.3 and
31.7 vs 27.5 mV). When calibrated on a
drive cycle instead, a second branch becomes a non-physical correction of the OCV
slope (time constant ≈ 41 h), so it is reported only as a diagnostic.

Errors remain largest below 20 % SOC and still follow the high-current segments of
US06. These are quantified starting points for model improvements, not performance
claims beyond this cell and temperature.

![LG HG2 validation RMSE](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/lg_hg2_validation_rmse.png)

### Temperature dependence: LG 18650HG2 from −20 to 40 °C

The 25 °C structure was calibrated at all six temperatures and compared on drive
cycles not used for calibration ([details](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/lg_hg2.md)):

| Median RMSE [mV] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| 25 °C parameters everywhere | 333.9 | 195.5 | 99.3 | 53.4 | 27.5 | 25.9 |
| Per-temperature calibrations, scheduled on measured cell temperature | 85.6 | 103.0 | 55.6 | 27.9 | 26.5 | 22.4 |
| Global Arrhenius fit (all six temperatures jointly) | 113.1 | 77.6 | 41.9 | 38.6 | 30.3 | 33.6 |
| Global Arrhenius fit with Butler-Volmer charge transfer | 82.7 | 62.0 | 40.0 | 35.5 | 25.3 | 25.6 |
| … plus concentration overpotential | 83.3 | 60.9 | 37.5 | 33.2 | 23.8 | 26.3 |

- **Temperature dependence is essential.** Errors at −20 °C fall from 334 mV to
  86–113 mV.
- **Scheduling on the measured cell temperature captures self-heating.** It nearly
  halves the −20 °C error compared with a fixed calibration.
- **R0 follows an Arrhenius law** (22 kJ/mol). The other parameters are less
  consistent across temperature.
- **Leaving a temperature out** predicts interior temperatures with 31–92 mV.
- **Current-dependent resistance helps when cold.** A Butler-Volmer charge-transfer
  term lowers the global fit's error at every temperature (−20 °C: 113 → 83 mV). For
  per-temperature calibrations it helps at 0 °C and below and is neutral above. The
  fitted exchange current rises about fortyfold from −20 to 40 °C.
- **A concentration overpotential adds a moderate gain at −10 and 0 °C** (per-temperature
  models −11 to −13 %; global fit 60.9 and 37.5 mV) but makes per-temperature models
  worse at 10 °C and above.
- **Cold operation (≤ −10 °C) remains the main weakness**: 61–83 mV at best, and the
  largest US06 residuals at −20 °C are not reduced by either non-linear term. An exploratory
  pulse analysis suggests charge-transfer dynamics as a candidate.

### State estimation: LG 18650HG2 from −20 to 40 °C

An extended Kalman filter runs each temperature's calibrated model on held-out drive
cycles. The noise model was fixed from 25 °C tuning-cycle residuals (28.3 mV, 362 s
correlation time). SOC is compared with Coulomb counting from a full charge
([details](https://github.com/adityameenak/CellTwin/blob/main/docs/state-estimation.md)).

| Median SOC error [%] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| Unknown initial SOC (31–35 % off, started under load): RMSE after 10 min | 5.77 | 7.19 | 4.24 | 1.42 | 0.73 | 0.60 |
| Current sensor +0.1 A: Coulomb counting, final error | 5.04 | 6.65 | 7.20 | 7.68 | 7.81 | 7.79 |
| Current sensor +0.1 A: EKF, final error | 3.18 | 6.22 | 5.89 | 4.32 | 4.48 | 3.75 |
| Current sensor +0.1 A: EKF with offset state, final error | 1.28 | 6.15 | 4.07 | 1.77 | 2.07 | 1.00 |

- **At 10–40 °C the filter tracks SOC to about 1 %** from a 30 % wrong start, and every
  error lies within its 3σ bound.
- **Modelling the correlation of the model error matters.** A white-noise filter is
  1.3–2.3× less accurate there, and its 3σ bound holds for only 6–12 % of samples.
- **At 0 °C and below SOC errors are 4–7 %**: the filter cannot be better than the
  model it runs.
- **A current-sensor offset needs an offset state.** Without one the filter removes
  only 4–54 % of the drift. With one it attributes 0.098–0.099 A of the injected 0.1 A
  (relative to a control run), and the remaining SOC error is the model's own.
  The offset state costs some accuracy when there is no offset (25 °C: 0.73 → 0.96 %).

![EKF on LG HG2](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/lg_hg2_state_estimation.png)

### Data pipeline on experimental data: NASA PCoE Battery Data Set

The data pipeline has been checked against real cycling data from the
[NASA PCoE Battery Data Set](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/nasa.md) (Saha and Goebel, 2007). NASA's
reported discharge `Capacity` turns out to be the integral of measured current to the
first loaded sample below 2.7 V. Integrating the imported, sign-converted current
reproduces it with median relative difference ≤ 1e-6 for every battery except the
square-wave cells 25–28 (≤ 1.2e-4), over 2,880 discharges of 34 batteries. This
validates import, sign conversion and Coulomb counting on experimental data. It does
**not** validate the equivalent-circuit model: the dataset contains no OCV tests and is
sampled every 9–19 s, too coarse to resolve RC dynamics.

![NASA capacity fade](https://raw.githubusercontent.com/adityameenak/CellTwin/main/docs/images/nasa_capacity_fade.png)

*Capacity fade of NASA batteries 5, 6, 7 and 18 at 24 °C. Data: B. Saha and K. Goebel
(2007), "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center.*

### Thermal and ageing models

- **Temperature (LG HG2, -20 to 40 degC):** from the current alone, the coupled
  [thermal model](https://github.com/adityameenak/CellTwin/blob/main/docs/thermal.md) has a median RMSE of 0.12-0.43 K on test cycles,
  against 0.42-1.89 K for assuming the cell stays at ambient. Temperature rises there
  are only 1-4 K, and the fitted values describe that fixture, not the cell material.
- **Ageing (NASA batteries 5, 6, 7, 18):** the [ageing model](https://github.com/adityameenak/CellTwin/blob/main/docs/ageing.md) forecasts
  capacity poorly. The fitted power law beats a straight line in 2 of 8 forecasts and
  is worse than assuming no further fade in 3. Do not rely on these forecasts.

### Electrochemical models (optional, PyBaMM)

On the LG HG2 at 25 degC, using a parameter set for a different cell,
[the single-particle models](https://github.com/adityameenak/CellTwin/blob/main/docs/electrochemical.md) are worse than the
equivalent-circuit model. The SPM matches it on one of seven drive cycles and is 1.5 to
3.6 times worse on the others. The SPMe, despite the lower calibration error, runs out
of electrolyte early on six of them.

### Synthetic reference results

In the reference example (1 mV voltage noise), R0, R1 and C1 are recovered within 1 %
and the prediction RMSE on the independent dynamic profile is about 1.0 mV, matching
the injected noise. **These results verify the implementation only.** Data generated
by the fitted model's own structure cannot show that a 1RC model describes a real cell;
for that, see the experimental results above.

## Current limitations

- One or two RC branches; parameters may depend on SOC and temperature but not on
  age. Current dependence is limited to a symmetric Butler-Volmer term with a scalar
  exchange current and a one-time-constant concentration overpotential.
- The digital twin takes temperature as a measured input. The thermal model is
  standalone and has been tested only for rises of a few kelvin on one cell.
- Capacity and OCV must be known from separate tests.
- Calibration assumes the record starts relaxed.
- Standard errors do not include uncertainty of fixed inputs or model-form error.
- Dataset adapters: generic CSV, NASA PCoE, McMaster (LG 18650HG2) and Stanford
  M50T only.
- Online capacity and resistance estimation have been checked on two ageing cells only,
  which does not validate them. On a [Samsung 50E cell](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/samsung_50e.md)
  the resistance factor followed a growth of about 20 % in repetitive ageing cycles, but
  a model-free step ratio did about as well; capacity from check-ups read about 3 % high,
  with error bars still somewhat narrow. On a [Stanford M50T cell](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/stanford_m50t.md),
  whose resistance did not grow, capacity read low or high depending on the model. A
  [rehearsal of a digital-twin test](https://github.com/adityameenak/CellTwin/blob/main/docs/datasets/samsung_50e_rehearsal.md) on the
  Samsung cell did not pass, also after the model was revised.
- Ageing forecasts are unreliable on the NASA cells.
- The optional electrochemical models borrow another cell's parameter set and are worse
  than the equivalent-circuit model on the cell tested.
- SOC estimation is accurate to about 1 % at 10–40 °C on the LG HG2 but 4–7 % at 0 °C
  and below, where the model error is larger.
- Experimental ECM validation so far covers one cell (LG 18650HG2) from −20 to 40 °C.
  With the best model at each temperature, median errors are 22–28 mV at 10–40 °C but
  61–83 mV at −10 and −20 °C.

## Roadmap

1. **Experimental validation and adapters**: done for the NASA PCoE data (data
   pipeline) and for LG 18650HG2 at all six temperatures (ECM). Next: a second cell
   (e.g. the Samsung INR21700 30T dataset in the same format).
2. **Richer ECMs**, prioritized by the LG HG2 results. SOC-dependent parameters, a
   second RC branch and one-state hysteresis are done; hysteresis plus R0(SOC) gave the
   best prediction. Temperature-dependent parameters (per-temperature and global
   Arrhenius) are done, as are a Butler-Volmer charge-transfer term (helps at low
   temperature) and a concentration overpotential (moderate gain at −10 and 0 °C).
   Next: charge-transfer dynamics (double-layer capacitance) or an SOC-dependent
   exchange current for the remaining −20 °C error, and better OCV/capacity under
   dynamic load (e.g. from GITT tests).
3. **State estimation**: an EKF for SOC and the model states is done, with a noise
   model for autocorrelated model error and an optional current-offset state. Online
   capacity (weighted total least squares between rest points) and fast-resistance
   estimation are done. Next: validation on more ageing cells (so far two) and under
   varied loads, a UKF.
4. **Digital-twin functionality**: done: sequential ingestion, recalibration with
   held-out acceptance, parameter history, prediction with uncertainty, model
   serialization and EKF checkpoint/resume. Next: following a cell through its ageing.
5. **Thermal model**: done: lumped energy balance, fitting and coupled electrothermal
   simulation. Next: entropy coefficients, larger temperature rises, use in the twin.
6. **Degradation**: calendar and cycle power laws with fitting and forecasts are done,
   but the forecasts are not reliable. Next: a multi-condition dataset and better laws.
7. **Electrochemical models**: optional PyBaMM SPM and SPMe with fitting are done but
   do not yet predict the tested cell well. Next: a suitable parameter set.
8. Documentation site and an interactive dashboard.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/adityameenak/CellTwin/blob/main/CONTRIBUTING.md) for the development
setup, coding standards and the scientific-validation requirements for new models.
Use only public, appropriately licensed or synthetic data.

## References

- G. L. Plett, *Battery Management Systems, Volume I: Battery Modeling*, Artech House, 2015.
  Equivalent-circuit modelling and discretization.
- G. L. Plett, *Battery Management Systems, Volume II: Equivalent-Circuit Methods*,
  Artech House, 2016. Kalman-filter state estimation for battery cells.
- PyBaMM, Python Battery Mathematical Modelling: <https://pybamm.org>.

## License

MIT. See [LICENSE](https://github.com/adityameenak/CellTwin/blob/main/LICENSE).
