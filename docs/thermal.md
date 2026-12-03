# Thermal model

A lumped model predicts the cell temperature from the heat the cell generates, alone or
coupled to the equivalent-circuit model. It is a separate module: `DigitalTwin` does
not use it.

## Model

One body at temperature $T$ with heat capacity $C_{th}$, losing heat to surroundings at
$T_{amb}$ through a thermal resistance $R_{th}$:

$$C_{th}\frac{dT}{dt} = q + \frac{T_{amb} - T}{R_{th}}, \qquad
q = I\,(U(z) - V) - I\,T_K\frac{\partial U}{\partial T}$$

Current is positive on discharge, $U(z)$ is the open-circuit voltage and $V$ the
terminal voltage. The heat is that of Bernardi, Pawlikowski and Newman, "A general
energy balance for battery systems", *J. Electrochem. Soc.* 132(1), 5–12, 1985,
[doi:10.1149/1.2113792](https://doi.org/10.1149/1.2113792), without mixing and
phase-change terms. The entropy coefficient $\partial U/\partial T$ is zero unless you
supply one.

The heat balance has the form of an RC branch, so it uses the same exact discrete-time
solution. In the coupled model the electrical parameters depend on the temperature that
their own losses produce; the two are iterated until the temperature stops changing.

## Use

```python
from celltwin import ElectroThermalModel, ThermalParameters, fit_thermal, measured_heat_w

heat = measured_heat_w(time_s, current_a, voltage_v, ocv_curve, capacity_ah=3.0, initial_soc=1.0)
fit = fit_thermal(time_s, heat, temperature_c, ambient_c=25.0)
coupled = ElectroThermalModel(model, fit.parameters).simulate(
    time_s, current_a, initial_soc=1.0, ambient_c=25.0
)
```

`fit_thermal` reports standard errors and identifiability warnings in the same way as
the electrical fits. A record in which the temperature barely moves, or that is much
shorter than the thermal time constant, cannot separate $C_{th}$ from $R_{th}$.

## Results on the LG 18650HG2

`python examples/lg_hg2_thermal.py` (about 1 minute). $C_{th}$ and $R_{th}$ are
calibrated at each temperature on one drive cycle (Mixed1) and tested on the others.
The dataset has no ambient sensor, so each record's ambient temperature is taken to be
the mean of its first 50 samples. Entropic heat is neglected.

| Chamber (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| $C_{th}$ (J/K) | 127 | 142 | 132 | 132 | 159 | 151 |
| $R_{th}$ (K/W) | 1.81 | 1.87 | 2.19 | 1.95 | 1.49 | 2.05 |
| Time constant (min) | 3.8 | 4.4 | 4.8 | 4.3 | 4.0 | 5.2 |
| Calibration RMSE (K) | 0.16 | 0.15 | 0.14 | 0.12 | 0.22 | 0.09 |

Median over the test cycles at each temperature:

| Chamber (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Test cycles | 11 | 9 | 9 | 8 | 7 | 4 |
| Largest temperature rise (K) | 4.18 | 4.00 | 3.58 | 2.36 | 1.47 | 1.10 |
| RMSE assuming the cell stays at ambient (K) | 1.89 | 1.46 | 1.12 | 0.79 | 0.58 | 0.42 |
| RMSE, heat from measured voltage (K) | 0.18 | 0.17 | 0.20 | 0.14 | 0.25 | 0.12 |
| RMSE, 25 °C thermal parameters used everywhere (K) | 0.42 | 0.27 | 0.30 | 0.19 | 0.25 | 0.18 |
| RMSE, coupled model from current only (K) | 0.43 | 0.30 | 0.25 | 0.21 | 0.24 | 0.12 |

![Measured and modelled temperature](images/lg_hg2_thermal.png)

Six records (−10 °C Mixed2 and Mixed4, 0 °C and 10 °C Mixed2, 40 °C Mixed2 and Mixed3)
are left out: their coulomb-counted SOC rises above 1 (by at most 1.2 %), where the OCV
curve is undefined and so no heat can be computed.

Does coupling help the *voltage* prediction? Median voltage RMSE of temperature-dependent
parameters, with three temperature inputs:

| Chamber (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Measured temperature (mV) | 92.4 | 85.2 | 49.0 | 26.4 | 28.3 | 22.4 |
| Ambient temperature (mV) | 114.4 | 82.0 | 51.0 | 26.8 | 28.3 | 22.4 |
| Coupled temperature (mV) | 87.9 | 83.7 | 49.1 | 26.2 | 28.2 | 22.4 |

Only at −20 °C does it clearly matter. At 10 °C and above the electrical parameters
change too little with a few kelvin of self-heating to show.

## What these numbers do and do not show

- The temperature sensor resolves about 0.1 K, so errors near 0.1–0.2 K are close to the
  measurement itself.
- The peak temperature is less reliable than the RMSE: the coupled model's median peak
  error is +1.3 K at −20 °C, where the voltage model is weakest.
- The fitted heat capacity is roughly three times what one would expect of a bare
  18650 cell of about 50 g. The heat input is consistent (about 0.25 W at 2.8 A rms), so
  treat $C_{th}$ and $R_{th}$ as **effective values of this cell in this fixture, with
  this sensor**, not as material properties. They will not transfer to another cooling
  arrangement.
- One temperature for the whole cell: no core-to-surface difference.
- The rises tested are small (a few kelvin). Nothing here shows the model holds at high
  C-rates or large temperature rises.
