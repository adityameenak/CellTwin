# Electrochemical models (PyBaMM)

CellTwin can run [PyBaMM](https://pybamm.org)'s single-particle models, SPM and SPMe,
with its own conventions, adapt a published parameter set to a different cell and fit a
few of its properties. This is optional and separate: `DigitalTwin` does not use it.

**On the one cell tried, these models did worse than the equivalent-circuit model.**
See the results below before using them.

## Installation

```bash
pip install -e ".[pybamm]"
```

PyBaMM collects usage telemetry unless told not to. When CellTwin is the first to import
it, `PYBAMM_DISABLE_TELEMETRY` is set to `true` unless you have set that variable
yourself. If your own code imports `pybamm` first, PyBaMM's own settings apply.

## Adapting a parameter set

A parameter set describes one particular cell. `ElectrochemicalModel` adapts it:

1. the electrode area is scaled to your cell's capacity;
2. each electrode's maximum concentration is set so that SOC 0 to 1 spans a
   **stoichiometry window**, which `fit_stoichiometry_window` fits to a measured OCV
   curve;
3. a series resistance and factors on the particle diffusivities, exchange-current
   densities and electrolyte diffusivity are fitted by `fit_electrochemical`.

```python
from celltwin import ElectrochemicalModel, fit_electrochemical, fit_stoichiometry_window

model = ElectrochemicalModel(capacity_ah=3.0, model="SPM")  # parameter set Chen2020
model.window = fit_stoichiometry_window(model, ocv_curve).window
fit = fit_electrochemical(model, time_s, current_a, voltage_v, initial_soc=1.0, current_step_s=1.0)
model.parameters = fit.parameters
result = model.simulate(time_s, current_a, initial_soc=1.0, current_step_s=1.0)
result.completed, result.termination
```

The fitted values are **adjustments that make this model match this data**. They are not
measurements of the cell's material properties.

## Things that behave differently from the equivalent-circuit model

- **Runs can stop early.** If a particle surface or the electrolyte runs out of lithium,
  or the predicted voltage collapses to zero, the later voltages are NaN, `completed` is
  `False` and a warning says why. Always check how far a run got before quoting an error.
- **Electrolyte depletion is checked by CellTwin.** PyBaMM's SPMe would otherwise carry
  on to negative concentrations, report success and return meaningless voltages.
- **No voltage limits.** The parameter set's cut-off voltages do not stop a run.
- **Current averaging.** Solve time grows with the number of current changes.
  `current_step_s` replaces the current by its mean over steps of that length, which
  conserves charge; voltage is still returned at every sample.
- **Isothermal.** One temperature per run. In `Chen2020` only the exchange-current
  densities depend on it.
- **No DFN.** As set up here its solver failed at ordinary current steps.

## Results on the LG 18650HG2 at 25 °C

`python examples/lg_hg2_electrochemical.py` (about 5 minutes). The parameter set is
`Chen2020`, which describes a **different cell** (an LG M50, 5 Ah, 21700), adapted to
the 2.78 Ah of the 18650. The window is fitted to the C/20 pseudo-OCV and the factors to
the discharge part of the HPPC test, with 1 s current averaging. The reference is the
equivalent-circuit model (ECM: 1RC, hysteresis, Butler-Volmer, R0 over SOC) calibrated
on the same data. The drive cycles are used for testing only. See
[the dataset page](datasets/lg_hg2.md) for source and citation.

![Electrochemical models against the ECM](images/lg_hg2_electrochemical.png)

### Calibration

Fitting the window lowers the OCV error from 63.5 to 9.3 mV.

| Model | Calibration RMSE (mV) | R (mΩ) | $D_{s,n}$ | $D_{s,p}$ | $j_{0,n}$ | $D_e$ |
|---|---|---|---|---|---|---|
| SPM | 25.1 | 15.2 | ×0.26 | ×0.50 | ×42 | — |
| SPMe | 24.2 | 5.1 | ×0.29 | ×100 | ×32 | ×0.32 |
| ECM | 19.7 | | | | | |

The diagnostics warn that most factors are weakly determined: a 10 % change in several
of them alters the voltage by well under 2 mV RMS, and in the SPM the resistance and
$j_{0,n}$ are strongly correlated (ρ = 0.97). The SPMe's $D_{s,p}$ has run essentially to
its upper bound.

### Test cycles

Voltage RMSE in mV. The SPM and ECM columns cover the same samples. "Capacity-scaled
only" is the SPMe with nothing fitted.

| Cycle | SPM | ECM | SPMe: share of record reached | Capacity-scaled only: RMSE, share reached |
|---|---|---|---|---|
| UDDS | 21.7 | 21.9 | 96 % | 43.7, 100 % |
| LA92 | 35.9 | 23.1 | 4 % | 61.0, 100 % |
| US06 | 99.5 | 27.7 | 2 % | 106.5, 68 % |
| Mixed5 | 75.4 | 30.3 | 5 % | 68.1, 85 % |
| Mixed6 | 48.8 | 27.6 | 7 % | 64.2, 100 % |
| Mixed7 | 49.4 | 28.9 | 1 % | 65.6, 100 % |
| Mixed8 | 42.1 | 28.3 | 23 % | 60.8, 100 % |

- The **SPM** matches the ECM only on UDDS, the gentlest cycle, and is 1.5 to 3.6 times
  worse on the others. It reaches 83 % of US06, where its voltage then collapses (errors
  up to 1.3 V just before it stops).
- The **fitted SPMe fails**: on six of seven cycles it depletes its electrolyte within
  the first quarter, and on UDDS after 96 %. Its errors over those partial records are
  not comparable with the others and are not shown.
- The SPMe had the **lower calibration error**, so choosing by calibration error would
  have picked the model that fails. The HPPC test's current pulses are short; fitting
  lowered the electrolyte diffusivity to a third, which they tolerate and sustained
  load does not.

### Current averaging

On US06, 1 s averaging changes the SPM's voltage by 13.8 mV RMS against using every
10 Hz sample, but its error against the data only from 99.2 to 99.5 mV, and it solves
about twelve times faster.

## What these results mean

- Use the equivalent-circuit models to predict this cell's voltage.
- This is **not a verdict on SPM or SPMe**. The parameter set belongs to an energy cell,
  while the HG2 is built for high power; scaling the area to capacity keeps the other
  cell's current density at each C-rate. That is a likely cause, but it has not been
  tested. A parameter set measured for the cell itself is the proper fix.
- One cell, one temperature, one parameter set. Nothing here covers other temperatures,
  charging at high rate, or ageing.
- Variations tried after seeing these test results would need new test data to be
  judged fairly.

## References

- V. Sulzer, S. G. Marquis, R. Timms, M. Robinson and S. J. Chapman, "Python Battery
  Mathematical Modelling (PyBaMM)", *J. Open Research Software* 9(1), 14, 2021,
  [doi:10.5334/jors.309](https://doi.org/10.5334/jors.309).
- S. G. Marquis, V. Sulzer, R. Timms, C. P. Please and S. J. Chapman, "An asymptotic
  derivation of a single particle model with electrolyte", *J. Electrochem. Soc.*
  166(15), A3693, 2019, [doi:10.1149/2.0341915jes](https://doi.org/10.1149/2.0341915jes).
- C.-H. Chen, F. Brosa Planella, K. O'Regan, D. Gastol, W. D. Widanage and E. Kendrick,
  "Development of experimental techniques for parameterization of multi-scale
  lithium-ion battery models", *J. Electrochem. Soc.* 167(8), 080534, 2020,
  [doi:10.1149/1945-7111/ab9050](https://doi.org/10.1149/1945-7111/ab9050).
