# Parameter tracking: capacity and resistance

A cell loses capacity and gains resistance as it ages. CellTwin can estimate both
while the [state filter](state-estimation.md) runs, and feed them back to it as
**corrections** to the calibrated model. The calibrated parameters are never rewritten.

Two separate estimators are used instead of adding parameters to the filter's state,
because each parameter shows up in a different part of the data.

## Capacity

`CapacityEstimator` relates the charge counted between two instants to the change of
SOC, \(\Delta q = Q\,(z_{start} - z_{end})\). Both SOC values come from the OCV curve at
the end of a **rest** (or from a known point such as a full charge), so they do not
depend on the capacity the model assumes. Because the SOC change is as uncertain as,
or more uncertain than, the charge, ordinary least squares would be biased low; the
estimator minimizes the weighted total-least-squares cost over all stored segments,
with a weak prior and an optional forgetting factor.

It needs rests of at least `min_rest_s` (default 600 s) separated by an SOC change of
at least `min_soc_change` (default 0.3), and a strictly increasing OCV curve. Without
them it keeps its prior. An estimate at the edge of the search range (30–170 % of the
prior) is flagged and not applied to the filter. A flat OCV curve (as for LFP cells) makes each rest reading
very uncertain, which the reported standard deviation reflects.

### The hysteresis correction

With a hysteresis model, the model's hysteresis voltage is removed from each rest
voltage before it is read as SOC. That value is fitted to the response **under load**
and need not equal what is left in a rested cell. On the
[Samsung cell](datasets/samsung_50e.md) the fit gave 27.6 mV, while voltages rested after charging
differed from the OCV curve by 1 to 17 mV between SOC 0.2 and 0.95, and the correction
caused about half of the capacity bias.

An error in this value acts the same way at every rest, so more segments do not reduce
it. The reported standard deviation therefore includes it separately:
`hysteresis_uncertainty` is its relative standard uncertainty (default 1.0, that is,
as large as the correction). This widens the error bar and leaves the estimate
unchanged. If you have measured the rested hysteresis, pass it:

```python
CapacityEstimator(
    cell.parameters,
    cell.ocv_curve,
    rest_hysteresis_v=0.005,  # measured; example value
    hysteresis_uncertainty=0.5,
)
```

Both settings are new and apply to `CapacityEstimator` built directly; the twin's
`update` and `parameter_tracker` use the defaults. The default of 1.0 was chosen after
seeing that error bars were too narrow on aged cells, so those cells do not test it.

Reference: G. L. Plett, "Recursive approximate weighted total least squares estimation
of battery cell total capacity", *Journal of Power Sources* 196(4), 2319–2331, 2011,
doi:10.1016/j.jpowsour.2010.09.048. CellTwin minimizes the cost over the stored
segments rather than using the paper's recursive approximation.

## Resistance

`ResistanceEstimator` looks at the voltage change across short windows (1 s) in which
the current changed. The open-circuit voltage, slow polarization and most model error
barely move in that time, so the change is mainly the model's fast overpotential,
\(g(I) = R_0 I + \eta_{ct}(I)\). The estimator finds the factor \(s\) on \(g\) with a
scalar recursive filter. A window counts only if the current has held its new level
for 0.5 s, because voltage does not follow a step within one sample.

The result is a **relative** indicator. It depends on the window length and on how the
model was calibrated, and a new cell need not read 1. To follow ageing, compare with
the value the same model and settings give on the new cell. Data sampled more coarsely
than 1.5 s give no information with the default settings.

## Usage

```python
tracker = cell.parameter_tracker(noise)  # cell: a calibrated DigitalTwin
tracker.reset(initial_soc=1.0, initial_soc_std=0.01, initial_soc_is_reference=True)
for time_s, current_a, voltage_v in stream:
    sample = tracker.step(time_s, current_a, voltage_v)
    sample.soc, sample.capacity_ah, sample.resistance_scale
tracker.finalize()  # evaluate a rest still open at the end
```

`tracker.run(time, current, voltage, initial_soc, initial_soc_std)` processes a whole
record. `initial_soc_is_reference=True` declares the initial SOC known, so that it can
start a capacity segment; use it only after, for example, a full charge. To change the
estimators' settings, or to estimate without feeding back, build the tracker yourself:

```python
from celltwin import CapacityEstimator, ParameterTracker, ResistanceEstimator

tracker = ParameterTracker(
    cell.state_estimator(noise),
    capacity=CapacityEstimator(cell.parameters, cell.ocv_curve, min_rest_s=1800),
    resistance=ResistanceEstimator(window_s=1.0),
    resistance_baseline=0.82,  # measured on the new cell; read "Feeding the estimates back"
)
```

## Resuming after a restart

A [checkpoint](persistence.md) keeps the filter and its applied corrections, not the
estimators' memory. A tracker built on a restored filter starts the resistance
estimator at the saved factor, with its default uncertainty. The capacity estimator
starts again from its prior, while the filter keeps the saved correction until a new
segment arrives; pass `prior_capacity_ah` (model capacity times
`estimator.capacity_scale`) to continue from it. Do not call `reset` or `run` when
resuming: both clear the corrections.

## Feeding the estimates back

The capacity estimate is applied to the filter by default. The raw resistance factor is
**not**: its baseline need not be 1, and on the unchanged LG cell applying it increased
the SOC error at every temperature (table below). Give `resistance_baseline` (the factor
measured on the new cell) and the filter receives `factor / baseline` instead; see the
[digital-twin layer](digital-twin.md) for results.

On synthetic aged cells, correcting the resistance while the capacity was still wrong
made the SOC error **worse** than correcting nothing: the two model errors had partly
cancelled. After the capacity was measured and both corrections applied, the SOC error
fell below that of the uncorrected filter. Resistance-only correction is therefore not
automatically an improvement.

## Results on the LG 18650HG2 data

`python examples/lg_hg2_parameter_tracking.py` (about 20 minutes). The dataset holds one
new cell, so it contains no ageing. Estimator settings were chosen on the 25 °C tuning
cycles Mixed1–4; the numbers below are from the other cycles.

### Capacity

One segment per drive cycle: known full charge, then the rested voltage after the final
10 minutes. Prior 3.0 ± 1.0 Ah. The reference is the C/20 capacity at each temperature.
The OCV curve comes from that same C/20 test, so this checks consistency; it is not an
independent measurement.

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Cycles | 12 | 11 | 11 | 10 | 7 | 7 |
| Median error (%) | −11.7 | −0.7 | −1.5 | −2.1 | −2.8 | −1.7 |
| Largest error (%) | −12.4 | −1.4 | −2.8 | −3.2 | −3.0 | −2.0 |
| Within 2 reported σ (%) | 0 | 100 | 82 | 40 | 14 | 71 |

- **The reported standard deviation is still too small.** It includes the
  [hysteresis correction](#the-hysteresis-correction) but not systematic error from
  short rests or the OCV curve. Before that term was added, the share within 2σ was 0,
  100, 55, 10, 0 and 43 %.
- At −20 °C the estimate is clearly unusable. A likely cause is that 10 minutes of rest
  is far too short in the cold; this was not tested separately.
- One −10 °C cycle has a 416 s gap in the record while current flows. Its segment is
  discarded, so it gives no estimate.

From the HPPC rest points (2–3 segments per temperature; this test also calibrated the
model's dynamics) the errors were +1.6 to +1.8 % at 10–40 °C, −2.8 % at −20 °C, +4.7 %
at −10 °C and +9.7 % at 0 °C, with standard deviations of 0.12–0.30 Ah.

### Resistance with an emulated change

An extra drop of 50 % of the model's R0 + Butler-Volmer overpotential was added to the
measured voltage. The estimate should rise by 0.50 over the control run. Values are
medians over test cycles at the end of each record; the filter starts under load with a
wrong SOC guess, with the factor applied.

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Control (unchanged voltage) | 0.70 | 0.54 | 0.56 | 0.79 | 0.83 | 0.85 |
| Control, range over cycles | 0.58–0.79 | 0.14–0.75 | 0.11–0.76 | 0.62–0.84 | 0.81–0.86 | 0.84–0.89 |
| Recovered change (true 0.50) | 0.47 | 0.32 | 0.35 | 0.49 | 0.50 | 0.50 |
| Recovered, range | −0.07–0.52 | 0.27–0.61 | 0.08–0.47 | 0.42–0.50 | 0.49–0.50 | 0.50–0.51 |

- At 25 and 40 °C the change is recovered to within 0.01 on every cycle, and the
  control is repeatable. At 10 °C it is within 0.09.
- **At 0 °C and below the estimate is not reliable.**

SOC RMSE after 10 minutes (%, medians), with and without feeding the factor back:

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Unchanged voltage, not applied | 5.77 | 7.19 | 4.24 | 1.42 | 0.73 | 0.60 |
| Unchanged voltage, applied | 8.21 | 9.38 | 5.36 | 1.92 | 0.97 | 0.62 |
| +50 % drop, not applied | 16.27 | 11.57 | 7.50 | 3.73 | 1.99 | 1.38 |
| +50 % drop, applied | 13.31 | 9.34 | 5.88 | 2.66 | 1.26 | 1.07 |

Applying the raw factor helps when the resistance really has risen and hurts when it has
not. Referring it to a new-cell baseline addresses this; see the
[digital-twin layer](digital-twin.md#resistance-baseline).

### A real resistance change: temperature

The model calibrated at 25 °C (not temperature dependent) was run on the other
temperatures' cycles with the factor applied. The estimate, divided by its 25 °C value,
is compared with the ratio of the fast resistance of the models calibrated by HPPC at
each temperature (at a 3 A step, SOC 0.3–0.7). The reference is itself a model fit,
not a direct measurement.

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Ratio of calibrated models | 6.04 | 3.50 | 2.10 | 1.44 | 1.00 | 0.83 |
| Online estimate | 4.85 | 2.83 | 1.92 | 1.41 | 1.00 | 0.88 |
| Difference (%) | −20 | −19 | −8 | −2 | — | +5 |

The estimate follows the direction and rough size of a large real change, within 5 % at
10 and 40 °C, and reads up to 20 % low in the cold.

![Capacity and resistance estimates on the LG HG2 data](images/lg_hg2_parameter_tracking.png)

## Limitations

- **Not validated on aged cells.** The results above come from one new cell. Two ageing
  cells have been checked. On the [Samsung cell](datasets/samsung_50e.md) the resistance
  factor followed a growth of about 20 % in repetitive ageing cycles, where a model-free
  step ratio did about as well. On the [Stanford cell](datasets/stanford_m50t.md)
  resistance did not grow.
- Capacity can be biased by several percent. On the Samsung cell it read 2.7–3.8 % high,
  with an OCV curve midway between charge and discharge, about half of it from the
  [hysteresis correction](#the-hysteresis-correction), and every error was between 1 and 2
  standard deviations. On the Stanford cell, where only a discharge curve is available,
  it read low or high depending on whether the model had hysteresis.
- With a hysteresis model, an OCV curve midway between charge and discharge is the
  consistent choice, but on these data it did not by itself remove the bias.
- If the load is sampled coarsely, the default 1 s window may find few or no current
  steps; check `n_resistance_updates`.
- The reported standard deviations are approximate. Consecutive capacity segments
  share a rest point, and voltage-change errors are correlated; both are neglected,
  and the resistance standard deviation understates the real spread.
- Capacity depends on the OCV curve. OCV changes with ageing are not modelled.
- Rest polarization is not modelled; short rests, especially in the cold, bias the
  rest SOC.
- Coulombic efficiency is taken as 1.
- One resistance factor covers R0 and charge transfer at all SOC levels; the RC
  resistances are not corrected.
- The estimators' memory is not saved in checkpoints, only the applied corrections.
