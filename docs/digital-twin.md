# Digital-twin layer: history, recalibration and prediction

A calibrated model becomes more than a simulator once it changes with new observations.
CellTwin does this at three levels:

| What | How it updates | Call |
|---|---|---|
| States (SOC, polarization, hysteresis) | every sample | [`ExtendedKalmanFilter.step`](state-estimation.md) |
| Capacity and resistance factor | every record, kept in a history | `DigitalTwin.update` |
| Circuit parameters | only on request, and only if better | `DigitalTwin.recalibrate` |

The twin follows what the cell has done and predicts the response to a given load. It
does not forecast how the cell will age or warm up: the [ageing](ageing.md) and
[thermal](thermal.md) models are separate and not connected to it.
Following an ageing cell has also not been validated: the parameter tracker has been
checked on only two ageing cells ([Samsung](datasets/samsung_50e.md),
[Stanford](datasets/stanford_m50t.md)), one record at a time, and the twin as a whole
not at all.

## Ingesting records

```python
record, result = cell.update(
    "week_12.csv",
    initial_soc=1.0,
    initial_soc_std=0.005,
    initial_soc_is_reference=True,  # only if the SOC is known, e.g. after a full charge
    noise=noise,
    label="week 12",
)
cell.history.to_frame()
cell.history.save("cell_history.json", overwrite=True)
```

`update` runs the filter and both [parameter estimators](parameter-tracking.md) over
one record. The resistance estimate starts from the previous one and capacity segments
accumulate, so both carry over from session to session. A record already in the history
is refused. Values that could not be estimated are `None`. Charge is never counted
between records.

Segments from the whole recorded life count equally by default, so a fading capacity is
followed with a lag; `capacity_forgetting` below 1 down-weights older segments.
`record.capacity_ah` is the estimate from all segments so far, and
`record.new_capacity_segments` says how many this record added.

Later, reload the model and the history separately (they are separate files):

```python
cell = DigitalTwin.load("cell_model.json")
cell.history = CellHistory.load("cell_history.json")
```

## Baseline and state of health

```python
cell.history.set_baseline(capacity_ah=2.80, resistance_factor=0.82)
frame = cell.history.to_frame()  # adds capacity_soh and resistance_ratio
```

Measure the baseline on the new cell with the same model, settings and a comparable
temperature. A resistance factor multiplies one particular parameter set, so each
record and the baseline store that set's hash (`cell.parameter_hash`). After a
recalibration the old factors and baseline are not applied to the new parameters (a
warning says so); declare a new baseline for them.

With a baseline, the filter is corrected by `factor / baseline`. The same option exists
without a history: `ParameterTracker(..., resistance_baseline=0.82)`.

## Recalibration

```python
report = cell.recalibrate(
    "recent.csv",
    "check.csv",  # a different record
    initial_soc=1.0,
    validation_initial_soc=1.0,
    parameters=("R0",),
)
report.adopted, report.current.rmse_v, report.candidate.rmse_v
cell.rollback()  # undo
```

The chosen parameters are refitted on the first record. Old and new parameters are both
evaluated on the second, and the new ones are adopted only if the voltage RMSE is at
least 5 % lower (`min_improvement`). "Adopted" means *predicts that record better*; it
does not show that the cell has changed. Temperature-dependent parameter sets are not
supported. Earlier versions are kept in memory only, not in the saved model.

## Prediction with uncertainty

```python
estimator = cell.state_estimator(noise)
...  # process measurements
prediction = predict_ahead(estimator, future_time_s, future_current_a, cutoff_voltage_v=3.0)
prediction.voltage_v  # 5 %, 50 % and 95 % quantiles
prediction.cutoff_time_quantiles()
```

An ensemble starts from the filter's state estimate and covariance and adds a
correlated model-error voltage with the noise model's size and correlation time.
Capacity and resistance-factor uncertainties are included if you pass them
(`capacity_scale_std`, `resistance_scale_std`). The future current and temperature are
taken as known, the other parameters as exact, and the model error as the same at every
operating point. The cut-off time is the first time the voltage reaches the cut-off or
the model runs out of range.

**The bands are not calibrated by construction.** Check their coverage on your own data;
the results below show where they fail.

## Results on the LG 18650HG2 data

`python examples/lg_hg2_digital_twin.py` (about 25 minutes). Models and the filter noise
model are those of the [state-estimation example](state-estimation.md). The dataset holds
**one new cell, so none of this shows that ageing can be followed**.

![Prediction band, its coverage and SOC error with an emulated resistance change](images/lg_hg2_digital_twin.png)

### Prediction coverage

The filter ran over the first half of each test cycle; the second half was predicted
from the measured current and temperature, that is, with the future load known exactly.
Noise "per temperature" was identified from one cycle at that temperature (UDDS, or the
tuning cycle Mixed1 at 25 °C), which is left out of both rows. Medians over cycles:

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Cycles | 11 | 11 | 10 | 9 | 7 | 6 |
| Share inside 5–95 % band, 25 °C noise | 0.27 | 0.33 | 0.51 | 0.79 | 0.82 | 0.94 |
| Share inside, noise per temperature | 0.75 | 0.58 | 0.63 | 0.78 | 0.82 | 0.83 |
| RMSE of the median prediction (mV) | 89 | 96 | 60 | 32 | 35 | 26 |
| Bias, measured − predicted (mV) | −51 | −76 | −49 | −14 | −13 | 0 |

- **The nominal 90 % band is too narrow almost everywhere, and badly so in the cold.**
- The cause is mostly a bias: the model predicts too high a voltage, which a zero-mean
  noise model cannot represent. Fitting the noise per temperature widens the band but
  does not move it.
- Filtering the first half hardly improves the second: the RMSE was within a few mV of
  simulating from the full charge without a filter (lower on 40 of 54 cycles). The
  centre of the band is as good as the model, no better.
- One −10 °C cycle (Mixed4) has no sample inside the band. Its record has a 416 s gap
  while current flows, and the filter integrates straight across it. **The filter does
  not flag logging gaps; check your data for them.**

### Time to 3.0 V

For the 40 cycles that first reach 3.0 V in the predicted half (25 °C noise):

| Median prediction compared with the measurement | Cycles |
|---|---|
| Within 6 s | 19 |
| 6 s to 1 min off | 8 |
| More than 1 min off (up to 14.5 min, early or late) | 9 |
| Never reaches 3.0 V before the record ends | 4 |

The measured time lay inside the 5–95 % range on 26 of 40 (65 %, nominal 90 %).

**The small errors owe a lot to knowing the load.** The voltage first reaches 3.0 V on a
strong current pulse (median 10.6 A against a typical 1.3 A), and the prediction was
given that pulse. With an uncertain future load these errors would be larger.

### Resistance baseline

The baseline factor was measured on one cycle per temperature (as above), which was then
left out. On the other cycles the filter started under load with a wrong SOC guess, and
`factor / baseline` was fed back. "+50 %" adds half of the model's R0 + Butler-Volmer
drop to the measured voltage.

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Baseline factor | 0.77 | 0.70 | 0.76 | 0.84 | 0.81 | 0.86 |
| Factor / baseline, unchanged | 0.93 | 0.88 | 0.91 | 0.97 | 1.03 | 0.99 |
| Factor / baseline, +50 % | 1.56 | 1.65 | 1.55 | 1.56 | 1.64 | 1.58 |
| SOC RMSE (%), unchanged, no correction | 5.59 | 7.40 | 4.85 | 1.37 | 0.73 | 0.68 |
| SOC RMSE (%), unchanged, baseline | 5.11 | 6.52 | 4.48 | 1.50 | 0.65 | 0.72 |
| SOC RMSE (%), +50 %, no correction | 16.34 | 11.59 | 8.08 | 3.77 | 1.99 | 1.57 |
| SOC RMSE (%), +50 %, baseline | 8.18 | 5.49 | 4.63 | 1.81 | 0.86 | 1.09 |

- With the emulated change, the correction lowered the SOC error on 53 of 54 cycles.
- On the unchanged cell it made little difference to the medians (−0.9 to +0.1 points),
  with single cycles up to 1.8 points worse. This is what applying the raw factor did
  not achieve.
- The emulated change has exactly the shape the estimator fits. A real resistance rise,
  which can also change the RC dynamics, is a harder case.
- At 0 °C and below the ratio varies widely between cycles (0.41 to 1.13 unchanged).

### History

All test cycles of a temperature were ingested one after another with `update`.

| Temperature (°C) | −20 | −10 | 0 | 10 | 25 | 40 |
|---|---|---|---|---|---|---|
| Capacity segments | 12 | 11 | 11 | 10 | 7 | 7 |
| Capacity error vs C/20 (%) | −11.6 | −0.7 | −1.3 | −2.3 | −2.5 | −1.6 |
| Reported std (Ah) | 0.064 | 0.061 | 0.025 | 0.024 | 0.016 | 0.017 |
| Resistance factor, range over records | 0.55–0.80 | 0.64–0.93 | 0.62–0.80 | 0.59–0.84 | 0.79–0.85 | 0.83–0.88 |

- **The capacity standard deviation is still not a measure of accuracy.** The error is
  systematic, and the final error is 0.3 to 4.5 reported standard deviations. Without
  the [hysteresis correction](parameter-tracking.md#the-hysteresis-correction) term,
  added later, the standard deviations were 0.006 to 0.015 Ah and the errors 1.7 to 19
  of them.
- The resistance factor scatters from record to record although the cell did not change.
  A real change smaller than that scatter could not be seen, and at 10 °C and below the
  scatter is large.
- The prior was the model's capacity, which is the C/20 reference itself, with a 20 %
  standard deviation; its weight beside the segments is small. The OCV curve comes from
  the same C/20 test, so this is a consistency check.

### Recalibration

R0(SOC) was refitted on LA92 and checked on UDDS, with the default 5 % threshold.
"R0 ratio" is the median of new over old R0 between 20 and 90 % SOC. At 10 °C no LA92
record was usable.

| Temperature (°C) | −20 | −10 | 0 | 25 | 40 |
|---|---|---|---|---|---|
| Unchanged: RMSE old → new (mV) | 58.0 → 58.6 | 46.3 → 45.0 | 33.7 → 33.5 | 21.9 → 21.7 | 22.0 → 21.6 |
| Unchanged: adopted, R0 ratio | no, 0.82 | no, 0.93 | no, 0.98 | no, 0.85 | no, 0.89 |
| +50 %: RMSE old → new (mV) | 111.4 → 61.4 | 79.9 → 45.7 | 54.4 → 33.7 | 29.7 → 21.7 | 27.9 → 21.6 |
| +50 %: adopted, R0 ratio | yes, 1.60 | yes, 1.68 | yes, 1.66 | yes, 1.55 | yes, 1.54 |

The emulated change was adopted at every temperature and the unchanged cell at none. Note
that on the unchanged cell the refit would still have moved R0 by up to 18 % for almost
no gain: R0 fitted to a drive cycle is not the same number as R0 fitted to HPPC, so a
changed R0 alone is not evidence of ageing.

## Limitations

- The twin as a whole has not been validated on an ageing cell; it holds no thermal or
  ageing model. A [rehearsal on one ageing cell](datasets/samsung_50e_rehearsal.md) did
  not pass: simple rivals tracked capacity and resistance better.
- One resistance factor and baseline serve every record, whatever its temperature, so
  records at different temperatures need temperature-dependent parameters. On the
  rehearsal cell these made the factor far more consistent, though not exactly so, and
  the rehearsal still did not pass. They are also much slower in the filter, and
  `recalibrate` does not support them.
- Corrections help only if the new-cell model is right for the load. On the rehearsal
  cell, a model with too much voltage drop in cycling made them worse; fixing that let
  them help late in life.
- Prediction bands are not calibrated, above all in the cold.
- The reported capacity and resistance uncertainties are too small.
- Logging gaps are integrated across by the filter.
- Model versions from recalibration are not saved to disk.
- A history and a model are separate files; keeping them together is up to you.
