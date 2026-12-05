# Samsung 50E ageing data

One Samsung INR21700-50E cell from a multi-stage ageing study, whose pulse resistance
rose by about 20 % while it lost 13 % of its capacity. CellTwin uses it to check
resistance and capacity tracking on a cell whose resistance **grows**, which the
[Stanford cell](stanford_m50t.md) did not.

## Source, licence and citation

- Data: [Figshare, doi 10.6084/m9.figshare.25975315](https://doi.org/10.6084/m9.figshare.25975315).
- Licence: the data article states **CC BY 4.0**; the Figshare record's own licence
  field is empty.
- Citation: Stroebl, F. et al. (2024). "A multi-stage lithium-ion battery aging dataset
  using various experimental design methodologies", Scientific Data 11, 1020,
  doi: 10.1038/s41597-024-03859-z.

CellTwin does not redistribute the files.

## Download

One cell, first study stage: `TP_z17_01.zip` (about 55 MB). Extract it under
`datasets/external/samsung_50e/TP_z17_01_47632522/data/` (git-ignored), so that the CSV
files are in `.../data/TP_z17_01/`, or pass the folder with `--data-dir`.

The cell was cycled at 45 °C (charge at 0.8C, discharge at 0.4C, depth of discharge
0.35, maximum SOC 0.8) with check-ups at 23 °C. The folder holds:

- 16 check-ups at 23 °C: a 1C capacity test and pulses at 50 % SOC. Some also have
  pulses at other SOCs; the first and last also have a C/20 charge and discharge.
- 15 ageing records between them (`ZYK`).

The cycler's current is charge-positive; the example converts it to CellTwin's
discharge-positive convention. A few samples in the check-ups repeat the previous time
stamp (39 in all); the later sample of each pair is dropped. There is no library adapter
for this dataset: the loader is part of the example.

**Holes in the check-up logs.** Eleven check-ups have 25 minute stretches with no
samples where the last sample before still shows current, although the cell was resting
(one to three per file; the first check-up and the ageing records have none). The
capacity estimator discards a segment that spans such a hole, but the state filter holds
the last current across it, which invents 0.8 to 1 Ah. This was found after the results
below. Rerunning the check-ups with the current set to zero in the holes (an
assumption, not a measurement) changed the check-up resistance comparison from 2.6 to
2.9 % mean difference against the 1 s pulses (worst 4.4 to 4.0 %), left its overall
rise at 17.6 %, and moved capacity by at most 0.01 Ah. The numbers below are from the
files as they are.

## Method

`python examples/samsung_50e_ageing.py` (several minutes).

- **Model**, from the first check-up only: OCV midway between its C/20 charge and
  discharge (4.920 Ah), and a 1RC model with hysteresis, Butler-Volmer term and an
  R0(SOC) table fitted to the pulse test that follows (30.6 mV RMSE). The calibration is
  weakly determined: the fit reports that R0 and the exchange current are almost fully
  correlated (rho = +0.98) and that no parameter strongly affects the voltage.
- **Pulse reference**: voltage change over current 1 s and 10 s after each pulse starts,
  median of the six pulses at 50 % SOC of a check-up.
- **Independent test**: `ResistanceEstimator` on each ageing record, compared with the
  pulses of the check-up that follows it. The window is 0.5 s instead of the default 1 s,
  because the ageing records are mostly sampled every 10 s; with 1 s, some records give
  no update at all. The steps it uses are those where discharge switches off.
- **Consistency test**: the parameter tracker with default settings on each check-up,
  read after its 50 % SOC pulses. Estimate and reference come from the same pulses.
- **Capacity**: the tracker on each check-up, against that check-up's 1C discharge.

The method, including the 0.5 s window, was fixed from the sample times and measured
voltages before the estimator was run on the aged records. The cell was picked from the
study's metadata; that its resistance grew was seen in its pulses beforehand. Two
follow-ups were added **after** the results were seen and are labelled as such.

Ageing records are warmer (46 to 48 °C) than check-ups (23 °C), and the model has no
temperature dependence of resistance, so the factor from an ageing record is about 0.64
even early on. Only **ratios** to the first record of the same kind are compared.

![Resistance from ageing records and check-ups, and capacity](../images/samsung_50e_ageing.png)

## Resistance from the ageing records

Relative to the first ageing record (and, for the pulses, the check-up after it, so
growth during the first ageing block is not counted).

| Check-up | Pulses, 1 s | Pulses, 10 s | Estimator | Updates | 0.6 s window (follow-up) | Step ratio, no model (follow-up) |
|---|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 29 | 1.000 | 1.000 |
| 2 | 1.014 | 0.987 | 1.002 | 43 | 1.008 | 1.008 |
| 3 | 1.034 | 0.996 | 1.012 | 27 | 1.017 | 1.016 |
| 4 | 1.035 | 1.000 | 1.011 | 75 | 1.019 | 1.024 |
| 5 | 1.044 | 1.010 | 1.023 | 49 | 1.033 | 1.039 |
| 6 | 1.062 | 1.022 | 1.036 | 71 | 1.042 | 1.047 |
| 7 | 1.081 | 1.034 | 1.057 | 142 | 1.064 | 1.055 |
| 8 | 1.102 | 1.050 | 1.077 | 368 | 1.084 | 1.102 |
| 9 | 1.125 | 1.072 | 1.094 | 546 | 1.100 | 1.117 |
| 10 | 1.133 | 1.080 | 1.100 | 294 | 1.114 | 1.125 |
| 11 | 1.157 | 1.100 | 1.126 | 352 | 1.134 | 1.149 |
| 12 | 1.191 | 1.128 | 1.156 | 467 | 1.164 | 1.180 |
| 13 | 1.211 | 1.144 | 1.184 | 571 | 1.192 | 1.195 |
| 14 | 1.230 | 1.162 | 1.200 | 513 | 1.208 | 1.219 |
| 15 | 1.243 | 1.174 | 1.217 | 582 | 1.225 | 1.242 |

Against the 1 s and 10 s pulse ratios, over the 14 later records:

| | Mean absolute difference, 1 s | 10 s | Change by the end |
|---|---|---|---|
| Pulses | | | +24.3 % (1 s), +17.4 % (10 s) |
| Estimator | 2.3 % | 2.2 % | +21.7 % |
| Estimator, 0.6 s window (follow-up) | 1.6 % | 2.9 % | +22.5 % |
| Step ratio, no model (follow-up) | 0.9 % | 3.7 % | +24.2 % |
| Assume no change | 10.2 % | 6.4 % | 0 % |

- The estimator **follows the growth**. It lies between the 1 s and 10 s pulse ratios at
  every later record, and was closer than assuming no change at all 14 against the 1 s
  ratio and at 10 of 14 against the 10 s ratio.
- **The model adds nothing that these data can show.** The follow-up takes the voltage
  step over the current step where discharge switches off, with no model, and does about
  as well: closer to the 1 s ratio than the estimator, further from the 10 s ratio. The
  ageing records repeat one step under nearly the same conditions, so there is little for
  a model to correct. Whether the estimator helps when steps differ in size, SOC and
  temperature, as in driving, is not tested here.
- The high correlation of the series (above 0.99) means little: both rise steadily.
- The number of updates per record varies widely (27 to 582).

## Resistance from the check-ups

Relative to the first check-up, over the 15 later ones, the tracker's factor differed
from the 1 s pulse ratio by 2.6 % on average (4.4 % at worst), against 7.2 % for assuming
no change; from the 10 s ratio by 3.8 % against 5.9 %. By the last check-up it rose
17.6 % (pulses: 20.3 % at 1 s, 17.2 % at 10 s). It was closer than assuming no change at
only 10 of 15 (1 s) and 8 of 15 (10 s): early on, the growth was smaller than the
estimator's scatter. Estimate and reference come from the same records.

## Capacity from the check-ups

| Check-up | Measured, 1C [Ah] | Estimate ± std [Ah] | Error |
|---|---|---|---|
| 0 | 4.885 | 5.019 ± 0.095 | +2.7 % |
| 1 | 4.808 | 4.949 ± 0.104 | +2.9 % |
| 2 | 4.764 | 4.903 ± 0.095 | +2.9 % |
| 3 | 4.732 | 4.871 ± 0.097 | +2.9 % |
| 4 | 4.683 | 4.823 ± 0.106 | +3.0 % |
| 5 | 4.647 | 4.787 ± 0.097 | +3.0 % |
| 6 | 4.616 | 4.754 ± 0.093 | +3.0 % |
| 7 | 4.561 | 4.701 ± 0.102 | +3.1 % |
| 8 | 4.522 | 4.662 ± 0.105 | +3.1 % |
| 9 | 4.478 | 4.627 ± 0.109 | +3.3 % |
| 10 | 4.437 | 4.577 ± 0.108 | +3.2 % |
| 11 | 4.400 | 4.540 ± 0.110 | +3.2 % |
| 12 | 4.360 | 4.508 ± 0.112 | +3.4 % |
| 13 | 4.319 | 4.460 ± 0.115 | +3.3 % |
| 14 | 4.279 | 4.422 ± 0.116 | +3.4 % |
| 15 | 4.239 | 4.402 ± 0.105 | +3.8 % |

- Over the 15 aged check-ups the estimate was **3.2 % high on average, 3.8 % at worst**.
  Keeping the new cell's capacity would have been 8.2 % high on average and 15.2 % at the
  end. The estimate was closer at 13 of 15.
- It **follows the decline**: from the first to the last check-up the measured capacity
  fell 13.2 % and the estimate 12.3 %.
- It reads high already on the new cell (+2.7 %), the check-up used for calibration.
  The 1C reference is itself below the C/20 capacity; against C/20, available at the
  first and last check-ups, the estimate was 2.0 % and 2.2 % high.
- **The error bars are still narrow**: no aged estimate lies within one stated standard
  deviation, and all lie within two (errors of 1.2 to 1.6 standard deviations). As first
  run, the standard deviations were 0.025 to 0.059 Ah against errors of about 0.14 Ah;
  they now include the uncertainty of the [hysteresis
  correction](../parameter-tracking.md#the-hysteresis-correction), added after seeing
  that result.

### Where the bias comes from (follow-up)

Looked into after the results above were seen.

The model's hysteresis, 27.6 mV, is fitted to the response under load, and the capacity
estimator removes it from every rest voltage. Rested voltages on the first check-up do
not show that much. Voltage after a charge and a 25 minute rest, minus the OCV curve at
the counted SOC:

| SOC | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.69 | 0.79 | 0.89 | 0.94 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Offset [mV] | 89 | 66 | 15 | 17 | 8 | 6 | 14 | 7 | 5 | 2 | 1 |

After a 15 hour rest at SOC 0.80 the offset was 1 mV. The large values at low SOC are
likely incomplete relaxation. Rests after a discharge at middle SOC are not in these
files, so hysteresis itself cannot be measured from both sides.

With no correction at rests (`rest_hysteresis_v=0`, a bounding case, not a measured
value), the 15 aged estimates were 1.5 % high on average (2.0 % at worst) instead of
3.2 %. At the first and last check-ups they were 0.5 % and 0.4 % above C/20. So, on
this cell:

- about **half** of the bias against 1C comes from the hysteresis correction;
- most of the rest is the reference: capacity read on a C/20-based OCV curve is a
  low-rate capacity, and the 1C discharges give 0.7 to 1.6 % less than C/20;
- about 0.5 % remains unexplained, known only at the two check-ups with a C/20 test.

The default has not been changed to no correction: that would be choosing a setting from
these results, and on the Stanford cell leaving the correction out reads low.

## What this does and does not show

On one cell that lost 13 % of its capacity and gained about 20 % in resistance, using
only a model from its first check-up, the resistance factor from the ageing records
followed the measured growth to within a few percent, and capacity from check-ups
followed the measured decline while reading about 3 % high against 1C (2 % against
C/20). The hysteresis correction accounts for about half of the first figure and most of
the second.

It does **not** validate capacity or resistance tracking:

- one cell, one ageing protocol, repetitive cycles with one usable kind of current step;
- a model-free step ratio did about as well on resistance;
- the resistance window was chosen to suit this dataset's sampling;
- capacity came from laboratory check-ups, not from the ageing records, which have no
  long rests;
- records were estimated one at a time, each from a new filter; carrying the estimates
  through the cell's life was not tested;
- SOC estimation and voltage prediction were not tested on the aged cell.

A useful next test would use varied loads on a cell with growing resistance, and more
than one cell.
