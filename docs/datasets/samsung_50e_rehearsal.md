# Rehearsal: one cell's whole life, in order

A dry run of a test that could show CellTwin works as a digital twin, on the
[Samsung 50E cell](samsung_50e.md). **It does not pass**, and it still does not with a
[temperature-dependent model](#follow-up-temperature-dependent-model) or a
[revised model](#second-follow-up-revised-model), though each came closer on some marks.
It is also not a proof either way: it is one cell, and that cell had already shaped
choices in CellTwin.

`python examples/samsung_50e_rehearsal.py` (about 15 minutes). The next five sections
describe this first run, with a model calibrated at 23 °C only.

## Protocol

The twin is calibrated on the first check-up, then lives through the other 30 records in
time order (15 ageing records, 15 check-ups). Every score at a record uses only what the
twin had learned **before** it. It was run three ways:

| Way | What it ingests |
|---|---|
| Library | every record with `DigitalTwin.update` and default settings |
| Operating | the ageing records only: no diagnostics |
| Assembled | capacity from check-ups (`capacity_forgetting=0.5`), resistance from ageing records with a 0.5 s window |

The protocol and pass marks were written into the script before it was first run, but
not committed beforehand, so the repository history cannot confirm that. One amendment
followed a trial on the first five records: voltage predictions stop at holes in the
check-up logs. No pass mark was changed. The marks are this project's own proposals,
not an industry standard.

## Results

| Pass mark | Library | Operating | Assembled |
|---|---|---|---|
| P1: capacity before each check-up within 2 % (mean / worst error) | fail, 7.4 / 11.4 % | fail, 8.2 / 15.2 % | fail, 4.3 / 5.5 % |
| P2: resistance growth within 5 % and better than model-free (mean / worst) | fail, 14.2 / 26.7 % | fail, 4.9 / 7.2 % | fail, 2.4 / 3.0 % |
| P3: updated voltage beats new-cell model, ageing records | fail, 5 of 15 | fail, 4 of 15 | fail, 3 of 15 |
| P3: the same, check-ups | passes, 11 of 15 | passes, 13 of 15 | passes, 13 of 15 |
| P4: capacity within its 90 % interval | fail, 0 of 15 | fail, 0 of 15 | passes, 14 of 15 |
| P4: voltage inside its 90 % band | fail, 47 % | fail, 50 % | fail, 48 % |

The simple rivals did better than the twin:

| Rival | Mean / worst error |
|---|---|
| Capacity: the last measured value | 0.9 / 1.6 % |
| Capacity: a straight line against charge throughput | 1.3 / 1.7 % |
| Resistance: voltage step over current step, no model | 0.9 / 2.4 % |
| Resistance: the last check-up's pulses | 1.5 / 2.8 % |

The passes are weaker than they look:

- **P3 on check-ups is a badly chosen mark.** It counts any improvement. In the operating
  way the median gain was 0.3 mV on errors of about 260 mV. Only the assembled way gained
  much (median 31 mV). A future protocol should require a minimum gain.
- **P4 capacity** passes with wide intervals (standard deviation 0.11 to 0.22 Ah, 2 to
  5 %) around estimates that are biased high.

## What broke

1. **Temperature.** The cell ages at 46 °C and is checked at 23 °C, and the model's
   resistance does not depend on temperature. `update` carries one resistance factor and
   one baseline across both, so in the library way the growth estimate jumped between
   0.87 and 1.56 and was worse than assuming no change.
2. **Corrections can make prediction worse.** On the ageing records the updated model did
   worse than the new-cell model late in life. The likely reason, not tested: the warm
   cell's resistance is already below the model's, so adding the measured *growth* moves
   it further away.
3. **No capacity from operating data.** The ageing records have almost no long rests, so
   without check-ups capacity never changes.
4. **Capacity lags and is biased.** Weighting all segments equally lags behind the fade.
   With forgetting, the [high bias](samsung_50e.md#where-the-bias-comes-from-follow-up)
   remains, and remembering the last measured value is much better.
5. **`update` cannot set the resistance window**, which these records need.
6. **Logging holes.** The filter holds the last current across a gap in the log. In
   eleven check-ups each such hole invents 0.8 to 1 Ah.
7. **Check-up voltage is poorly predicted even for the new cell** (about 80 to 320 mV RMS,
   against 31 mV in calibration). On the check-ups broken down by step, the largest
   errors were around the 1C discharge to 2.5 V, which the calibration data do not
   contain. Ageing corrections are small beside this.
8. **Error bands are far too narrow** for voltage.

## Looked at afterwards

Expressing capacity as a ratio to the twin's own estimate on the new cell removes most
of the bias: in the assembled way the error of that ratio was 1.7 % on average and 2.8 %
at worst. This was computed after seeing the results, still misses P1, and still trails
remembering the last measured value.

## Follow-up: temperature-dependent model

`python examples/samsung_50e_rehearsal.py --temperature` (more than 75 minutes of
computing: temperature-dependent parameters are much slower in the filter).

This is a second look at results already seen, on the same cell. It can test whether
temperature was behind what broke; it cannot show that the twin works.

The method was written into the script before the temperature model was run on any
later record (again not committed beforehand):

- One parameter set per temperature, from the first check-ups at 10, 23 and 45 °C, with
  the same structure and procedure as before, placed at the cell temperatures of the
  fitted samples (10.6, 23.5 and 46.0 °C).
- Capacity from each temperature's own C/20 discharge; the 23 °C OCV curve for all three.
- Filter noise, ways of running, pass marks and rivals unchanged. The 23 °C set is
  identical to the first run's model.

The first run, repeated with the changed code, gave identical output files.

### Resistance factor across temperatures

The factor is the cell's instantaneous overpotential relative to the model's, so a model
that handles temperature should give about the same value at any temperature
(`--consistency`):

| Record | Cell temperature | 23 °C only | Three temperatures | Built from 10 and 45 °C |
|---|---|---|---|---|
| New cell, 10 °C check-up | 10.6 °C | 1.36 | 0.94 | 0.94 |
| New cell, 23 °C check-up | 23.5 °C | 0.96 | 0.96 | 0.88 |
| New cell, 45 °C check-up | 46.0 °C | 0.66 | 0.92 | 0.92 |
| First cycling record | 46.4 °C | 0.64 | 0.90 | 0.90 |
| Second cycling record | 46.4 °C | 0.64 | 0.91 | 0.91 |
| Aged, 10 °C check-up | 10.7 °C | 1.91 | 1.30 | 1.29 |
| Aged, 23 °C check-up | 24.1 °C | 1.26 | 1.28 | 1.17 |
| Aged, 45 °C check-up | 42.3 °C | 0.86 | 0.91 | 0.87 |

- On the new cell the three-temperature model gives 0.90 to 0.96, against 0.64 to 1.36.
  The three first check-ups are its calibration data; the two cycling records are not.
- Without the 23 °C set, the factor on the 23 °C check-up is 0.88 instead of 0.96:
  interpolating between 10 and 45 °C changes the resistance there by about 9 %. (That
  model still takes its OCV curve and filter noise from the 23 °C check-up.)
- Aged over new, the three-temperature factor is 1.37 at 10 °C and 1.33 at 23 °C; the
  1 s pulses grew by 28 and 20 %.
- At 45 °C that ratio is 0.99, while the pulses grew by 18 %. This is not explained.
  Traced afterwards, the factor drifts a lot within one check-up (on the new 45 °C one,
  from 0.62 at low state of charge to 0.92 at the end), and part of the aged 45 °C
  record runs near 25 °C. The final factor depends on what the record did, so only
  records that follow the same sequence compare well.

### Pass marks again

Left of each arrow is the first run, right is the temperature model.

| Pass mark | Library | Operating | Assembled |
|---|---|---|---|
| P1: capacity, mean / worst error | fail, 7.4 / 11.4 → 7.4 / 11.4 % | fail, 8.2 / 15.2 → 8.2 / 15.2 % | fail, 4.3 / 5.5 → 4.3 / 5.5 % |
| P2: resistance growth, mean / worst error | fail, 14.2 / 26.7 → 3.6 / 7.5 % | fail, 4.9 / 7.2 → 3.6 / 6.7 % | fail, 2.4 / 3.0 → 0.9 / 5.9 % |
| P3: updated model better, ageing records | fail, 5 → 4 of 15 | fail, 4 → 3 of 15 | fail, 3 → 2 of 15 |
| P3: the same, check-ups | passes, 11 → 11 of 15 | passes, 13 → 14 of 15 | passes, 13 → 13 of 15 |
| P4: capacity within its 90 % interval | fail, 0 → 0 of 15 | fail, 0 → 0 of 15 | passes, 14 → 14 of 15 |
| P4: voltage inside its 90 % band | 47 → 89 % | 50 → 86 % | 48 → 93 % |

- **P2 improved a lot and still fails.** In the assembled way the mean error, 0.940 %,
  is level with the model-free ratio's 0.938 % (the mark requires smaller), and one
  check-up of 14 is off by 5.9 %. Its worst error was smaller in the first run.
- **P4 voltage now meets its mark, but hollowly.** The mark pools all records. Ageing
  records have 99.7 to 99.9 % of samples inside the band (far too wide) and check-ups
  66 to 84 % (too narrow). Neither is calibrated; a future mark should judge them apart.
- **Capacity did not change**, as expected: temperature was not its problem.

### Voltage prediction

| Median RMSE of the new-cell model | 23 °C only | Three temperatures |
|---|---|---|
| Ageing records | 56.6 mV | 21.2 mV (better on 15 of 15) |
| Check-ups | 266.6 mV | 272.3 mV (worse on 15 of 15) |

Temperature explains most of the error on the ageing records. It does not explain the
check-up errors, and it does not explain why **the twin's corrections still make ageing
predictions worse**: median 22.2 to 25.3 mV updated, against 21.2 mV without.

Looked at after seeing those results, on records 02, 16 and 30: scaling the model's
instantaneous resistance by 0.8 to 1.3, the lowest error always came at 0.8, the
smallest value tried, including at the end of life, where the twin scales it up. The
model already predicts too much voltage drop on these records, so adding growth measured
relative to them moves further away. The correction scales only the
instantaneous part, so it cannot fix an error elsewhere in the model. The next section
traces this further.

## Second follow-up: revised model

`python examples/samsung_50e_rehearsal.py --revised` (about an hour and a half).

### Why the corrections made cycling predictions worse

Traced after the first follow-up, with trial fits that are not part of the script. The
new-cell model already predicted too much voltage drop in cycling, which happens to
resemble an aged cell, so adding the measured growth overshot. Two things contributed:

- Only R0 varied with state of charge. The cell's own pulses on the new 45 °C check-up
  show about 40 mΩ at the end of a 30 s pulse at 5 % charge and about 21 mΩ in
  mid-range, and one R1 for all charge levels averaged the two.
- The fitted hysteresis (21 mV at 45 °C) stood in for slow relaxation. Calibration data
  barely distinguish the two, and the C/20 test allows less hysteresis than that.

### Method

These candidates came from looking at this cell's cycling records, **so those records
are not independent evidence**. The rest was written into the script before the revised
model entered any rehearsal (not committed beforehand):

- Hysteresis bounded at each temperature by that check-up's C/20 test
  ([`hysteresis_bound_v`](../parameter-estimation.md#hysteresis-can-stand-in-for-slow-relaxation)):
  18.2, 14.5 and 11.3 mV at 10, 23 and 45 °C.
- Candidates with one or two RC branches, R1 (and R2) over state of charge, and several
  smoothness penalties.
- One candidate for all temperatures, chosen on the first check-ups' 1C discharge down
  to 10 % charge, which no fit uses.

**The first version of the choice failed.** It picked a model with resistances pinned at
their limits near empty, which a discharge stopping at 10 % cannot see. Before any
rehearsal the rule was amended: such candidates are not eligible, and a penalty that
holds neighbouring values together (`smoothing_order=1`) was added to the library and to
the candidates. The amendment cost some accuracy on the selection data (21.7 against
19.0 mV for the best excluded candidate).

Chosen: **one RC branch, R0 and R1 over state of charge**, `smoothing_order=1` at 10 mV.
Its calibration errors are 37.8, 29.8 and 21.6 mV (before: 37.1, 37.1 and 21.2). The
hysteresis ends on its bound at all three temperatures: the pulse data still want more
than the cell can have, so something is still missing from the model.

### Pass marks

Left of each arrow is the temperature model, right the revised model.

| Pass mark | Library | Operating | Assembled |
|---|---|---|---|
| P1: capacity, mean / worst error | fail, 7.4 / 11.4 → 6.6 / 10.4 % | fail, 8.2 / 15.2 → 8.2 / 15.2 % | fail, 4.3 / 5.5 → 3.4 / 3.8 % |
| P2: resistance growth, mean / worst error | fail, 3.6 / 7.5 → 3.1 / 4.5 % | fail, 3.6 / 6.7 → 2.9 / 5.6 % | fail, 0.9 / 5.9 → 1.0 / 4.7 % |
| P3: updated model better, ageing records | 4 → **12 of 15, passes** | fail, 3 → 3 of 15 | 2 → **8 of 15, passes** |
| P3: the same, check-ups | passes, 11 → 13 of 15 | passes, 14 → 13 of 15 | passes, 13 → 14 of 15 |
| P4: capacity within its 90 % interval | fail, 0 → 0 of 15 | fail, 0 → 0 of 15 | **14 → 1 of 15, now fails** |
| P4: voltage inside its 90 % band | 89 → 91 % | 86 → 90 % | 93 → 94 % |

| Median RMSE of the new-cell model | Temperature model | Revised |
|---|---|---|
| Ageing records | 21.2 mV | 16.6 mV (better on 12 of 15) |
| Check-ups | 272.3 mV | 241.1 mV (better on 15 of 15) |

- **The twin's corrections now improve cycling predictions late in life**, for the
  first time here. Over the last four ageing records the error is 15.2 mV (library) and
  14.0 mV (assembled) against 17.9 mV without. Early in life there is little to correct
  and the gains are near zero or slightly negative, so the median gain is only 0.7 mV
  (library) and 0.05 mV (assembled). The assembled pass, 8 of 15, is barely a pass.
- **Without capacity there is no gain**: the operating way, which has none, still fails.
- **P2** is now within 5 % at every check-up in two ways, and still fails because the
  model-free ratio has a slightly smaller mean error (0.9 against 1.0 % at best).
- **Capacity bias fell by about one percentage point** with the smaller hysteresis, but
  3.4 % remains, and the intervals narrowed (assembled: 0.11–0.22 to 0.05–0.10 Ah). The
  earlier P4 capacity pass came from wide intervals around a biased value; it is gone.
- **P4 voltage still passes hollowly**: 100 % of ageing samples are inside the band,
  74 to 86 % of check-up samples.
- The revised new-cell model is not better everywhere: on the last ageing record it is
  worse than the temperature model (19.3 against 16.2 mV), whose excess drop happened to
  suit an aged cell.

## Before a real test

- Fix the capacity bias; remembering the last measured value is still far better.
- Find what the model still lacks: hysteresis sits on its bound, and check-up voltage
  is still off by about 240 mV on a new-cell basis.
- Make the voltage bands depend on the kind of record.
- Let `update` take estimator settings, and make the filter treat holes in a log as
  holes.
- Tighten the pass marks (a minimum gain for P3; ageing records and check-ups apart for
  P4), then freeze code and marks in a commit.
- Use cells that have shaped nothing, with varied loads.
