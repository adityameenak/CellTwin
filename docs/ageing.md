# Ageing model

A semi-empirical law describes capacity fade or resistance growth, can be fitted to a
cell's history and extrapolated over an assumed future usage. It is a separate module:
`DigitalTwin` does not use it, and no usage profile is built from its history
automatically.

**On the one public dataset tried, its forecasts are not reliable.** See the results
below before using them.

## Model

A loss fraction $L$ (capacity lost, or relative resistance increase) is a calendar part
driven by time $t$ plus a cycle part driven by discharge throughput $A$:

$$L = k_{cal}\,t^{z_{cal}} + k_{cyc}\,A^{z_{cyc}}$$

The rates may depend on temperature (Arrhenius), SOC (calendar) and C-rate (cycle). When
conditions change, the loss already accumulated is carried over. The $t^{1/2}$ form is
the usual description of film growth (M. Broussely et al., *J. Power Sources* 97–98,
13–21, 2001); power laws in throughput with Arrhenius temperature dependence follow
J. Wang et al., *J. Power Sources* 196(8), 3942–3948, 2011,
[doi:10.1016/j.jpowsour.2010.11.134](https://doi.org/10.1016/j.jpowsour.2010.11.134).

These are empirical laws, not mechanisms. They have no knee and no recovery after rest,
and they cannot represent a loss that decreases.

## Use

```python
from celltwin import AgeingRecord, UsageProfile, forecast_ageing

usage = UsageProfile.from_arrays(duration_days, throughput_ah, temperature_c)
observed = AgeingRecord.from_arrays(usage, capacity_loss)  # NaN where not measured
future = UsageProfile.from_arrays(future_days, future_ah, 25.0)
forecast = forecast_ageing(observed, future, threshold=0.2)
forecast.to_frame()
forecast.crossing_quantiles()  # first future interval reaching 20 % loss
```

- By default only the cycle rate and exponent are fitted. Separating calendar from cycle
  ageing, or fitting an activation energy or stress coefficient, needs records that
  differ in that respect; otherwise the diagnostics warn.
- `fit.loss_fitted` is `False`, with a warning, when the law predicts almost no loss
  because the observed losses are zero or negative.
- The bands come from a block bootstrap of the fit residuals. They describe scatter and
  parameter uncertainty **if the law is right**. They do not include the chance that it
  is not.
- `aged_parameters` makes circuit parameters for what-if simulation by lowering capacity
  and scaling every resistance by one factor. That scaling is an assumption, not
  something fitted.

## Results on NASA batteries 5, 6, 7 and 18

`python examples/nasa_ageing.py` (about 1 minute). Each law is fitted to the first 40 %
or 60 % of a cell's history and extrapolated over the rest **with the later throughput
taken as known**. Capacity is loss against the first discharge; end of life is the
first discharge below 1.4 Ah. See [the dataset page](datasets/nasa.md) for source and
citation.

![Capacity forecasts from 40 % of the history](images/nasa_ageing.png)

### Capacity: forecast RMSE (Ah), and share of later points inside the 5–95 % band

| Cell, fitted share | Power law (exponent) | Straight line | No further change |
|---|---|---|---|
| B0005, 40 % | 0.104, 98 % (1.8) | 0.173, 0 % | 0.231 |
| B0005, 60 % | 0.143, 27 % (1.8) | 0.081, 25 % | 0.122 |
| B0006, 40 % | 0.117, 66 % (1.1) | 0.044, 85 % | 0.224 |
| B0006, 60 % | 0.096, 55 % (1.1) | 0.065, 87 % | 0.145 |
| B0007, 40 % | 0.282, 22 % (2.0) | 0.119, 1 % | 0.179 |
| B0007, 60 % | 0.138, 6 % (1.6) | 0.040, 100 % | 0.098 |
| B0018, 40 % | 0.071, 80 % (0.8) | 0.044, 92 % | 0.194 |
| B0018, 60 % | 0.044, 96 % (1.0) | 0.051, 77 % | 0.065 |

The fitted power law beats a straight line in 2 of 8 forecasts and is worse than
assuming no further change in 3. The straight line beats "no change" in all 8. A 90 %
band should hold about 90 % of later points; for the power law it holds between 6 % and
98 %.

### End of life (discharge number, median and 5–95 %)

| Cell (actual) | Power law, 40 % | Power law, 60 % | Straight line, 40 % | Straight line, 60 % |
|---|---|---|---|---|
| B0005 (125) | 115 (99–143) | 113 (109–120) | not reached | 156 (140–∞) |
| B0006 (109) | 98 (89–113) | 102 (102–109) | 108 (102–116) | 104 (102–108) |
| B0007 (not in 168) | 110 (100–123) | 128 (122–137) | not reached | ∞ (168–∞) |
| B0018 (97) | ∞ (99–∞) | 102 (94–121) | 101 (93–112) | 100 (95–108) |

"∞" means beyond the 168 or 132 discharges in the record. For the three cells that
reached end of life, the actual value lies in the band in 4 of 6 power-law forecasts and
3 of 6 straight-line forecasts. For B0007, which never reached it, the power law
predicts that it would, both times.

### Resistance (Re + Rct from impedance): forecast RMSE (mΩ)

| Cell, fitted share | Power law | Straight line | No further change |
|---|---|---|---|
| B0005, 40 % / 60 % | 9.1 / 30.6 | 15.4 / 7.1 | 12.1 / 6.1 |
| B0006, 40 % / 60 % | 37.9 / 13.6 | 7.5 / 4.4 | 10.8 / 8.8 |
| B0007, 40 % / 60 % | 4.0 / 4.7 | 7.8 / 7.8 | 23.4 / 17.0 |
| B0018, 40 % / 60 % | no growth fitted | no growth fitted | 5.6 / 3.2 |

B0018's resistance falls after its first impedance test and stays below it for most of
the fitted part, so neither law can follow it (`loss_fitted` is `False`). On the other
three cells the power law is the best of the three in 3 of 6 forecasts (B0005 at 40 %,
B0007 at both).

## What these results mean

- Do not use these forecasts to decide when to retire a cell.
- The four cells share one temperature and charging protocol. Calendar ageing,
  temperature dependence and stress factors are **not validated at all**; they are
  tested only for implementation correctness on synthetic data.
- Four cells of one type are a very small sample. A dataset with several temperatures,
  rates and storage conditions is needed to say more.
