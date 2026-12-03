# Stanford INR21700-M50T ageing data

Ten 4.85 Ah LG INR21700-M50T cells aged at 23 °C with a driving profile (UDDS) and
periodically characterized (C/20 discharge, HPPC pulses and impedance). CellTwin uses
it to check capacity estimation on an **ageing** cell.

## Source, licence and citation

- Data: [OSF project of the Stanford Energy Control Lab](https://osf.io/qsabn/?view_only=2a03b6c78ef14922a3e244f3d549de78),
  the link published with the data article.
- Licence: **CC BY 4.0**.
- Citation: Pozzato, G., Allam, A., Onori, S. (2022). "Lithium-ion battery aging dataset
  based on electric vehicle real-driving profiles", Data in Brief 41, 107995,
  doi: 10.1016/j.dib.2022.107995.

CellTwin does not redistribute the files.

## Download

The raw dataset is very large (the article gives 248.9 GB). The results below use two
files from each of cell G1's eleven check-ups, about 565 MB. Keep the folder names of
the OSF project under `datasets/external/stanford_m50t/` (git-ignored):

| Folder `diagnostic_tests/Diag_1` to `Diag_11` | Size each |
|---|---|
| `Capacity_test/INR21700_M50T_T23_Aging_0_05C_G1_Channel_3.xlsx` | 29.7 to 40.1 MB |
| `HPPC_test/INR21700_M50T_T23_Aging_HPPC_G1_Channel_3.xlsx` | 12.9 to 18.0 MB |

The example runs with only `Diag_1` and `Diag_11` (about 98 MB) and includes whichever
others are present. Optional, for the last section:
`cycling_tests/Cycling_1/G1/INR21700_M50T_T23_Aging_UDDS_SOC20_80_CC_3C_N25_G1_Channel_3.1.xlsx`
(46.7 MB).

## Usage

```python
from celltwin.data.adapters import load_stanford_test
from celltwin.estimation import pseudo_ocv_from_low_rate_test

folder = "datasets/external/stanford_m50t/diagnostic_tests/Diag_1"
c20 = load_stanford_test(f"{folder}/Capacity_test/INR21700_M50T_T23_Aging_0_05C_G1_Channel_3.xlsx")
ocv = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v, method="discharge")
```

The files are Arbin `.xlsx` exports. The adapter reads the `Channel_*` sheets with the
standard library and converts the cycler's charge-positive current to CellTwin's
discharge-positive convention. EIS files are not read.

## Capacity as the cell ages

`python examples/stanford_aged_capacity.py` (under a minute). Cell G1 at its eleven
check-ups, from cycle 0 to cycle 212.

- **Reference**: the C/20 discharge of each check-up.
- **Estimate**: `CapacityEstimator` on the HPPC test of the same check-up, which holds
  one-hour rests between discharge steps. Each check-up is estimated on its own.
- **OCV curve**: the first check-up's C/20 discharge, for every check-up.
- **Prior** 4.85 ± 1.0 Ah; library default settings.
- **Compared with no update**: keeping the new cell's measured 4.903 Ah.

The settings were fixed before the check-up at cycle 212 was looked at, and left
unchanged for the nine in between, which were downloaded afterwards.

![Measured and estimated capacity over ageing, and the errors](../images/stanford_aged_capacity.png)

| Check-up | Cycle | C/20 reference [Ah] | Estimate ± std [Ah] | Error |
|---|---|---|---|---|
| 1 (consistency check) | 0 | 4.903 | 4.883 ± 0.224 | −0.4 % |
| 2 | 25 | 4.838 | 4.819 ± 0.217 | −0.4 % |
| 3 | 30 | 4.774 | 4.663 ± 0.162 | −2.3 % |
| 4 | 37 | 4.722 | 4.595 ± 0.150 | −2.7 % |
| 5 | 62 | 4.706 | 4.592 ± 0.152 | −2.4 % |
| 6 | 87 | 4.700 | 4.598 ± 0.152 | −2.2 % |
| 7 | 112 | 4.683 | 4.582 ± 0.149 | −2.2 % |
| 8 | 137 | 4.660 | 4.558 ± 0.147 | −2.2 % |
| 9 | 162 | 4.644 | 4.514 ± 0.140 | −2.8 % |
| 10 | 187 | 4.624 | 4.537 ± 0.145 | −1.9 % |
| 11 | 212 | 4.600 | 4.530 ± 0.145 | −1.5 % |

For the first check-up the OCV curve and the reference come from the same test, so it
is left out of the summaries below. Each check-up gave two rest-to-rest segments.

- Over the ten aged check-ups the error was **−2.1 % on average, 2.8 % at worst**. No
  update would have been +4.5 % on average and +6.6 % at the last check-up. The
  estimate was closer than no update at all ten.
- **Every error is negative**: the estimator reads low. This is a bias, not scatter,
  and its cause has not been established.
- The estimate follows the overall decline but distorts its shape. From cycle 0 to 37
  the measured capacity fell 0.18 Ah and the estimate 0.29 Ah; from cycle 37 to 212 the
  measured capacity fell 0.12 Ah and the estimate only 0.07 Ah.
- It does not resolve the steps between neighbouring check-ups: the estimate rises
  twice where the measured capacity falls.

### Sensitivity to the settings

Summaries over the ten aged check-ups. The other runs were made to see how much the
result depends on the settings, not to choose them.

| Run | Mean error | RMS error | Worst error |
|---|---|---|---|
| Defaults | −2.1 % | 2.2 % | −2.8 % |
| Minimum SOC change 0.2 instead of 0.3 | −0.8 % | 0.9 % | −1.6 % |
| Rest voltage standard deviation 30 mV instead of 10 mV | −1.2 % | 1.3 % | −1.9 % |
| Each check-up's own C/20 curve (a deployed twin would not have it) | −0.9 % | 1.1 % | −1.9 % |
| No update | +4.5 % | 4.7 % | +6.6 % |

Two of the settings would have done better than the defaults on every aged check-up.
They are not adopted: choosing them from these results would be tuning on the test data,
and a second cell is needed to tell whether they are better in general.

### What the error bars are worth

The estimator reads SOC from a rested voltage and by default assumes that reading is
good to 10 mV. It is not: between SOC 0.2 and 0.95, rested voltage minus the new cell's
C/20 discharge curve (at the SOC counted with the reference capacity) is 15 to 23 mV
for the new cell and reaches 46 mV by the last check-up. Below SOC 0.2 it is larger
still, up to 139 mV.

Even so, all ten aged estimates lie within one stated standard deviation (errors of
0.02 to 0.13 Ah against 0.14 to 0.22 Ah), partly because capacity comes from the
*difference* between two rests. This does not show the standard deviations are right:
the errors share one sign, one cell and one OCV curve, so the ten are far from
independent.

### Driving data give no estimate

The first ageing record has one rest of 600 s or more (after the charge); its longest
other pause is 102 s. Capacity needs two rest points, so the estimator returns the
prior. Under this protocol, capacity could only be updated at check-ups.

## What this does and does not show

It shows that on one cell, while it lost 6 % of its capacity, estimates from pulse tests
stayed within 3 % of the measured capacity using only the OCV curve measured when the
cell was new, and were closer than not updating.

It does **not** validate capacity tracking in general:

- one cell, ageing under one protocol, 6 % fade;
- the input is a laboratory pulse test with one-hour rests, not normal use;
- two segments per check-up, and a consistent bias of unknown cause;
- check-ups were estimated one at a time; combining them over the cell's life was not
  tested;
- resistance and SOC estimation were not tested on the aged cell.

The next step would be other cells of the dataset, to see whether the bias and the
sensitivity to the settings repeat.
