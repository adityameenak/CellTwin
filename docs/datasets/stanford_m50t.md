# Stanford INR21700-M50T ageing data

Ten 4.85 Ah LG INR21700-M50T cells aged at 23 °C with a driving profile (UDDS) and
periodically characterized (C/20 discharge, HPPC pulses and impedance). CellTwin uses
it for its first check of capacity estimation on an **aged** cell.

## Source, licence and citation

- Data: [OSF project of the Stanford Energy Control Lab](https://osf.io/qsabn/?view_only=2a03b6c78ef14922a3e244f3d549de78),
  the link published with the data article.
- Licence: **CC BY 4.0**.
- Citation: Pozzato, G., Allam, A., Onori, S. (2022). "Lithium-ion battery aging dataset
  based on electric vehicle real-driving profiles", Data in Brief 41, 107995,
  doi: 10.1016/j.dib.2022.107995.

CellTwin does not redistribute the files.

## Download

The raw dataset is very large (the article gives 248.9 GB). The example needs four files
of cell G1, about 98 MB. Keep the folder names of the OSF project under
`datasets/external/stanford_m50t/` (git-ignored):

| File | Size |
|---|---|
| `diagnostic_tests/Diag_1/Capacity_test/INR21700_M50T_T23_Aging_0_05C_G1_Channel_3.xlsx` | 29.7 MB |
| `diagnostic_tests/Diag_1/HPPC_test/INR21700_M50T_T23_Aging_HPPC_G1_Channel_3.xlsx` | 18.0 MB |
| `diagnostic_tests/Diag_11/Capacity_test/` (same file name) | 37.7 MB |
| `diagnostic_tests/Diag_11/HPPC_test/` (same file name) | 12.9 MB |
| Optional: `cycling_tests/Cycling_1/G1/INR21700_M50T_T23_Aging_UDDS_SOC20_80_CC_3C_N25_G1_Channel_3.1.xlsx` | 46.7 MB |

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

## Capacity of an aged cell

`python examples/stanford_aged_capacity.py` (under a minute). Cell G1 at its first
check-up (cycle 0) and its eleventh (cycle 212).

- **Reference**: the C/20 discharge of each check-up.
- **Estimate**: `CapacityEstimator` on the HPPC test of the same check-up, which holds
  one-hour rests between discharge steps.
- **OCV curve**: the first check-up's C/20 discharge, also for the aged cell.
- **Prior** 4.85 ± 1.0 Ah; library default settings, fixed before the aged data were
  looked at.

![Measured and estimated capacity, and the change of the C/20 curve](../images/stanford_aged_capacity.png)

| Check-up | C/20 reference [Ah] | Estimate ± std [Ah] | Error | Segments |
|---|---|---|---|---|
| New, cycle 0 (consistency check) | 4.903 | 4.883 ± 0.224 | −0.4 % | 2 |
| Aged, cycle 212 | 4.600 | 4.530 ± 0.145 | −1.5 % | 2 |

Measured capacity fell by 6.2 % (0.30 Ah), the estimate by 7.2 % (0.35 Ah). For the new
cell the OCV curve and the reference come from the same check-up, so only the aged row
is a test.

### Sensitivity to the settings

Aged cell, new cell's OCV curve. These runs were made to see how much the result
depends on the settings, not to choose them.

| Settings | Estimate ± std [Ah] | Error | Segments |
|---|---|---|---|
| Defaults | 4.530 ± 0.145 | −1.5 % | 2 |
| Minimum SOC change 0.2 instead of 0.3 | 4.584 ± 0.142 | −0.3 % | 4 |
| Rest voltage standard deviation 30 mV instead of 10 mV | 4.577 ± 0.412 | −0.5 % | 2 |

With the aged cell's own C/20 curve, which a deployed twin would not have, the estimate
is 4.593 ± 0.169 Ah (−0.1 %).

### The error bar is probably too small

The estimator reads SOC from a rested voltage and by default assumes that reading is
good to 10 mV. Rested voltage minus the new cell's C/20 discharge curve, at the SOC
counted with the reference capacity, is larger than that:

| SOC | 0.2 to 0.9 | below 0.2 |
|---|---|---|
| New cell | 15 to 23 mV | 46 mV (SOC 0.11) |
| Aged cell | 20 to 46 mV | 69 mV (SOC 0.15), 139 mV (SOC 0.05) |

Part of a constant offset cancels, because capacity comes from the *difference* between
two rests, but the offset is not constant. With 30 mV assumed, the standard deviation is
0.41 Ah, larger than the capacity the cell lost.

### Driving data give no estimate

The first ageing record has one rest of 600 s or more (after the charge); its longest
other pause is 102 s. Capacity needs two rest points, so the estimator returns the
prior. Under this protocol, capacity could only be updated at check-ups.

## What this does and does not show

It shows that on one cell, at one aged check-up, the estimate stayed within 1.5 % of the
measured capacity using only the OCV curve measured when the cell was new.

It does **not** validate capacity tracking:

- one cell, one aged check-up (6 % fade) and two rest-to-rest segments;
- with the stated standard deviations, the estimated drop of 0.35 Ah is about 1.3
  standard deviations of the difference (treating the two estimates as independent),
  so it is suggestive, not conclusive;
- the input is a laboratory pulse test with one-hour rests, not normal use;
- resistance and SOC estimation were not tested on the aged cell.

The next step would be the other check-ups of cell G1, to see whether the estimate
follows the fade over time, and then other cells.
