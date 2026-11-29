# LG 18650HG2 (McMaster University)

Laboratory characterization data of a new 3 Ah LG 18650HG2 cell: C/20 OCV tests, HPPC
pulse tests, constant-current discharges and automotive drive cycles at six ambient
temperatures (40, 25, 10, 0, −10, −20 °C). This is CellTwin's first dataset for
validating the **equivalent-circuit model** itself.

## Source, licence and citation

- Dataset: [LG 18650HG2 Li-ion Battery Data](https://data.mendeley.com/datasets/b5mj79w5w9/2),
  Mendeley Data, version 2 (29 January 2020), DOI 10.17632/b5mj79w5w9.2.
- Licence: **CC BY 4.0**. The dataset asks that any use be appropriately referenced.
- Citation: Kollmeyer, P., Naguib, M., Skells, M. (2020). "LG 18650HG2 Li-ion Battery
  Data", Mendeley Data, V2, doi: 10.17632/b5mj79w5w9.2.
- Equipment, per the dataset: Digatron tester channel (75 A, 5 V) with voltage and
  current accuracy of 0.1 % of full scale; 8 cu.ft. thermal chamber; sense leads welded
  to the cell terminals; case temperature measured.

CellTwin does not redistribute the files.

## Download

On the dataset page, download the contents of the `25degC` folder (72 files,
156.5 MB: one `.mat` and one `.csv` per test) into
`datasets/external/kollmeyer_lg_hg2/25degC/`. That location is git-ignored. Only the
`.mat` files are used. The whole dataset is about 0.76 GB.

## Usage

```python
from celltwin.data.adapters import find_test, list_tests, load_mcmaster_test
from celltwin.estimation import pseudo_ocv_from_low_rate_test

folder = "datasets/external/kollmeyer_lg_hg2/25degC"
list_tests(folder)  # test, temperature, run, start time
c20 = load_mcmaster_test(find_test(folder, "C20DisCh"))
ocv = pseudo_ocv_from_low_rate_test(c20.time_s, c20.current_a, c20.voltage_v)
hppc = load_mcmaster_test(find_test(folder, "HPPC"))
```

The full calibration and validation workflow is `examples/lg_hg2_validation.py`.

## File structure and conventions

Each `.mat` file contains a struct `meas` with `Time` [s from file start], `TimeStamp`,
`Voltage` [V], `Current` [A], `Ah`, `Wh`, `Power` and `Battery_Temp_degC`. File names
encode the start date and time, a run number, the test, the ambient temperature and
the cell (`10-25-18_07.39 549_HPPC_25degC_LGHG2.mat`).

| Aspect | Observed in the 25 °C files | Adapter behaviour |
|---|---|---|
| Current sign | Discharge negative (charge-positive) | Negated on import |
| Sampling | 0.1 s in HPPC pulses and drive cycles; 10 s in HPPC rests and 1C tests; 60 s in C/20 tests and charges | Kept as recorded (irregular sampling is handled by the solver) |
| Repeated timestamps | Most files. Time never decreases. HPPC: 236 exact duplicate rows and 11 same-time pairs with differing readings | Last row of each repeat kept; counts recorded in `metadata["processing"]`; warning when differing rows are dropped |
| `HWFET` test at 25 °C | No drive cycle: 600 s at zero current | Load works; excluded from validation |
| HPPC SOC levels | 12 pulse sets (readme lists 15 levels) | — |
| HPPC charge pulses near full charge | Limited by 4.2 V (tapering current, sets 0–1) | Measured current is the model input, so no correction |
| HPPC discharge pulses near empty | Shortened to 6 s or omitted (sets 9–11) | As above |
| `Wh` in the HPPC file | Stored as `uint8` | Not imported |
| `Charge16` | Contains a 0.000 V sample | Not used |

## Results at 25 °C

Produced by `python examples/lg_hg2_validation.py`.

### Open-circuit voltage

The pseudo-OCV is the average of the C/20 discharge (2.779 Ah) and charge (2.968 Ah)
branches, each normalized by its own throughput. The C/20 discharge capacity
(2.779 Ah) defines SOC and is used as model capacity.

- Branch gap (hysteresis plus twice the overpotential): 28–38 mV from 50 % to 95 % SOC,
  66 mV at 20 %, 169–237 mV at 5–10 %.
- Eleven relaxed HPPC rest voltages (rests > 30 min, each following a discharge step)
  lie a median 5.5 mV below the averaged curve (range −38.3 to +0.2 mV). Above 30 % SOC
  they are within 0–12 mV. This is consistent with discharge-side hysteresis.

![OCV](../images/lg_hg2_ocv.png)

### Calibration (HPPC test, 100 % → ~0 % SOC)

| Parameter | Estimate | Std. error* |
|---|---|---|
| R0 | 22.15 mΩ | 0.04 mΩ |
| R1 | 36.89 mΩ | 0.31 mΩ |
| C1 | 1674 F | 10 F |
| τ1 = R1C1 | 61.7 s | |

\* Assumes i.i.d. residuals and a correct model, so it is far too small here, where the
residual is dominated by model error.

Calibration residual: 25.0 mV RMS overall (bias +8.4 mV). By SOC band: 13.0 mV (80–100 %),
11.1 mV (50–80 %), 13.8 mV (20–50 %), 45.3 mV (0–20 %). CellTwin flags R1 and C1 as weakly
informed: a 10 % change alters the RMS voltage by only 1.4 and 2.1 mV, below 10 % of
the residual RMS. The pulses are a small fraction of the 22 h record.

![HPPC pulse set](../images/lg_hg2_hppc_pulses.png)

After each current step the measured voltage relaxes with a fast component and a slow
tail lasting minutes. The single RC branch (τ1 ≈ 62 s) captures only the fast part,
and the model relaxes towards the averaged OCV, about 15 mV above the measured rest
voltage near 55 % SOC.

### Prediction of drive cycles not used for calibration

Each cycle starts from full charge and runs until about 7–8 % SOC.

| Cycle | RMSE [mV] | MAE [mV] | Max \|err\| [mV] | Bias [mV] | RMSE, SOC 0.8–1 | 0.5–0.8 | 0.2–0.5 | 0–0.2 | Max discharge [A] | ΔT [°C] |
|---|---|---|---|---|---|---|---|---|---|---|
| UDDS | 25.8 | 15.9 | 153.0 | +12.4 | 8.7 | 11.4 | 14.5 | 62.0 | 9.2 | 0.8 |
| LA92 | 27.3 | 17.4 | 176.4 | +4.1 | 17.3 | 16.3 | 14.7 | 52.3 | 12.1 | 1.3 |
| US06 | 42.3 | 35.4 | 132.3 | −16.8 | 45.8 | 42.2 | 36.3 | 45.5 | 17.9 | 2.9 |
| Mixed1 | 34.2 | 21.9 | 157.6 | +3.3 | 16.7 | 24.3 | 14.6 | 66.2 | 16.9 | 1.9 |
| Mixed2 | 26.1 | 16.3 | 129.3 | +0.6 | 14.2 | 25.5 | 11.7 | 56.3 | 16.4 | 2.4 |
| Mixed3 | 38.6 | 26.6 | 154.0 | +6.2 | 37.6 | 17.5 | 24.9 | 67.8 | 16.2 | 1.7 |
| Mixed4 | 33.8 | 22.0 | 145.2 | +4.3 | 18.3 | 24.5 | 20.2 | 64.8 | 16.4 | 1.8 |
| Mixed5 | 35.9 | 22.2 | 182.3 | +3.9 | 19.5 | 22.3 | 12.6 | 78.4 | 17.5 | 2.4 |
| Mixed6 | 34.0 | 22.3 | 138.9 | +6.1 | 33.5 | 13.1 | 22.3 | 71.7 | 15.9 | 1.9 |
| Mixed7 | 35.6 | 22.9 | 137.9 | +5.0 | 33.4 | 12.7 | 25.2 | 72.8 | 15.6 | 1.5 |
| Mixed8 | 33.1 | 19.1 | 231.8 | +6.8 | 12.7 | 25.8 | 14.3 | 80.6 | 15.1 | 1.4 |

Medians over the 11 cycles: 34.0 mV RMSE over the whole cycle; 18.3, 22.3, 14.7 and 66.2 mV
in the 0.8–1, 0.5–0.8, 0.2–0.5 and 0–0.2 SOC bands. For Mixed2 and Mixed3, 176 and 32
samples at the very start are excluded: initial regenerative charging pushes SOC
fractionally above 1, where the OCV is undefined and is not extrapolated.

![Validation RMSE](../images/lg_hg2_validation_rmse.png)

![US06 prediction](../images/lg_hg2_us06_prediction.png)

### Interpretation

- Above 20 % SOC the constant-parameter 1RC model predicts unseen drive cycles to about
  9–26 mV RMS, except US06 and parts of Mixed3/6/7 (up to 46 mV).
- **Below 20 % SOC** the error grows to 45–81 mV. Resistance and OCV slope change
  strongly there, and the pseudo-OCV is least certain.
- **US06**, the most aggressive profile (up to 17.9 A ≈ 6C, 2.9 °C self-heating), has a
  negative bias and a residual that oscillates with the high-current segments,
  indicating current-dependent (non-linear) overpotentials that a linear RC branch
  cannot represent.
- After each cycle the model relaxes 50–60 mV above the measured voltage (US06).
  Hysteresis and slow diffusion are missing from the model.

### Model structure: SOC tables, hysteresis and a second RC branch

Eight candidate models were fitted on the same HPPC test, starting from the
constant-parameter fit where relevant. SOC tables use breakpoints at SOC 0, 0.05, 0.1,
0.2, …, 1.0. Every test starts after a full CC-CV charge, so the initial hysteresis
state is +1. The candidate with the lowest median RMSE on four **tuning** cycles
(Mixed1–4) was selected and then evaluated on the seven remaining **test** cycles.

| Candidate | HPPC RMSE | Warnings | Tuning median | above SOC 0.2 | below SOC 0.2 | Parameters |
|---|---|---|---|---|---|---|
| 1RC (baseline) | 25.0 mV | 2 | 34.0 mV | 20.4 mV | 65.5 mV | R0 22.2 mΩ, R1 36.9 mΩ, τ1 62 s |
| 1RC, R0 table | 23.7 mV | 12 | 32.8 mV | 19.0 mV | 64.0 mV | |
| 1RC, R0/R1/C1 tables | 15.8 mV | 29 | 47.2 mV | 20.2 mV | 94.7 mV | |
| 1RC, R0/R1/C1 tables, smoothing 3 mV | 16.2 mV | 32 | 38.7 mV | 16.4 mV | 80.3 mV | |
| 1RC, R0/R1/C1 tables, smoothing 10 mV | 16.9 mV | 32 | 39.5 mV | 20.1 mV | 78.2 mV | |
| 1RC + hysteresis | 21.5 mV | 4 | 28.8 mV | 14.3 mV | 58.8 mV | R0 21.8 mΩ, R1 27.9 mΩ, τ1 46 s, M 22.0 mV, γ 3.3 |
| **1RC + hysteresis, R0 table** (selected) | 19.6 mV | 9 | **27.5 mV** | 12.7 mV | 57.1 mV | R1 27.9 mΩ, τ1 46 s, M 22.0 mV, γ 3.3 |
| 2RC | 24.4 mV | 4 | 53.0 mV | 50.3 mV | 54.3 mV | R1 5.1 mΩ, τ1 6 s, R2 60.9 mΩ, τ2 164 s |
| 2RC + hysteresis | 20.8 mV | 6 | 37.9 mV | 32.7 mV | 51.7 mV | R2 43.4 mΩ, τ2 123 s, M 21.8 mV, γ 3.0 |

Test cycles (not used for calibration or selection):

| Cycle | 1RC baseline | 1RC + hysteresis, R0 table |
|---|---|---|
| UDDS | 25.8 mV | 22.5 mV |
| LA92 | 27.3 mV | 22.6 mV |
| US06 | 42.3 mV | 25.6 mV |
| Mixed5 | 35.9 mV | 29.7 mV |
| Mixed6 | 34.0 mV | 27.5 mV |
| Mixed7 | 35.6 mV | 28.6 mV |
| Mixed8 | 33.1 mV | 28.5 mV |
| **Median** | **34.0 mV** | **27.5 mV** |

Test medians above / below SOC 0.2: 19.1 / 71.7 mV (baseline) and 11.8 / 64.4 mV
(selected). The example also prints every candidate's test medians, for information
only; selection never uses them.

![Baseline vs selected model](../images/lg_hg2_model_comparison.png)

![US06, selected model](../images/lg_hg2_us06_selected_prediction.png)

**What helped.**

- **Hysteresis** gave the largest single gain: tuning median 34.0 → 28.8 mV, and US06
  bias and oscillation are much reduced.
  - The fitted M = 22 mV is consistent with the C/20 charge/discharge branch gap
    (28–38 mV across mid SOC), which also contains resistive losses.
  - The fitted rate γ ≈ 3.3 is slow: the state moves by one e-fold per about 30 % SOC
    of throughput. This suggests the hysteresis term mainly represents the gradual
    transition from the charge branch (after the CC-CV charge) to the discharge branch
    over the first part of each discharge. It does not resolve individual regenerative
    pulses.
- **The R0 table** adds a further, smaller gain. The fitted R0 is 19.9–20.5 mΩ between
  30 % and 70 % SOC. It rises to 21.9 mΩ at 20 %, 25.6 mΩ at 10 % and 36.7 mΩ at 0 %,
  and is 24.6 mΩ at full charge.

**What did not help.**

- **Tabulating R1 and C1** fits the HPPC test much better, but the time constant swings
  between 5 and 281 s across neighbouring breakpoints. Prediction on the tuning cycles
  gets worse (38.7–47.2 vs 34.0 mV), as does the error below 20 % SOC on the test cycles
  (77–80 vs 72 mV). The overall test median is only marginally lower than the baseline
  (32.0–32.6 mV, information only) and well above the selected model's 27.5 mV.
- **A second RC branch**, calibrated on HPPC, makes prediction markedly worse (2RC:
  48.8 mV test median; 2RC + hysteresis: 34.1 mV), even though it lowers the HPPC
  residual. It settles on a large, slow branch (R2 43–61 mΩ, τ2 120–160 s). That
  branch is constrained mainly by the long low-current discharge steps and relaxations
  of the HPPC test, and it over-predicts the voltage drop on high-power drive cycles.

![SOC-dependent 1RC parameters](../images/lg_hg2_soc_parameters.png)

### Diagnostic: calibrating on a drive cycle

Calibrated on the Mixed1 tuning cycle instead of HPPC, a 2RC model predicts the test
cycles with a median RMSE of 18.8 mV (US06: 16.2 mV), but its parameters are not
physical: R2 reaches its 1 Ω upper bound with τ2 ≈ 147,000 s (about 41 h). An RC
branch that slow acts as a series capacitor, i.e. a voltage term proportional to
charge throughput. In effect it corrects the OCV slope or capacity for drive-cycle
operation; it does not describe relaxation. A single-RC model calibrated on the same
cycle does the same (τ1 ≈ 9,800 s). This calibration is therefore reported only as a
diagnostic. It indicates that part of the remaining error comes from the C/20
pseudo-OCV and capacity as used under dynamic load, not only from the circuit
dynamics.

### Next steps indicated by these results

- **Current-dependent (non-linear) resistance**: the US06 residual still oscillates
  with the high-current segments.
- **OCV and capacity under dynamic load**: the drive-cycle diagnostic points to a
  systematic OCV-slope or capacity mismatch, especially below 20 % SOC.
- **Temperature**: repeating the analysis at the other five temperatures will show how
  strongly the parameters depend on it.
