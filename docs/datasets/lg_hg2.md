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

On the dataset page, download each temperature folder into
`datasets/external/kollmeyer_lg_hg2/<folder>/` (git-ignored). Only the `.mat` files
are used.

| Folder | Files | Size |
|---|---|---|
| `n20degC` | 70 | 95.1 MB |
| `n10degC` | 76 | 128.2 MB |
| `0degC` | 63 | 130.3 MB |
| `10degC` | 64 | 142.0 MB |
| `25degC` | 72 | 156.5 MB |
| `40degC` | 69 | 104.7 MB |

The 25 °C folder alone is enough for `examples/lg_hg2_validation.py`;
`examples/lg_hg2_temperature.py` needs all six (about 0.76 GB).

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
| HPPC at temperatures other than 25 °C | The file continues after the last pulse set with a warm-up to about 24 °C and a recharge | The temperature example keeps only the isothermal discharge part |
| 10 °C `LA92` | Missing current values and invalid timestamps; fails validation | Excluded |
| `Mixed3` at 0 °C and 10 °C | No file | — |
| 40 °C `Mixed4`–`Mixed8` (run 562) | 0.2–0.4 h runs delivering 0.19 Ah at about 23 °C, despite the file names | Excluded (start temperature differs from the calibration temperature) |
| −20 °C drive cycles | Current limited to about 6 A; runs end after about 1.6 Ah | Used as recorded |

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

### Model structure: SOC tables, hysteresis, a second RC branch, non-linear terms

Twelve candidate models were fitted on the same HPPC test, starting from the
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
| 1RC + hysteresis + Butler-Volmer | 21.3 mV | 5 | 29.7 mV | 17.8 mV | 57.5 mV | R0 16.7 mΩ, R1 29.9 mΩ, τ1 50 s, M 22.0 mV, γ 3.2, I0 3.71 A |
| 1RC + hysteresis + Butler-Volmer, R0 table | 19.7 mV | 12 | 28.3 mV | 15.7 mV | 56.3 mV | as above, R0 tabulated |
| 1RC + hysteresis + Butler-Volmer + concentration | 20.8 mV | 7 | 33.3 mV | 25.5 mV | 55.1 mV | R0 15.3 mΩ, R1 36.4 mΩ, τ1 80 s, M 22.0 mV, γ 3.0, I0 3.26 A, I<sub>lim</sub> 20.03 A, τ<sub>d</sub> 4.72 s |
| 1RC + hysteresis + Butler-Volmer + concentration, R0 table | 19.2 mV | 12 | 31.7 mV | 23.3 mV | 54.1 mV | as above, R0 tabulated |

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
- **A Butler-Volmer charge-transfer term** (see [Model theory](../theory.md)) is not
  selected at 25 °C. It moves part of the instantaneous resistance into a
  current-dependent term: R0 falls from 21.8 to 16.7 mΩ, and I0 = 3.71 A corresponds
  to a small-signal charge-transfer resistance RT/(F·I0) of 6.9 mΩ. The HPPC residual
  barely changes (21.5 → 21.3 mV without R0 table, 19.6 → 19.7 mV with it), and the
  tuning median gets slightly worse (27.5 → 28.3 mV). For information only, the test
  median is 28.3 mV (selected: 27.5 mV): slightly lower below SOC 0.2 (62.1 vs
  64.4 mV) but higher above it (13.9 vs 11.8 mV). At 25 °C the voltage-current
  relation of this cell is close enough to linear that the extra term does not pay
  off. It does at low temperature (next section).
- **A concentration overpotential** (on top of the Butler-Volmer term) is not selected
  either: tuning median 31.7 mV against 27.5 mV. It lowers the error below SOC 0.2
  (tuning 54.1 vs 57.1 mV; test, information only, 55.2 vs 64.4 mV) but raises it
  above SOC 0.2 (test 21.3 vs 11.8 mV). The fitted limiting current, 20.03 A, is only
  slightly above the largest HPPC current (18.0 A).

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
  with the high-current segments. A Butler-Volmer term was added later and does not
  help at 25 °C (above); see the next section for low temperatures.
- **OCV and capacity under dynamic load**: the drive-cycle diagnostic points to a
  systematic OCV-slope or capacity mismatch, especially below 20 % SOC.
- **Temperature**: see the next section.

## Results from −20 to 40 °C (temperature-dependent parameters)

Produced by `python examples/lg_hg2_temperature.py` (about 10 minutes; `--skip-loto`
skips the leave-one-temperature-out fits).

### Characterization and calibration per temperature

The structure selected at 25 °C (1RC + hysteresis + R0 tabulated over SOC) was fitted
to the isothermal discharge part of each HPPC test. Each calibration uses that
temperature's C/20 pseudo-OCV and capacity. The calibration temperature is the mean
measured cell temperature.

| Folder | Cell temperature | C/20 capacity | HPPC fit RMSE | with Butler-Volmer | Test cycles |
|---|---|---|---|---|---|
| `n20degC` | −19.6 °C | 2.492 Ah | 32.1 mV | 25.3 mV | 12 |
| `n10degC` | −10.2 °C | 2.561 Ah | 32.6 mV | 29.7 mV | 12 |
| `0degC` | −0.4 °C | 2.596 Ah | 24.3 mV | 23.8 mV | 11 |
| `10degC` | 9.2 °C | 2.646 Ah | 31.0 mV | 30.9 mV | 10 |
| `25degC` | 24.0 °C | 2.779 Ah | 19.6 mV | 19.7 mV | 7 |
| `40degC` | 38.6 °C | 2.687 Ah | 21.2 mV | 21.2 mV | 7 |

The "with Butler-Volmer" column is the same structure plus the charge-transfer term
(one scalar I0 per temperature, see [Model theory](../theory.md)). It lowers the
calibration residual substantially only at −20 and −10 °C.

| Parameter | −19.6 °C | −10.2 °C | −0.4 °C | 9.2 °C | 24.0 °C | 38.6 °C | Arrhenius Ea | R² |
|---|---|---|---|---|---|---|---|---|
| R0, SOC 0.3–0.7 [mΩ] | 127 | 63.3 | 39.4 | 29.0 | 20.1 | 17.5 | 22 kJ/mol | 0.94 |
| R1 [mΩ] | 191 | 37.9 | 25.9 | 39.4 | 27.9 | 22.4 | 18 kJ/mol | 0.57 |
| τ1 [s] | 194 | 30.4 | 29.2 | 55.3 | 45.9 | 43.6 | 9 kJ/mol | 0.18 |
| M [mV] | 17.4 | 26.5 | 24.7 | 35.7 | 22.0 | 26.6 | −3 kJ/mol | 0.16 |
| γ [–] | 176 | 70.3 | 54.0 | 3.62 | 3.28 | 3.54 | 50 kJ/mol | 0.83 |
| I0 (Butler-Volmer model) [A] | 0.150 | 0.453 | 1.53 | 2.93 | 3.71 | 6.19 | −41 kJ/mol | 0.91 |

R0 follows an Arrhenius trend (22 kJ/mol, R² = 0.94), rising about sevenfold from
38.6 °C to −19.6 °C. The other parameters do not follow one consistent trend.
- R1 and τ1 jump between neighbouring temperatures.
- The hysteresis rate γ switches between two regimes: 54–176 at 0 °C and below, about
  3.5 at 10 °C and above.

Each HPPC test alone does not determine R1, τ1 and the hysteresis parameters
consistently. Pooling information across temperatures is therefore attractive, which
motivates the global fit below.

The exchange current I0 rises about fortyfold from −19.6 to 38.6 °C and follows an
Arrhenius trend (−41 kJ/mol, i.e. growing with temperature; R² = 0.91). Its
small-signal charge-transfer resistance RT/(F·I0) is therefore about 146 mΩ at
−19.6 °C against 4.3 mΩ at 38.6 °C. This is consistent with thermally activated
charge transfer dominating the cold-temperature resistance, but the evidence is
indirect: I0 is a lumped fit parameter, not an independent measurement.

![Parameters versus temperature](../images/lg_hg2_temperature_arrhenius.png)

### Global Arrhenius fit

`fit_thevenin_arrhenius` fitted all six HPPC tests jointly in 51 s. It used one
reference value and one activation energy per parameter, an R0 SOC table with a shared
activation energy, and parameters scheduled on each sample's measured temperature.
The reference temperature was 5.6 °C (the centroid). Activation energies:

| Parameter | R0 | R1 | C1 | M | γ |
|---|---|---|---|---|---|
| E<sub>a</sub> [kJ/mol] | 29.6 | 24.0 | 22.8 | −2.8 | 17.7 |

Calibration RMSE per record: 39.9, 35.7, 27.6, 33.6, 23.7 and 29.5 mV (−20 to 40 °C).
These are higher than the independent per-temperature fits, as expected for a
constrained model.

**With the Butler-Volmer term** (one more reference value and activation energy, for
I0) the global fit took 17 s:

| Parameter | R0 | R1 | C1 | M | γ | I0 |
|---|---|---|---|---|---|---|
| E<sub>a</sub> [kJ/mol] | 32.2 | 26.5 | 0.7 | −4.0 | 16.5 | −20.5 |

Calibration RMSE per record: 31.0, 31.6, 26.8, 34.3, 22.5 and 27.4 mV, lower than
without the term at every temperature except 10 °C (34.3 vs 33.6 mV). The activation
energy of I0 in the joint fit (−20.5 kJ/mol) is about half that of the per-temperature
values (−41 kJ/mol), and the C1 activation energy drops from 22.8 to 0.7 kJ/mol. The
lumped parameters trade off against each other, so these energies should not be read
as material properties.

### Prediction of drive cycles not used for calibration

Six models were evaluated on the same test cycles, and B, C, E and F again with the
Butler-Volmer term (B+BV, C+BV, E+BV, F+BV), and B+BV, C+BV and E+BV with an added
concentration overpotential (B+BV+CO, C+BV+CO, E+BV+CO; results further below). Every model used the test
temperature's C/20 OCV and capacity, initial SOC 1 and initial hysteresis +1. No model
was selected using these results, so the table is a comparison, not an unbiased error
estimate for a "best" model chosen from it.

| Median RMSE [mV] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| A: 25 °C parameters everywhere | 333.9 | 195.5 | 99.3 | 53.4 | 27.5 | 25.9 |
| B: own-temperature calibration | 162.4 | 97.1 | 56.9 | 28.2 | 27.5 | 22.1 |
| C: per-temperature calibrations, scheduled on measured temperature | 85.6 | 103.0 | 55.6 | 27.9 | 26.5 | 22.4 |
| D: C without the test temperature's calibration | 223.9 | 74.1 | 40.9 | 42.9 | 32.2 | 46.0 |
| E: global Arrhenius fit | 113.1 | 77.6 | 41.9 | 38.6 | 30.3 | 33.6 |
| F: E without the test temperature's HPPC test | 184.4 | 92.1 | 35.1 | 51.3 | 31.4 | 39.7 |
| B+BV | 115.6 | 81.3 | 49.5 | 29.1 | 28.3 | 22.0 |
| C+BV | 91.8 | 84.6 | 47.8 | 28.1 | 28.1 | 22.2 |
| E+BV: global Arrhenius fit with Butler-Volmer | 82.7 | 62.0 | 40.0 | 35.5 | 25.3 | 25.6 |
| F+BV | 168.2 | 63.9 | 45.3 | 37.4 | 25.7 | 39.2 |

| US06 RMSE [mV] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| A | 397.0 | 246.1 | 138.6 | 69.3 | 25.6 | 43.0 |
| C | 137.5 | 129.1 | 72.0 | 38.8 | 24.8 | 26.5 |
| E | 121.4 | 100.3 | 62.5 | 54.5 | 35.0 | 49.8 |
| C+BV | 134.6 | 114.3 | 63.6 | 41.7 | 28.8 | 28.3 |
| E+BV | 119.4 | 101.0 | 65.5 | 51.3 | 24.4 | 32.7 |

![Prediction error versus temperature](../images/lg_hg2_temperature_rmse.png)

**Findings.**

- **Temperature-dependent parameters are essential.** With 25 °C parameters
  everywhere (A), the median error is 334 mV at −20 °C and 196 mV at −10 °C. Every
  temperature-aware model lowers it substantially.
- **Scheduling on the measured cell temperature matters most when cold.** At −20 °C,
  following the measured temperature (C) instead of the fixed calibration (B) cuts the
  error from 162 to 86 mV. The cell warms by up to about 5 °C during a drive cycle,
  and R0 changes steeply with temperature there.
- **With calibrations at every temperature** (models B, C and E):
  - Model C is lowest at −20, 10 and 25 °C, and within 0.3 mV of B at 40 °C.
  - The global Arrhenius fit (E) is better at −10 and 0 °C, where the per-temperature
    fits were poorly determined, but worse at 10 °C and above.
  - A single Arrhenius law per parameter is too rigid over −20 to 40 °C for this model
    structure.
  - At −10 and 0 °C, interpolating from neighbouring temperatures (D, F) is lower
    still. This reinforces that the own-temperature calibrations there are the weak
    link.
- **Unseen temperatures.** Leaving a temperature out (D, F) predicts interior
  temperatures with 31–92 mV. The extremes require extrapolation and are much worse:
  184–224 mV at −20 °C and 40–46 mV at 40 °C. At the extremes, Arrhenius extrapolation
  (F) does better than holding the nearest calibration (D).
- **Cold operation remains the main weakness.** Without the Butler-Volmer term the
  best model in each column has 74–86 mV at −10 and −20 °C, against 22–28 mV at 10 °C
  and above. At −20 °C the residual on US06 spikes to about ±500 mV during the
  high-current segments (figure below, model C without the term).

**Effect of the Butler-Volmer term.**

- **It helps at 0 °C and below.** For own-temperature calibrations (B → B+BV) the
  median falls by 29 %, 16 % and 13 % at −20, −10 and 0 °C. For the global Arrhenius
  fit (E → E+BV) it falls from 113.1 to 82.7 mV at −20 °C and from 77.6 to 62.0 mV at
  −10 °C.
- **The global fit benefits most.** E+BV is lower than E at all six temperatures. It
  has the lowest median of the ten models without a concentration term at −20, −10
  and 25 °C, and is within 5 mV of the lowest at 0 °C (F: 35.1 mV).
- **It is neutral or slightly worse at 10 °C and above** for the per-temperature
  models (B, C: within ±1.6 mV), consistent with I0 being large there and the
  voltage-current relation nearly linear. The 25 °C structure selection reached the
  same conclusion (previous section).
- **Unseen temperatures.** Leave-one-temperature-out with the term (F+BV) is lower
  than F at −20, −10, 10 and 25 °C (e.g. 92.1 → 63.9 mV at −10 °C), higher at 0 °C
  (35.1 → 45.3 mV), and similar at 40 °C.
- **US06 at −20 °C** improves less than the medians suggest (C: 137.5 → 134.6 mV; E:
  121.4 → 119.4 mV). The largest cold residuals remain. A symmetric charge-transfer
  term with a scalar I0 is not enough to explain them; candidate causes include
  concentration (diffusion) overpotential and the OCV and capacity used under dynamic
  load at low temperature.
- No model was selected on these test results; the comparison indicates which
  structures are worth carrying forward, not an unbiased error for a chosen model.

![US06 at -20 °C, model C](../images/lg_hg2_temperature_us06_n20.png)

**Effect of a concentration overpotential** (added to B+BV, C+BV and E+BV; models
B+BV+CO, C+BV+CO, E+BV+CO).

| Median RMSE [mV] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| B+BV | 115.6 | 81.3 | 49.5 | 29.1 | 28.3 | 22.0 |
| B+BV+CO | 120.9 | 71.1 | 44.1 | 34.0 | 29.2 | 24.3 |
| C+BV | 91.8 | 84.6 | 47.8 | 28.1 | 28.1 | 22.2 |
| C+BV+CO | 87.1 | 73.4 | 41.4 | 32.1 | 28.5 | 24.3 |
| E+BV | 82.7 | 62.0 | 40.0 | 35.5 | 25.3 | 25.6 |
| E+BV+CO | 83.3 | 60.9 | 37.5 | 33.2 | 23.8 | 26.3 |

| US06 RMSE [mV] | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| C+BV | 134.6 | 114.3 | 63.6 | 41.7 | 28.8 | 28.3 |
| C+BV+CO | 133.0 | 101.5 | 53.3 | 55.4 | 41.3 | 38.2 |
| E+BV | 119.4 | 101.0 | 65.5 | 51.3 | 24.4 | 32.7 |
| E+BV+CO | 121.9 | 96.5 | 60.7 | 47.3 | 21.4 | 32.3 |

- **Per-temperature calibrations.** The term lowers the median at −10 and 0 °C by
  11–13 % (B and C) but raises it at 10 and 40 °C by 9–17 %; above SOC 0.2 at 25
  and 40 °C the error rises from 13.5–14.4 to about 21 mV. At −20 °C it is mixed (C:
  −5 %; B: +5 %).
- **The fitted limiting current sits on its lower bound** (just above the largest
  HPPC current) at −20, −10, 0 and 10 °C: 6.01, 12.01, 18.02 and 17.42 A. Within this
  form the data favour more curvature than a limiting current above the applied
  currents allows, which suggests the Nernstian shape (curvature growing towards the
  limiting current) does not match the cell's behaviour. The diffusion time constant
  is 3.2–5.1 s at all temperatures.
- **Global Arrhenius fit.** E+BV+CO took 80 s. It lowers the calibration RMSE at
  every temperature (28.2, 30.4, 25.0, 33.3, 20.7 and 23.7 mV) and the test median
  at −10 to 25 °C by 1.8–6.5 %, but not at −20 or 40 °C (within 1 mV). Its limiting
  current is essentially independent of temperature (18.65 A, E<sub>a</sub> 0.6 kJ/mol),
  so at low temperature the term is nearly linear: a fast RC branch whose time
  constant rises steeply when cold (1.04 s at 5.6 °C, E<sub>a</sub> 49.7 kJ/mol).
- **The largest cold-temperature error is not reduced.** US06 at −20 °C stays at
  122–133 mV (C, E). The concentration term gives a moderate gain at −10 and 0 °C
  only.

**Diagnostic: where the cold error comes from.** An exploratory analysis (not part of
the shipped examples) compared C+BV with the −20 °C HPPC data inside each 10 s
discharge pulse. Simulated minus measured voltage drifts from start to end of the
pulse by about +15, +29, +39 and +58 mV at 0.8, 1.5, 3 and 6 A. The model's
instantaneous drop is too large and its build-up over the first seconds too small,
and the build-up grows less than proportionally with current. A Nernstian
concentration term grows *more* than proportionally, consistent with its limited
benefit here. A charge-transfer element with its own dynamics (double-layer
capacitance in parallel with the Butler-Volmer element) has the right qualitative
shape; an exploratory constant-parameter prototype of it gave mixed results (better at
−10 and 0 °C, worse at −20 and 25 °C), so it is not part of CellTwin.

### Next steps indicated by these results

- **Current-dependent dynamics beyond the tested terms**: the Butler-Volmer and
  concentration terms (both done) help at −10 and 0 °C but leave the largest −20 °C
  US06 residuals. The pulse diagnostic points to a dynamic charge-transfer element
  (double-layer capacitance) or an SOC-dependent exchange current as candidates.
- **Smoother temperature dependence for the dynamic parameters**: for example,
  Arrhenius laws for resistances combined with SOC tables, or regularization across
  temperature instead of independent fits.
- **A lumped thermal model**, to predict the cell temperature that the model currently
  takes from measurements.

## State estimation (EKF)

`examples/lg_hg2_state_estimation.py` (about 20 minutes) runs the extended Kalman
filter ([method](../state-estimation.md)) on the same held-out drive cycles as above.

**Protocol**

- **Model at each temperature**: model B+BV, i.e. 1RC + hysteresis + Butler-Volmer
  with R0 tabulated over SOC, calibrated on that temperature's trimmed HPPC test. The
  C/20 pseudo-OCV and capacity come from the same temperature.
- **Noise model**: σ<sub>V</sub> = 28.3 mV and τ<sub>c</sub> = 362 s. These are the
  median RMS value and correlation time of the 25 °C model's open-loop residuals on the
  tuning cycles Mixed1–4, from `EKFNoise.from_residuals`. They are used unchanged at
  all temperatures; process noise keeps its defaults. Nothing was tuned on test cycles.
- **Reference SOC**: Coulomb counting of the measured current from SOC 1 with the C/20
  capacity. It shares the current sensor's error and the capacity definition of the
  pseudo-OCV.
- **Test cycles**: as in the temperature comparison. At 25 °C Mixed1–4 (tuning) and the
  empty HWFET file are excluded; 10 °C LA92 fails data validation; the 40 °C Mixed4–8
  runs start at about 23 °C and are excluded.
- **Scenario 1, unknown initial SOC**: the filter starts 20 % into each record, under
  load, with SOC 0.5 ± 0.3 and hysteresis 0 ± 0.6. It is also run with the voltage error
  treated as white (τ<sub>c</sub> = 0), and with a current-offset state (prior
  0 ± 0.2 A).
- **Scenario 2, biased current sensor**: +0.1 A is added to the measured current, and
  the filter starts from the correct state (SOC 1 ± 0.01, hysteresis +1). It runs
  without and with the offset state (prior 0 ± 0.2 A, twice the injected offset). A
  control runs the offset-state filter on the unmodified current.

Median results per temperature are on the [state-estimation page](../state-estimation.md#validation-on-the-lg-18650hg2-20-to-40-c).
Per-cycle results are written to `examples/output/lg_hg2_state_estimation/`. At 25 °C,
scenario 1 (errors in % SOC, from 10 minutes after the start):

| Cycle | Initial error | First within 2 % | RMSE | Max error | Within 3σ |
|---|---|---|---|---|---|
| UDDS | −31.3 | first update | 0.57 | 1.65 | 1.00 |
| LA92 | −31.3 | first update | 0.38 | 1.10 | 1.00 |
| US06 | −30.6 | 935 s | 1.35 | 4.15 | 1.00 |
| Mixed5 | −32.0 | 552 s | 0.73 | 1.76 | 1.00 |
| Mixed6 | −28.0 | first update | 0.64 | 1.66 | 1.00 |
| Mixed7 | −27.5 | 830 s | 0.89 | 2.32 | 1.00 |
| Mixed8 | −39.6 | 1527 s | 1.37 | 4.22 | 1.00 |

The first update can remove most of the initial error at once. The prior is wide
(±0.3), and a single sample is not yet discounted for correlation.

**Findings**

- **10–40 °C**: median SOC RMSE 0.60–1.42 %, with every error inside the filter's 3σ
  bound.
- **0 °C and below**: 4–7 %. The model's voltage error is 1.7–4× the 25 °C noise
  model, so the estimate is biased and over-confident.
- **White-noise variant**: treating the model error as white converges faster but is
  1.3–2.3× less accurate at 10–40 °C, and only 6–12 % of its errors lie within 3σ.
- **Biased current sensor**: without an offset state the filter removes only 4–54 % of
  the Coulomb-counting drift (median per temperature).
- **With the offset state** the estimate exceeds the control's by 0.098–0.099 A
  (median, 0.1 A injected) at every temperature. The final SOC error matches the
  control's to within 0.06 % SOC: 1.0–2.1 % at 10–40 °C, with every error inside 3σ.
  Without an injected offset the filter infers −0.01 to −0.10 A, from model error or a
  real sensor offset.
- **Cost of the offset state**: with an unknown initial SOC and no injected offset it
  raises the median RMSE (25 °C 0.73 → 0.96 %, 40 °C 0.60 → 1.15 %, −20 °C
  5.77 → 10.01 %).

Next steps indicated by these results:

- **Joint estimation of offset and capacity** (a gain error of the current sensor looks
  like a capacity error).
- **A noise model that grows with model error**, e.g. per temperature.
- **Better cold-temperature models**: below 0 °C the filter cannot be more accurate
  than the model it runs.

## Parameter tracking

`examples/lg_hg2_parameter_tracking.py` (about 20 minutes) checks online capacity and
resistance estimation on the same test cycles:
[method and results](../parameter-tracking.md#results-on-the-lg-18650hg2-data). The
dataset holds one new cell, so no ageing is validated.
