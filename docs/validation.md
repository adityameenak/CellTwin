# Scientific validation

## Verification vs validation

- **Verification**: does the code solve the stated equations correctly? CellTwin
  checks this against analytical solutions and synthetic data with known parameters.
- **Validation**: do the equations describe real cells? This requires independent
  experimental data. So far it covers **one cell**, the LG 18650HG2
  ([experimental results](#experimental-data)). The parameter tracker has also been
  checked on two ageing cells ([Samsung](datasets/samsung_50e.md),
  [Stanford](datasets/stanford_m50t.md)).

## Synthetic data

`celltwin.data.synthetic` generates reproducible datasets from the Thevenin model with
known parameters (R0 = 0.015 Ω, R1 = 0.010 Ω, C1 = 2000 F, Q = 3.0 Ah). The OCV curve
is an analytical function and is not fitted to any cell. Each dataset records
`metadata["synthetic"] = True` with its true parameters, noise level and seed.
Sampling is event-driven and jittered, so the estimator is always exercised on
irregular time steps.

Reference files are in `datasets/synthetic/` (see the README there).

!!! warning "Inverse crime"
    Fitting data produced by the same model structure verifies the estimator but
    cannot demonstrate model adequacy. Real cells exhibit SOC- and
    temperature-dependent parameters, multiple time constants and hysteresis, none of
    which the synthetic data contain.

## Automated tests

| Area | Test |
|---|---|
| RC solver | Constant-current step response vs \(I R_1 (1 - e^{-t/\tau})\) on random irregular grids, both interpolation modes (relative error ~1e-12) |
| | Relaxation from an initial polarization vs \(V_{p0} e^{-t/\tau}\) |
| | Current ramp vs closed-form solution (first-order hold), including the small-step series branch |
| SOC | Exact return to the initial SOC for zero-net-charge profiles; agreement with independent Coulomb counting |
| Stability | Step sizes from 1e-9 s to 1e6 s; polarization bounded by \(\max\lvert I\rvert R_1\) |
| Sign convention | Discharge lowers SOC and voltage below OCV; charge the opposite; wrong-sign data are detected during fitting |
| Limits | Stop/raise/warn behaviour; NaN (no extrapolation) outside the OCV domain |
| Capacity integration | Exact for constant current on irregular grids; trapezoid exact for ramps; per-cycle totals equal whole-record throughput |
| Estimation | Noise-free recovery (relative error < 1e-6); noisy recovery within 4 SE and 2 %; Monte Carlo coverage of 2σ intervals ≥ 80 % over 30 realizations; initial SOC recovery; fixed-parameter subsets |
| Identifiability | Coarse constant-current data trigger correlation, sensitivity and sampling warnings; zero current gives rank deficiency; estimates on bounds are flagged |
| Data | Unit conversion, column mapping, sign flip, datetime parsing, missing/duplicate/non-monotonic detection, no filling or dropping |
| Workflow | Full CSV-based calibration and validation; warnings on calibration-data reuse and temperature mismatch |
| Temperature dependence | Exact at calibration temperatures; piecewise-Arrhenius interpolation reproduces pure Arrhenius laws; end values held; constant temperature equals the isothermal snapshot; resistance follows instantaneous temperature; Arrhenius-fit recovery; leave-one-temperature-out on synthetic Arrhenius truth is exact; global Arrhenius fit recovers reference values and activation energies with self-heating, R0 tables and temperature-constant symbols; the centroid reference weakens parameter coupling |
| Second RC branch and hysteresis | Two-branch step response and hysteresis under constant current match closed forms (both interpolations); hysteresis direction, rest invariance and bounds; initial-state validation; constant 2RC tables equal constant 2RC; exact recovery of all seven parameters (R0, R1, C1, R2, C2, M, γ) from noise-free data; structure inference from supplied symbols; scalar hysteresis in SOC-dependent fits; the initial hysteresis state matters in prediction |
| Butler-Volmer charge transfer | Small-signal (RT/F·I0), Tafel and symmetry limits and temperature scaling of the overpotential; effective resistance falls with current; terminal voltage matches the closed form on irregular grids with varying temperature; temperature required; I0 interpolated in temperature; exact recovery of R0, R1, C1, M, γ, I0 from noise-free multi-amplitude pulses; scalar I0 in SOC-dependent fits; global Arrhenius fit recovers the I0 activation energy; `DigitalTwin` passes the measured temperature |
| Concentration overpotential | Linear, symmetry, domain (NaN at \|x\| ≥ 1) and temperature-scaling properties; exact diffusion-state step response on irregular grids (both interpolations); state stays inside the current range; terminal voltage matches the closed form; NaN plus warning when the limiting current is sustained; temperature required; temperature interpolation; exact recovery of all eight parameters (R0, R1, C1, M, γ, I0, I<sub>lim</sub>, τ<sub>d</sub>); default I<sub>lim</sub> bound; SOC-dependent fit with scalar I<sub>lim</sub>/τ<sub>d</sub>; global Arrhenius fit recovers their activation energies |
| State estimation (EKF) | Without measurements the filter mean reproduces the simulator to 1e-12 for constant, full (2RC, hysteresis, Butler-Volmer, concentration), SOC-table and temperature-dependent models in both interpolation modes; zero innovation from the exact initial state; measurement and prediction Jacobians match central differences; convergence from a 0.3 SOC error to < 1 % with a consistent NIS and > 95 % of errors within 3σ; a biased current sensor is corrected (error < 1/3 of Coulomb-counting drift); online `step` equals batch `run`; covariance symmetric positive semi-definite; hysteresis kept in [−1, 1]; missing voltages are predicted, not filled; SOC outside the OCV domain is counted; correlation time recovered from AR(1) residuals; current-offset state: Jacobians match central differences, after the first hour a 0.1 A offset is recovered within 0.02 A and inside 3σ and SOC stays within 0.5 %, no false offset on unbiased data, prior propagation without updates; `DigitalTwin` integration |
| SOC-dependent parameters | Table validation and interpolation; constant tables reproduce constant parameters to 1e-14 V; local relaxation and ohmic step at different SOC; second-order convergence of the midpoint scheme; exact recovery of 30 table values from noise-free data; noisy recovery; smoothing reduces roughness; unexcited breakpoints flagged |
| McMaster adapter and pseudo-OCV | `meas` struct parsing, file-name parsing, sign conversion, repeated-timestamp policy, symmetric-overpotential OCV recovery; real-file checks when data are present |
| NASA adapter | Struct-array parsing, date vectors, sign conversion, NASA capacity convention, complex EIS fits, missing values, malformed files (synthetic format fixture); real-file regression tests when data are present |

Parameter tracking, the digital-twin layer, thermal, ageing, electrochemical models and
persistence have their own test modules in `tests/`.

Run them with `pytest`. The electrochemical solver tests are skipped without PyBaMM.

## Reference example results

`examples/end_to_end_synthetic.py` with 1 mV voltage noise (seeded, reproducible):

- R0, R1 and C1 are recovered within 1 % of their true values.
- Prediction RMSE on the independent dynamic profile is about 1.0 mV, consistent with
  the injected 1 mV noise, with no visible structure in the residuals.
- A constant-current discharge sampled every 60 s (with \(\tau_1\) = 20 s) produces
  R0–R1 correlation of −0.995, a 60 % relative standard error on C1, and the
  corresponding warnings.

These numbers verify the implementation on synthetic data. They are not performance
claims for real cells.

## Experimental data

### NASA PCoE Battery Data Set: data pipeline (done)

On the [NASA PCoE Battery Data Set](datasets/nasa.md), CellTwin's import, sign
conversion and trapezoidal Coulomb counting reproduce NASA's independently computed
discharge `Capacity` values (capacity to 2.7 V):

- median relative difference ≤ 1e-6 for every battery except the square-wave cells
  25–28 (≤ 1.2e-4);
- 2,880 discharges of 34 batteries;
- regression-tested on batteries 5, 6, 7 and 18 (maximum ≤ 1.2e-5) when the files are
  present locally.

This is the first check of CellTwin on experimental data. It covers data handling and
capacity analysis only.

### Equivalent-circuit model: LG 18650HG2 at 25 °C (done)

The NASA data cannot validate the Thevenin model: there is no OCV characterization,
and the 9–19 s sampling does not resolve RC time constants. The
[LG 18650HG2 dataset](datasets/lg_hg2.md) (CC BY 4.0) provides C/20 OCV tests, HPPC
pulses and drive cycles sampled at 0.1 s. At 25 °C:

- **OCV**: averaged C/20 branches. Relaxed rest voltages lie a median 5.5 mV below it.
- **Calibration** on HPPC: R0 = 22.2 mΩ, R1 = 36.9 mΩ, τ1 = 62 s. Calibration
  residual is 11–14 mV RMS above 20 % SOC and 45 mV below.
- **Prediction** of 11 unseen drive cycles: median RMSE 34.0 mV over the whole cycle,
  and 18.3 / 22.3 / 14.7 / 66.2 mV in the 0.8–1 / 0.5–0.8 / 0.2–0.5 / 0–0.2 SOC bands.
  US06 is worst (42.3 mV).

**Model structure** (SOC tables, hysteresis, a second RC branch, a Butler-Volmer
term), selected on four
tuning cycles and reported on seven test cycles:

- The selected model (1RC + hysteresis + R0(SOC)) lowers the test median RMSE from
  34.0 to 27.5 mV. Above 20 % SOC it falls from 19.1 to 11.8 mV, below 20 % from 71.7
  to 64.4 mV, and on US06 from 42.3 to 25.6 mV. All seven test cycles improve.
- A second RC branch fits the HPPC test better but predicts worse (test median
  34.1–48.8 mV). Full R0/R1/C1 tables do worse on the tuning cycles and below 20 % SOC.
- A 2RC model calibrated on a drive cycle predicts well (18.8 mV), but with a
  non-physical branch (R2 on its bound, τ2 ≈ 41 h). It is reported only as a
  diagnostic of OCV/capacity mismatch under dynamic load.
- Neither a Butler-Volmer charge-transfer term nor an added concentration
  overpotential is selected at 25 °C (tuning median 28.3 and 31.7 vs 27.5 mV).

The remaining error points to the OCV/capacity description at low SOC and to
non-linear behaviour at high current that the tested structures do not capture.

### Temperature dependence: LG 18650HG2 from −20 to 40 °C (done)

The 25 °C structure was calibrated at six temperatures and six models were compared on
held-out drive cycles ([results](datasets/lg_hg2.md)).

- 25 °C parameters used everywhere give 334 mV median error at −20 °C.
- Per-temperature calibrations scheduled on measured cell temperature give 85.6, 103.0,
  55.6, 27.9, 26.5 and 22.4 mV from −20 to 40 °C.
- A global Arrhenius fit gives 113.1, 77.6, 41.9, 38.6, 30.3 and 33.6 mV; with a
  Butler-Volmer charge-transfer term, 82.7, 62.0, 40.0, 35.5, 25.3 and 25.6 mV.
- With per-temperature calibrations the Butler-Volmer term helps at 0 °C and below
  (−13 to −29 %) and is neutral above. The fitted exchange current follows an
  Arrhenius trend (−41 kJ/mol, R² = 0.91).
- An added concentration overpotential lowers the per-temperature medians at −10 and
  0 °C by 11–13 % and the global fit's at −10 to 25 °C by 1.8–6.5 %, but raises the
  per-temperature medians at 10 and 40 °C. It does not reduce the largest error (US06
  at −20 °C, 122–133 mV).
- Leave-one-temperature-out predictions reach 31–92 mV at interior temperatures and
  are much worse at the extremes.
- R0 follows an Arrhenius law (22 kJ/mol, R² = 0.94); R1, τ1 and the hysteresis
  parameters are not consistently identified across temperatures.

### State estimation: LG 18650HG2 from −20 to 40 °C (done)

An extended Kalman filter on the per-temperature models was run on held-out drive
cycles ([protocol](datasets/lg_hg2.md#state-estimation-ekf),
[results](state-estimation.md#validation-on-the-lg-18650hg2-20-to-40-c)). The noise model
was fixed from 25 °C tuning-cycle residuals before any test cycle was used. SOC is
compared with a Coulomb-counting reference.

- Unknown initial SOC (31–35 % error, started under load): median SOC RMSE after
  10 minutes is 0.60–1.42 % at 10–40 °C, with all errors within 3σ. At 0 °C and below it
  is 4.2–7.2 %, and the uncertainty is understated.
- Modelling the voltage error's correlation time improves accuracy 1.3–2.3× at 10–40 °C
  over a white-noise filter and makes its uncertainty consistent.
- A +0.1 A current-sensor offset: without an offset state 4–54 % of the
  Coulomb-counting drift is removed (median per temperature). With one, the filter
  attributes 0.098–0.099 A to the injected offset (median, relative to a control run
  without it). The final SOC error then matches the control's, which is 1.0–2.1 % at
  10–40 °C. The offset state costs accuracy when there is no offset to find.

One cell has been validated so far.

Online capacity and resistance estimation is checked on the same data
([results](parameter-tracking.md#results-on-the-lg-18650hg2-data)): against C/20
capacity, with an emulated resistance change and across temperatures. It has also run
on two ageing cells:

- [Samsung 50E](datasets/samsung_50e.md), 13 % capacity fade and about 20 % resistance
  growth: the resistance factor from ageing cycles followed the growth (2.3 % mean
  difference from 1 s pulses; a model-free step ratio gave 0.9 %), and capacity from
  check-ups read 3.2 % high on average, between 1 and 2 stated standard deviations off
  every time. About half of that bias comes from the hysteresis correction at rests.
- [Stanford M50T](datasets/stanford_m50t.md), 6 % capacity fade, no resistance growth:
  capacity read 0.4–2.8 % low without a hysteresis correction and 2.0–4.6 % high with a
  calibrated hysteresis model.

Two cells are not a validation.

### Prediction, thermal, ageing and electrochemical models

Each guide reports its own results, including where they are poor:

- [Digital-twin layer](digital-twin.md): prediction bands are too narrow, badly so in
  the cold.
- [Thermal model](thermal.md): tested for temperature rises of a few kelvin only.
- [Ageing model](ageing.md): capacity forecasts on the NASA cells are not reliable.
- [Electrochemical models](electrochemical.md): with another cell's parameter set they
  are worse than the equivalent-circuit model.
