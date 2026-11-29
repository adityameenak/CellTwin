# Scientific validation

## Verification vs validation

- **Verification**: does the code solve the stated equations correctly? CellTwin
  checks this against analytical solutions and synthetic data with known parameters.
- **Validation**: do the equations describe real cells? This requires independent
  experimental data and has **not yet been done** in v0.1.0.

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
| NASA adapter | Struct-array parsing, date vectors, sign conversion, NASA capacity convention, complex EIS fits, missing values, malformed files (synthetic format fixture); real-file regression tests when data are present |

Run them with `pytest`.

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

### Equivalent-circuit model (pending)

The NASA data cannot validate the Thevenin model. They contain no OCV
characterization, and their 9–19 s sampling does not resolve RC time constants, even
for the square-wave discharges of batteries 25–28. ECM validation requires a public
dataset with OCV tests and fast-sampled dynamic or pulse profiles, with its licence
checked.
