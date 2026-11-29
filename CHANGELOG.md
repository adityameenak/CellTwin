# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-29

First development release: a calibrated static equivalent-circuit model.

### Added

- `CyclingData`: standardized representation of cycling data with a documented schema
  and discharge-positive current convention.
- CSV/DataFrame import with `ColumnMapping` (column names, units, absolute timestamps,
  sign-convention conversion) and a `ValidationReport` covering missing values,
  unparseable values, duplicates, non-monotonic timestamps, sampling gaps and
  implausible ranges. Data are never silently filled or dropped.
- Preprocessing: operating-mode identification, step labelling, Coulomb counting,
  throughput integration and per-cycle statistics (capacity, energy, efficiencies).
- `OCVCurve` with PCHIP/linear interpolation, derivative and inverse, with no
  extrapolation.
- `TheveninModel`: first-order RC model with an exact discretization (zero- or
  first-order hold) for irregular sampling, plus operating limits.
- `fit_thevenin`: bounded nonlinear least squares for R0, R1, C1 and initial SOC, with
  standard errors, correlations and identifiability warnings; error metrics.
- `DigitalTwin` workflow object: load, set OCV, fit, simulate, evaluate on independent
  data (warns on calibration-data reuse and temperature mismatch), plot.
- Reproducible, labelled synthetic datasets (HPPC-style, dynamic, constant-current).
- Publication-style Matplotlib figures.
- End-to-end example, test suite, documentation and GitHub Actions CI.
