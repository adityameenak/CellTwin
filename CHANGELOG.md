# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `celltwin.data.adapters.nasa`: adapter for the NASA PCoE Li-ion Battery Data Set.
  - Loads `B00xx.mat` files into `NASABatteryRecord`.
  - Converts charge/discharge operations to discharge-positive `CyclingData`.
  - Summarizes capacity (NASA-reported vs CellTwin-integrated) and EIS resistances.
  - Documents format differences from the bundled README and the empirical meaning of
    the `Capacity` field (integral to the first loaded sample below 2.7 V).
- `discharge_capacity_to_cutoff`: discharge capacity until a voltage cut-off, ignoring
  rest-period recovery.
- `SERIES_COLORS` and `SEQUENTIAL_BLUES` plotting palettes.
- `examples/nasa_validation.py`: first analysis on experimental data. Integrated
  capacity agrees with NASA's values (median relative difference ≤ 1e-6 except
  square-wave cells 25–28, ≤ 1.2e-4); it also covers capacity fade, EIS trends, and
  why the dataset cannot validate ECM dynamics.
- Dataset documentation page with download, checksum, terms and citation.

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
