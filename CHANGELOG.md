# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-05

First release on PyPI.

### Added

- `load_stanford_test` reads the capacity, pulse and ageing records of the Stanford
  INR21700-M50T ageing dataset (CC BY 4.0, downloaded by the user).
- `examples/stanford_aged_capacity.py` and its results page: a check of capacity
  estimation on one ageing cell over eleven check-ups. At the ten aged ones it read
  0.4–2.8 % low while the measured capacity fell 6 %. One cell is not a validation.
- `examples/stanford_aged_resistance.py`: the parameter tracker on the same cell. Its
  resistance did not grow, so it could not test growth tracking. With a calibrated
  hysteresis model and only a discharge OCV curve, capacity read 2.0–4.6 % high.
- `examples/samsung_50e_ageing.py` and its results page: resistance and capacity
  tracking on a cell whose resistance grew about 20 %. The resistance factor followed
  the growth, as did a model-free step ratio; capacity read about 3 % high, about half
  of it from the hysteresis correction at rests. Two ageing cells are not a validation.
- `CapacityEstimator` settings `rest_hysteresis_v` and `hysteresis_uncertainty`.
- `fit_thevenin_soc_dependent(smoothing_order=1)`: penalize differences between
  neighbouring SOC breakpoints, so thinly measured breakpoints keep their neighbours'
  value.
- `PseudoOCVResult.hysteresis_bound_v`: an upper bound on the hysteresis magnitude from
  a low-rate charge and discharge test.
- `examples/samsung_50e_rehearsal.py` and its results page: one ageing cell's records
  ingested in order and scored against pass marks. The twin did not pass, also with a
  model calibrated at three temperatures, which tracked resistance better on average.
  A revised model (resistances over SOC, bounded hysteresis) lets the corrections
  improve cycling predictions late in life; the rehearsal still does not pass.

### Changed

- With a hysteresis model, the capacity standard deviation now includes the uncertainty
  of the hysteresis correction, which does not average out over rests. It is larger than
  before; the capacity estimate is unchanged.
- `CapacitySegment` has a `soc_change_bias` field, and history files are written with
  `schema_version` 2. Version 1 files are still read.
- Releases are published to PyPI from GitHub by trusted publishing.

## [0.2.0] - 2026-12-03

Not published to PyPI.

### Added

- `ThermalParameters`, `AgeingParameters` and `ElectrochemicalModel` have `save` and
  `load` (versioned JSON, atomic writes, strict validation).
- `ModelVersion` is exported from `celltwin`; `CellHistory`, `HistoryRecord`,
  `ModelVersion` and `RecalibrationReport` from `celltwin.core`. The API reference now
  covers the OCV extraction and dataset adapter modules.
- Optional electrochemical models (`pip install celltwin[pybamm]`): `ElectrochemicalModel`
  runs PyBaMM's SPM and SPMe with CellTwin's conventions and adapts a parameter set to a
  cell; `fit_stoichiometry_window` and `fit_electrochemical` fit it. Runs stop, with NaN
  voltages, where the electrolyte is depleted. On the LG HG2 at 25 degC with another
  cell's parameter set they are **worse than the equivalent-circuit model**: the SPM
  matches it on one of seven drive cycles, and the fitted SPMe cannot finish them.
- `examples/lg_hg2_electrochemical.py`, a guide, and a CI job that installs PyBaMM.
- Lumped thermal model (`ThermalParameters`, `simulate_temperature`,
  `heat_generation_w`, `fit_thermal`) and coupled electrothermal simulation
  (`ElectroThermalModel`). On the LG HG2, median temperature RMSE on test cycles is
  0.12-0.43 K from the current alone; the fitted values are effective ones for that
  fixture.
- Semi-empirical ageing model (`AgeingParameters`, `UsageProfile`, `simulate_ageing`,
  `fit_ageing`, `forecast_ageing`, `aged_parameters`). On NASA batteries 5, 6, 7 and 18
  its forecasts are **not reliable**: the fitted power law beats a straight line in 2 of
  8 capacity forecasts. Calendar, temperature and stress dependence are unvalidated.
- `examples/lg_hg2_thermal.py`, `examples/nasa_ageing.py` and guides for both models.
- Digital-twin layer: `DigitalTwin.update` ingests records into a persistent
  `CellHistory` (capacity segments and resistance factor carried between sessions, a
  baseline for state-of-health ratios, factors tied to the parameter set they were
  measured against); `DigitalTwin.recalibrate` adopts refitted parameters only if they
  predict a separate record better, with `rollback`; `predict_ahead` gives voltage, SOC
  and cut-off-time quantiles from the filter's estimate.
- `ParameterTracker(resistance_baseline=...)` and
  `CapacityEstimator(previous_segments=...)`.
- `examples/lg_hg2_digital_twin.py` and a digital-twin guide.
  On one new LG cell the prediction bands are too narrow, badly so in the cold; nothing
  has been validated on an ageing cell.
- Online parameter tracking (`ParameterTracker`, `DigitalTwin.parameter_tracker`):
  `CapacityEstimator` measures total capacity from counted charge between rested-OCV
  readings by weighted total least squares; `ResistanceEstimator` measures a factor on
  R0 plus the Butler-Volmer drop from voltage changes over 1 s windows. Corrections go
  to the filter through `ExtendedKalmanFilter.set_parameter_corrections`; the tracker
  applies capacity by default and resistance only relative to a baseline or with
  `apply_resistance=True`.
- `examples/lg_hg2_parameter_tracking.py` and a parameter-tracking guide.

### Changed

- EKF checkpoints use schema version 2, which adds the parameter corrections; version 1
  files are still read.

### Fixed

- `fit_ageing` failed with a misleading message if any record had no observed loss.
- `UsageProfile` and `AgeingRecord` built directly, not through `from_arrays`, were not
  validated.
- `measured_heat_w` accepted a negative or infinite capacity and returned wrong heat.
- `fit_thermal` and `fit_electrochemical` rejected bounds that excluded their own
  default initial guess.
- An `ambient_c` of the wrong length raised a NumPy error instead of `ParameterError`.
- Results from one prepared electrochemical record shared their time, current and SOC
  arrays with each other and with the caller.

### Also added since 0.1.0

- Live EKF checkpoint/resume: self-contained, versioned JSON preserves model, noise,
  mean, full covariance, previous input/temperature/time, fixed capacity and last
  voltage-update time. Atomic writes and strict structural/numerical validation.
- Exact restart tests across all model types, both input interpolations, optional
  current bias and missing-voltage gaps, including a fresh Python process. The SDK
  quickstart now demonstrates resuming an online filter midway through a record.

- SDK persistence: `DigitalTwin.save` / `DigitalTwin.load` with versioned JSON for
  all parameter types, OCV, operating settings and calibration provenance. Atomic
  writes, explicit overwrite, strict format validation and prediction round-trip tests.
  Model snapshots do not contain raw data, result histories or a running EKF.
- `py.typed`, package and consumer mypy checks, and a CI job validating the sdist/wheel
  in a fresh virtual environment outside the source checkout.
- Standalone `examples/sdk_quickstart.py`, persistence/API compatibility documentation,
  and expanded API reference. Constructor validation for interpolation and rest threshold;
  explicit guidance when a temperature model is passed to SOC-only fitting.

- State estimation: `ExtendedKalmanFilter` estimates SOC and every other model state
  (RC voltages, hysteresis, diffusion state) from measured current, voltage and,
  where needed, temperature.
  - Works with constant, SOC-dependent and temperature-dependent parameters and with
    the Butler-Volmer and concentration terms.
  - Uses the simulator's exact discretization, so without updates it reproduces
    `TheveninModel.simulate`. Joseph-form covariance update.
  - Batch (`run` → `StateEstimationResult`) and online (`reset`/`step` →
    `StateEstimate`) use. Missing voltages skip the update and are never filled.
  - `EKFNoise` noise model, including a voltage-error correlation time that inflates
    the update variance for autocorrelated model error. `EKFNoise.from_residuals` and
    `voltage_error_statistics` identify it from open-loop residuals.
  - Optional current-sensor offset state (`current_bias=True`, state `i_bias`,
    random walk `EKFNoise.current_bias_rate`); all state equations and the voltage
    use the corrected current.
  - `DigitalTwin.estimate_states` and `DigitalTwin.state_estimator`.
  - `examples/lg_hg2_state_estimation.py`: unknown-initial-SOC and biased-current-sensor
    scenarios on held-out LG HG2 drive cycles at six temperatures, with and without the
    offset state.
- `OCVCurve.derivative` builds the PCHIP derivative once and caches it.
- Concentration (diffusion) overpotential: a dimensionless diffusion state x with
  τ_d dx/dt = I/I_lim − x (integrated exactly) and η_c = (RT/F)·ln((1+x)/(1−x)),
  using the measured cell temperature. Two new parameters: limiting current `ILIM`
  (`limiting_current_a`) and diffusion time constant `TAUD` (`diffusion_time_s`).
  - Supported in constant, SOC-dependent and temperature-dependent parameters, in
    `fit_thevenin`, `fit_thevenin_soc_dependent`, `fit_thevenin_arrhenius` and
    `DigitalTwin`.
  - Where the limiting current is sustained (|x| ≥ 1) the terminal voltage is NaN
    and an `OperatingLimitWarning` is issued. By default the fitted `ILIM` is bounded
    below by the largest calibration current (`limiting_current_floor`).
  - `SimulationResult` reports `diffusion_state` and `concentration_overpotential_v`.
    `concentration_overpotential` and `integrate_diffusion_state` are exported from
    `celltwin.models`.
  - LG HG2 examples include the term (25 °C structure selection; B, C and E at all six
    temperatures).
- Current-dependent resistance: optional symmetric Butler-Volmer charge-transfer
  overpotential η = (RT/αF)·asinh(I/2I0), α = 0.5, using the measured cell
  temperature. One new parameter, the cell-level exchange current I0 [A]
  (`exchange_current_a`, symbol `I0`).
  - Supported in `TheveninParameters`, `SOCDependentParameters` (scalar I0) and
    `TemperatureDependentParameters` (I0 interpolated in temperature).
  - `TheveninModel.simulate` requires `temperature_c` when the term is present and
    reports `charge_transfer_overpotential_v`. `charge_transfer_overpotential` is
    exported from `celltwin.models`.
  - `fit_thevenin`, `fit_thevenin_soc_dependent` and `fit_thevenin_arrhenius` estimate
    `I0`. The first two take a new `temperature_c` argument; the global fit uses each
    record's measured temperature. `DigitalTwin` passes the dataset temperature
    automatically.
  - LG HG2 examples compare models with and without the term (25 °C structure
    selection and all six temperatures).
- `TemperatureDependentParameters`: one parameter set per calibration temperature
  (constant or SOC tables), with piecewise-Arrhenius interpolation (ln p linear in 1/T)
  and end values held.
  - `TheveninModel.simulate(temperature_c=...)` schedules parameters on the measured
    cell temperature.
  - `DigitalTwin.evaluate` uses the dataset's temperature automatically.
- `fit_arrhenius` / `ArrheniusFit`: apparent activation energies of calibrated
  parameters.
- `fit_thevenin_arrhenius` / `CalibrationRecord` / `ArrheniusModelFit`: joint fit of
  Arrhenius laws (reference value plus activation energy per parameter, optional
  shared-activation R0 SOC table) to several calibration tests. It uses each sample's
  measured temperature and defaults to a centroid reference temperature.
- `examples/lg_hg2_temperature.py`: calibration at all six LG HG2 temperatures and a
  six-model comparison on held-out drive cycles, including two
  leave-one-temperature-out variants. Data problems found (10 °C LA92, 40 °C Mixed4–8,
  missing Mixed3) are documented.
- Optional second RC branch (`r2_ohm`, `c2_farad`) and one-state hysteresis
  (`hysteresis_v` M, `hysteresis_rate` γ) in `TheveninParameters` and
  `SOCDependentParameters`.
  - Exact discrete-time integration (`integrate_hysteresis`).
  - `initial_hysteresis` in simulation, fitting and evaluation.
  - Per-branch voltages and the hysteresis state in `SimulationResult`.
- `fit_thevenin` estimates `R2`, `C2`, `M` and `GAMMA`; the model structure follows from
  the estimated or supplied symbols.
  - `fit_thevenin_soc_dependent` tabulates R2/C2 and estimates M/γ as scalars.
  - A note is issued when RC branch 1 ends up slower than branch 2.
- LG HG2 example: model-structure selection over eight candidates, plus a drive-cycle
  calibration diagnostic.
  - The selected model (1RC + hysteresis + R0(SOC)) lowers the test median RMSE from
    34.0 to 27.5 mV and US06 from 42.3 to 25.6 mV.
  - The second RC branch does not improve prediction when calibrated on HPPC.

- `SOCDependentParameters`: R0, R1 and C1 as look-up tables over SOC. Linear
  interpolation, end values held.
  - `TheveninModel` simulates them with midpoint-SOC evaluation of the exact RC update
    (second-order accurate, unconditionally stable).
- `fit_thevenin_soc_dependent` and `DigitalTwin.fit(model="thevenin_soc")`: estimate the
  tables by bounded least squares.
  - Warm start from a constant fit.
  - Optional smoothness penalty, scaled as an RMS-voltage weight.
  - Per-breakpoint identifiability diagnostics.
- LG HG2 example: SOC-dependent candidates selected on tuning cycles and reported on
  separate test cycles.
  - R0(SOC) lowers the test median RMSE from 34.0 to 32.7 mV and improves all seven
    test cycles.
  - Full R0/R1/C1 tables overfit and are not selected.
- `FitResult.notes`; `DigitalTwin.set_parameters(parameters=...)`.
- `celltwin.data.adapters.mcmaster`: adapter for McMaster University cell-test exports.
  - Verified on the LG 18650HG2 dataset (CC BY 4.0).
  - Charge-positive current is converted on import.
  - Repeated cycler timestamps follow a documented keep-last policy, recorded in the
    metadata.
  - Includes file-name parsing and test lookup.
- `celltwin.estimation.pseudo_ocv_from_low_rate_test`: OCV-SOC curve from a C/20
  discharge/charge test (branch average, each branch normalized by its own throughput).
- `examples/lg_hg2_validation.py`: first experimental validation of the 1RC model.
  - Calibrated on HPPC; predicts 11 unseen drive cycles at 25 °C.
  - Median RMSE 34.0 mV over the whole cycle; 14.7–22.3 mV between 20 % and 100 % SOC,
    66.2 mV below 20 %.
- LG 18650HG2 dataset documentation page with observed data characteristics and results.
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

### Changed

- Fit summaries collapse fixed tables that are constant across breakpoints.
- Correlation warnings are capped at ten, with a count of the rest.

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
