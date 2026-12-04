# Saving and loading models

A calibrated model can be reused without repeating its fit:

```python
cell.save("cell-model.json")
restored = DigitalTwin.load("cell-model.json")
result = restored.simulate(current=[0.0, 1.0, 1.0], time=[0.0, 1.0, 60.0], initial_soc=0.8)
```

Import `DigitalTwin` from `celltwin`. Both an OCV curve and parameters must be set
before saving. Known parameters supplied through `set_parameters` can also be saved;
calibration is not required.

## What a snapshot preserves

- Cell name, chemistry label and nominal capacity in Ah.
- OCV SOC/voltage points, interpolation method and name.
- Constant, SOC-dependent or temperature-dependent parameter sets, including the
  optional second RC branch, hysteresis, Butler–Volmer and concentration terms.
- Current interpolation, rest-current threshold and operating limits.
- The last calibration dataset's content hash and mean temperature, so warnings
  about evaluating on calibration data and temperature mismatch still work.

Units follow the API's labelled engineering units: seconds, amperes, volts, ohms,
farads, Ah and degrees Celsius; SOC and hysteresis/diffusion states are dimensionless.
The format explicitly records the discharge-positive current convention. It retains
both the cell's nominal capacity and the model's capacity values without equating them.

Raw measurements, fit diagnostics, result histories and a running filter's state are
**not** included. Keep experimental records and calibration reports separately for
reproducibility. After loading, `fit_result` is `None` and history lists are empty.
`plot_results()` needs a new evaluation or fit. A loaded model can create a **new**
EKF via `state_estimator()`; it does not resume an existing filter. Use the separate
[EKF checkpoint API](#resuming-a-live-ekf) to persist an in-progress session.

## File behavior and compatibility

The file is UTF-8 JSON, not pickle. It contains `format: "celltwin.model"`,
`schema_version: 1` and the producing `celltwin_version`. The schema version is
independent of the package version. Version 1 readers reject unknown schema versions,
unknown/missing fields, duplicate JSON fields, non-finite values, and invalid model
parameters. Schema migrations will be explicit when introduced; do not change the
version number manually to bypass validation.

Writes use a temporary file in the destination directory and publish it atomically.
Parent directories must exist. Existing files are protected by default:

```python
cell.save("cell-model.json", overwrite=True)  # explicit replacement
```

`ModelFormatError` (from `celltwin.exceptions`) identifies malformed or unsupported
model documents. Filesystem errors such as `FileNotFoundError`, `FileExistsError` and
`PermissionError` propagate normally. Missing OCV/parameters raise
`ModelNotCalibratedError`. Loading revalidates the model; it does not execute code.

## Thermal, ageing and electrochemical settings

These are separate small documents; a model snapshot does not contain them.

```python
thermal.save("thermal.json")  # ThermalParameters
ageing.save("ageing.json")  # AgeingParameters
electrochemical.save("spm.json")  # ElectrochemicalModel

ThermalParameters.load("thermal.json")
AgeingParameters.load("ageing.json")
ElectrochemicalModel.load("spm.json")  # needs PyBaMM
```

Only the parameters are stored, not the fit diagnostics or data behind them. An
electrochemical document names its PyBaMM parameter set rather than copying it, and
records the PyBaMM version: another version may predict differently. The file rules
(versioned JSON, atomic writes, `overwrite=True` to replace, `ModelFormatError` for
anything malformed) are the same as for model snapshots.

## SDK compatibility scope

CellTwin remains an alpha package. The public entry points exported by `celltwin`,
its subpackages and `celltwin.exceptions`, and the modules in the
[API reference](api.md), are intended for consumers. Names beginning with `_` are
internal. API changes will be recorded in the changelog;
there is no stable 1.x API promise yet. Pin the package version used for a study.

The distribution includes `py.typed`. CI runs mypy over the package and a small
consumer API example; this is not a claim of strict typing everywhere. Dynamic
pandas/JSON boundaries and SciPy calls still use some `Any` types.

## Cell history

`cell.history.save(path)` writes the estimates collected by
[`DigitalTwin.update`](digital-twin.md) as a third, separate artifact
(`CellHistory.load` reads it back): one record per ingested measurement file, the
capacity segments and the baseline. It holds content hashes, not measurements. A saved
model contains neither the history nor earlier model versions from recalibration.
History files have `schema_version: 2`; version 1 files are still read, with no common
[hysteresis uncertainty](parameter-tracking.md#the-hysteresis-correction) on their segments.

## Resuming a live EKF

An EKF checkpoint is a separate, self-contained artifact. No model file is needed
alongside it:

```python
from celltwin import ExtendedKalmanFilter

# estimator has already been initialized and processed some measurements.
estimator.save_checkpoint("filter.json")

# In another Python process:
estimator = ExtendedKalmanFilter.load_checkpoint("filter.json")
estimate = estimator.step(next_time_s, next_current_a, next_voltage_v, next_temperature_c)
```

Save after `reset()` (a prior before the first sample) or after a successful `step()`.
After restoring a processed stream, supply the **next** sample with a strictly later
timestamp on the same time axis. Do not replay the last sample. Do not call `reset()`
or `run()` to resume: both intentionally replace the restored state. `step()` accepts
NaN voltage and skips that update, as before. A long time gap is propagated using
the configured current interpolation; a checkpoint does not invent unrecorded inputs.

The checkpoint preserves:

- Model parameters and OCV curve, including all SOC/temperature tables and optional terms.
- Current interpolation and every `EKFNoise` setting.
- State names/order and mean, including the optional current-sensor offset.
- The **full covariance matrix**, including cross-covariances.
- Previous timestamp, measured current, and temperature when required.
- Capacity fixed at the first sample, and the most recent voltage-update timestamp.

The last update time may precede the last sample when voltage is missing. Keeping it
preserves the correlated-error noise inflation. Likewise, temperature-dependent
capacity must retain its original value rather than being recomputed at restart.

The format is `celltwin.ekf`, schema version 2, with a producing package version.
Version 2 adds `corrections` (the capacity and resistance factors set by
[parameter tracking](parameter-tracking.md)); version 1 files are still read, with
both factors equal to 1. The memory of the parameter estimators themselves (resistance
variance, capacity segments) is not saved. Model snapshots and checkpoints are not interchangeable. Validation checks finite
values, state dimensions/order, covariance symmetry and positive semidefiniteness,
noise parameters, and input/timing/capacity consistency. Covariance checks allow only
scale-relative floating-point roundoff (100 × state count × machine epsilon × largest
absolute covariance entry). Accepted values are restored unchanged; there is no PSD
projection or covariance reconstruction from standard deviations. Non-finite state
cannot be saved. Finite SOC/diffusion states outside their model domain are preserved
for processed streams, matching the filter's existing domain handling rather than
silently clipping them.

The atomic-write, explicit-overwrite, filesystem-error and `ModelFormatError` behavior
is the same as model snapshots. An uninitialized filter raises `ParameterError` on
save. Checkpoints store no raw measurements or historical result arrays. They do not
change the calibrated parameters, and do not provide a cell database or concurrent
session coordination. Call save between steps in a single owning thread.

Restart tests compare every subsequent mean and covariance with uninterrupted runs,
including a separate Python process, irregular sampling, both current interpolations,
missing voltage, and all model structures. Exact equality is verified in the same
numerical environment; across package/NumPy/SciPy versions, numerical behavior can
change. Pin versions for reproducible studies. The standalone SDK quickstart now
checkpoints and resumes halfway through its online run.
