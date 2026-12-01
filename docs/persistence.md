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
EKF via `state_estimator()`; it does not resume an existing filter. Exact EKF resume
would additionally require covariance, previous input, capacity and timing state.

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

## SDK compatibility scope

CellTwin remains an alpha package. The public entry points exported by `celltwin`
and the documented functions in its submodules are intended for consumers. Names
beginning with `_` are internal. API changes will be recorded in the changelog;
there is no stable 1.x API promise yet. Pin the package version used for a study.

The distribution includes `py.typed`. CI runs mypy over the package and a small
consumer API example; this is not a claim of strict typing everywhere. Dynamic
pandas/JSON boundaries and SciPy calls still use some `Any` types.
