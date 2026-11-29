# Data format and ingestion

## Canonical schema

All data are converted to `CyclingData`, a thin wrapper around a pandas DataFrame
with these columns:

| Column | Required | Unit | Meaning |
|---|---|---|---|
| `time_s` | yes | s | Elapsed time, strictly increasing (irregular spacing allowed) |
| `current_a` | yes | A | Current, **positive = discharge** |
| `voltage_v` | yes | V | Terminal voltage |
| `temperature_c` | no | °C | Cell or chamber temperature |
| `cycle_number` | no | – | Cycle index from the source |
| `charge_capacity_ah` | no | Ah | Charge capacity reported by the cycler |
| `discharge_capacity_ah` | no | Ah | Discharge capacity reported by the cycler |

Charge (Ah), energy (Wh) and temperature (°C) are conventional engineering units, not
SI; everything else is SI.

## Import

```python
from celltwin import ColumnMapping, load_csv

mapping = ColumnMapping(
    time="Test_Time(s)",
    current="Current(A)",
    voltage="Voltage(V)",
    temperature="Temperature(C)",
    cycle_number="Cycle_Index",
    discharge_capacity="Discharge_Capacity(Ah)",
    current_sign_convention="charge_positive",  # the file's convention
)
data = load_csv("cell.csv", mapping, nominal_capacity_ah=2.0)
```

Supported units: time `s`, `ms`, `min`, `h` or `datetime` (absolute timestamps
converted to elapsed seconds); current `A`, `mA`, `uA`; voltage `V`, `mV`;
temperature `degC`, `K`, `degF`; capacity `Ah`, `mAh`, `C`.

Extra keyword arguments go to `pandas.read_csv` (e.g. `sep=";"`, `skiprows=3`).
DataFrames already in memory use `from_dataframe`, and arrays use
`CyclingData.from_arrays`.

## Validation

Every import produces a `ValidationReport` (`data.validation`):

| Code | Severity | Condition |
|---|---|---|
| `missing_column` | error | Required column absent |
| `missing_values` | error (time, current) / warning (others) | NaN values (kept, never filled) |
| `unparseable_values` | error / warning | Non-numeric entries, set to NaN and reported |
| `non_finite` | error | Infinite values |
| `duplicate_timestamps` | error | Repeated time values |
| `non_monotonic_time` | error | Time decreases |
| `duplicate_rows` | warning | Row identical to an earlier row |
| `voltage_out_of_range` | warning | Outside 0–5 V (configurable) |
| `temperature_out_of_range` | warning | Outside −40–80 °C |
| `implausible_current` | warning | Above 20C (if capacity given) |
| `non_integer_cycle`, `cycle_number_decreasing` | warning | Suspicious cycle index |
| `negative_capacity` | warning | Negative reported capacity |
| `time_gap` | info | Interval > 20× the median interval |

With `strict=True` (default), any error raises `DataValidationError`. With
`strict=False` the data load with a `DataQualityWarning` and the issues stay
inspectable. Removing exact duplicate rows is possible only through an explicit call to
`remove_exact_duplicate_rows`, which records the operation in the metadata.

## Preprocessing

| Function | Purpose |
|---|---|
| `identify_operating_mode` | Classify samples as charge (−1), rest (0), discharge (+1) |
| `label_steps` | Step index that increments when the mode changes |
| `cumulative_charge_ah` | Net discharged charge (Coulomb counting) |
| `cumulative_throughput_ah` | Separate cumulative discharge and charge throughput |
| `coulomb_count_soc` | SOC from Coulomb counting (no clipping) |
| `cycle_statistics` | Per-cycle capacity, energy, Coulombic and energy efficiency, voltage and temperature statistics |
| `annotate_cycling_data` | Add the derived columns above to a copy of the data |

Two quadrature rules are available. `"trapezoid"` (default) assumes current varies
linearly between samples. `"zoh"` assumes each sample's current is held until the next
sample, which matches the model's default discretization.

## Public dataset adapters

| Dataset | Module | Documentation |
|---|---|---|
| NASA PCoE Li-ion Battery Data Set | `celltwin.data.adapters.nasa` | [NASA PCoE battery data](datasets/nasa.md) |
| LG 18650HG2 (McMaster University) | `celltwin.data.adapters.mcmaster` | [LG 18650HG2](datasets/lg_hg2.md) |

## Writing an adapter for a public dataset

An adapter for a specific dataset should read its native format, then either build a
`ColumnMapping` or call `from_dataframe` with canonical columns. Validation and unit
handling then stay in one place. Record the dataset's source and licence in
`CyclingData.metadata`.
