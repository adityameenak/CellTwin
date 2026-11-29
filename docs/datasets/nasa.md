# NASA PCoE Battery Data Set

Experimental ageing data for commercial 18650-format Li-ion cells (rated 2 Ah), cycled
at the NASA Ames Prognostics Center of Excellence. Batteries 5–56 were cycled at 4,
24 or 43–44 °C, with constant-current, multi-level or square-wave discharge profiles,
CC-CV charging, and periodic electrochemical impedance spectroscopy (EIS).

## Source, terms and citation

- Repository: [NASA PCoE Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
  entry "5. Batteries".
- Download: `https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip`
  (209,708,670 bytes; SHA-256
  `82302a7db4fc1b34e0b6676326610438d43b816bdf11a69d1d012a464ef2f92e` as downloaded on
  2026-11-29).
- Terms: the repository states no explicit licence. It asks publications to acknowledge
  the repository and the data donors, and it disclaims liability for use of the data.
- Citation: B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data
  Repository, NASA Ames Research Center, Moffett Field, CA.

CellTwin does **not** redistribute the raw files.

## Download and extract

```bash
mkdir -p datasets/external/nasa/download
curl -L --fail -o datasets/external/nasa/download/battery_data_set.zip "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
```
```bash
shasum -a 256 datasets/external/nasa/download/battery_data_set.zip
```
```bash
cd datasets/external/nasa && unzip -q download/battery_data_set.zip -d extracted && unzip -q "extracted/5. Battery Data Set/1. BatteryAgingARC-FY08Q4.zip" -d raw/FY08Q4 && unzip -q "extracted/5. Battery Data Set/3. BatteryAgingARC_25-44.zip" -d raw/BatteryAgingARC_25-44
```

`datasets/external/` is git-ignored. The outer zip contains six inner archives:
FY08Q4 (batteries 5, 6, 7, 18), 25–28 P1, 25–44, 45–48, 49–52 and 53–56. Archive
"25_26_27_28_P1" is byte-identical to the 25–28 files in the 25–44 archive.

## Usage

```python
from celltwin.data.adapters import load_nasa_battery

record = load_nasa_battery("datasets/external/nasa/raw/FY08Q4/B0005.mat")
record.counts()  # {'charge': 170, 'discharge': 168, 'impedance': 278}
summary = record.discharge_summary()  # capacity per discharge, NASA vs CellTwin
eis = record.impedance_summary()  # NASA's Re and Rct estimates
first = record.operations_of_type("discharge")[0]
data = record.cycling_data(first.cycle_number)  # CyclingData, discharge-positive
```

## File structure

Verified against all 38 distributed `.mat` files:

| Level | Field | Content |
|---|---|---|
| top | `B00xx` | One struct per file, named after the battery |
| `B00xx` | `cycle` | Struct array of operations |
| `cycle(k)` | `type` | `charge`, `discharge` or `impedance` |
| | `ambient_temperature` | Chamber temperature [°C]; can change between operations |
| | `time` | Operation start as MATLAB date vector (no time zone) |
| | `data` | Measurements (below) |
| charge `data` | `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_charge`, `Voltage_charge`, `Time` | V, A, °C, A, V, s |
| discharge `data` | `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_load`, `Voltage_load`, `Time`, `Capacity` | V, A, °C, A, V, s, Ah |
| impedance `data` | `Sense_current`, `Battery_current`, `Current_ratio`, `Battery_impedance`, `Rectified_Impedance`, `Re`, `Rct` | complex spectra; Ω |

!!! warning "Differences from the bundled README"
    The README lists the discharge load fields as `Current_charge` / `Voltage_charge`
    and the impedance field as `Rectified_impedance`. The files actually contain
    `Current_load` / `Voltage_load` and `Rectified_Impedance`.

## Conventions applied by the adapter

- **Current sign**: `Current_measured` is negative during discharge (charge-positive)
  and is negated on import.
- **Time**: `Time` restarts at 0 for every operation. Each charge or discharge becomes a
  separate `CyclingData`. Operations are not concatenated, because the intervals between
  them were not logged; integrating across them would invent charge.
- **`cycle_number`** is the 1-based index into the MATLAB `cycle` array and counts all
  operation types.
- **`Current_load`** is not used. It is near zero in most discharge records and does not
  represent the cell current.

## What the `Capacity` field means

The `Capacity` field equals the **trapezoidal integral of `Current_measured` up to and
including the first loaded sample below 2.7 V**, whatever the cell's actual
end-of-discharge voltage. This was established empirically with CellTwin's
`discharge_capacity_to_cutoff` over all 34 distinct batteries (2,880 discharges):

- Median relative difference ≤ 1e-6 for every battery except the square-wave cells
  25–28 (medians 4.5e-5 to 1.2e-4, maxima ≤ 2.8e-4). That small residual has not been
  traced.
- Maximum ≤ 2e-5 except for batteries 25–28, 42–44 (≤ 7.2e-5), and one anomalous B0050
  record (1.3e-3) that never falls below 2.7 V under load.

Consequences:

- For cells discharged below 2.7 V, `Capacity` is not the full discharge capacity. In the
  full records, B0006 (2.5 V), B0007 (2.2 V) and B0018 (2.5 V) hold a median 0.9 %,
  1.5 % and 0.8 % more charge than their `Capacity` values.
- The README's "rated capacity 2 Ah" and the 1.4 Ah end-of-life criterion refer to this
  2.7 V capacity.

## Known data characteristics

| Characteristic | Where | Adapter behaviour |
|---|---|---|
| Missing (`NaN`) current samples in some charge operations | 25 operations in batteries 18, 25–28, 33–44 and 49–52 | Reported as `missing_values` validation errors; never filled |
| `Capacity` is NaN or 0 | e.g. B0050, B0052, B0053, B0054 | Passed through as given |
| Discharges reaching < 1 V or capacity above rating | batteries 49–52 (4 °C); the README notes unexplained low-capacity runs | Passed through; visible in summaries |
| Complex-conjugate `Re`/`Rct` (failed EIS fits) | e.g. B0049 | Reported as NaN |
| Very short (aborted) charge operations, initial transient samples | several files | Passed through |
| Discharge sampling interval 9.3–18.8 s (1st–99th percentile; median 11.2 s) | all | See limitations below |

## Suitability for model calibration

- **Capacity and ageing analysis: suitable.** Current, voltage and temperature are
  complete for discharges, and the capacity computation can be reproduced exactly.
- **Equivalent-circuit calibration: not suitable as the primary dataset.** No OCV-SOC
  test is included, and the sampling interval is comparable to or longer than typical
  RC time constants. Batteries 25–28 use a 0.05 Hz square-wave load (10 s half-period)
  but are sampled about every 10–11 s, roughly once per half-period, so neither the RC
  transients nor the true charge throughput of those profiles are resolved. Their
  `Capacity` values come from the same under-sampled current.

## First results

From `python examples/nasa_validation.py` (batteries 5, 6, 7, 18; 24 °C; 2 A CC
discharge):

| Battery | Discharges | Max \|rel. diff.\| integrated vs `Capacity` | Capacity first → last [Ah] | First discharge below 1.4 Ah |
|---|---|---|---|---|
| B0005 | 168 | 6.5e-6 | 1.856 → 1.325 | 125 |
| B0006 | 168 | 6.7e-6 | 2.035 → 1.186 | 109 |
| B0007 | 168 | 4.2e-6 | 1.891 → 1.432 | not reached |
| B0018 | 132 | 1.1e-5 | 1.855 → 1.341 | 97 |

Capacity decreases with cycling but with abrupt upward jumps at several points (see
figure). The dataset does not document their cause. NASA's EIS estimates for B0005 rise
from 44.7 to 50.0 mΩ (Re) and 69.5 to 74.8 mΩ (Rct) between the first and last test,
with intermediate values up to 63.5 and 89.8 mΩ. Rct forms two interleaved bands. Tests
that directly follow a charge have a somewhat higher median Rct than those following a
discharge (72.0 vs 69.1 mΩ over the first ~125 tests), but the dataset does not
explain the banding.

![Capacity fade of batteries 5, 6, 7 and 18](../images/nasa_capacity_fade.png)

*Data: Saha and Goebel (2007), NASA Prognostics Data Repository.*
