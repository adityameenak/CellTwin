# Roadmap

The architecture separates data, models, estimation and workflow so that the following
can be added without restructuring. Items are listed roughly in planned order. Parts
marked "done" are implemented (see the changelog); the rest are planned.

## 1. Experimental validation and dataset adapters
Done: adapters for the NASA PCoE data and the LG 18650HG2 (McMaster) data, and
equivalent-circuit validation on one real cell. Next: a second cell, and adapters for
other public datasets (e.g. CALCE, Oxford) with each licence verified.

## 2. Richer equivalent-circuit models
Done: 2RC models, SOC- and temperature-dependent parameters, one-state OCV hysteresis,
a Butler-Volmer charge-transfer term, a concentration overpotential, OCV extraction
from low-rate data. Next: charge-transfer dynamics (double-layer capacitance) or an
SOC-dependent exchange current, OCV extraction from GITT data, fitting the initial
polarization.

## 3. State estimation
Done: an extended Kalman filter for SOC and the other model states, with a noise model
for autocorrelated model error identified from residuals and an optional current-sensor
offset state; online capacity and fast-resistance estimation (see
[parameter tracking](parameter-tracking.md)), and checks on two ageing cells
([Samsung](datasets/samsung_50e.md), [Stanford](datasets/stanford_m50t.md)). Next: the
capacity bias and narrow error bars found there, varied loads on a cell with growing
resistance, further cells, and an unscented filter.

## 4. Digital-twin functionality
Done (see [digital-twin layer](digital-twin.md)): sequential ingestion, recalibration
accepted only if it predicts a separate record better, persistent parameter history and
prediction with uncertainty, with model serialization and EKF checkpoint/resume (see
[persistence](persistence.md)). Next: following a cell through its ageing,
better-calibrated prediction bands in the cold.

## 5. Thermal modelling
Done (see [thermal model](thermal.md)): lumped energy balance with irreversible and
optional entropic heat, fitting with identifiability diagnostics, and coupled
electrothermal simulation. Next: measured entropy coefficients and ambient temperature,
large temperature rises, a core-surface two-node model, use inside the digital twin.

## 6. Degradation modelling
Done (see [ageing model](ageing.md)): calendar and cycle power laws with stress factors,
fitting, and forecasts with bootstrap bands. Forecasts are not reliable on the NASA
cells. Next: a multi-condition ageing dataset, laws that can represent knees, usage
profiles built from the cell history, remaining-useful-life estimates that can be
trusted.

## 7. Electrochemical models
Done (see [electrochemical models](electrochemical.md)): optional PyBaMM SPM and SPMe,
adaptation of a parameter set to a cell, and fitting with identifiability diagnostics,
complementing rather than duplicating PyBaMM. They do not yet predict the tested cell
well. Next: a parameter set suited to the cell (or measured for it), temperature
dependence, DFN support.

## 8. Distribution and interface
Hosted documentation, PyPI release, interactive Streamlit dashboard, optional Plotly
figures.
