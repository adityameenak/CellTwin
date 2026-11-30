# Roadmap

The architecture separates data, models, estimation and workflow so that the following
can be added without restructuring. Items are listed roughly in planned order. Parts
marked "done" are implemented (unreleased; see the changelog); the rest are planned.

## 1. Experimental validation and dataset adapters
Adapters for public datasets (e.g. NASA, CALCE, Oxford) producing `CyclingData`, with
each dataset's licence verified, and a validation report on real cells.

## 2. Richer equivalent-circuit models
Done: 2RC models, SOC- and temperature-dependent parameters, one-state OCV hysteresis,
a Butler-Volmer charge-transfer term, a concentration overpotential, OCV extraction
from low-rate data. Next: charge-transfer dynamics (double-layer capacitance) or an
SOC-dependent exchange current, OCV extraction from GITT data, fitting the initial
polarization.

## 3. State estimation
Extended and unscented Kalman filters for online SOC estimation; SOH estimation;
recursive least-squares parameter tracking.

## 4. Digital-twin functionality
Sequential ingestion of new measurements, online state updates, model recalibration,
historical parameter tracking, persistent cell state and model serialization, and
prediction uncertainty. Only once these exist will CellTwin describe its models as
digital twins.

## 5. Thermal modelling
Lumped energy balance with irreversible (Joule and overpotential) heat, reversible
entropic heat, and convective transfer; temperature-dependent electrical parameters;
coupled electrothermal simulation.

## 6. Degradation modelling
Capacity fade and resistance growth; calendar and cycle ageing; temperature
dependence; remaining-useful-life estimation with uncertainty.

## 7. Electrochemical models
Optional PyBaMM integration (SPM, SPMe) and electrochemical parameter estimation,
complementing rather than duplicating PyBaMM.

## 8. Distribution and interface
Hosted documentation, PyPI release, interactive Streamlit dashboard, optional Plotly
figures.
