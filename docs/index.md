# CellTwin

CellTwin is an open-source Python package for building calibrated lithium-ion battery
models from experimental cycling data. Its scope runs from data ingestion and
validation, through equivalent-circuit simulation and parameter estimation with
identifiability diagnostics, to prediction on independent data.

!!! note "Status: v0.3.0 (alpha)"
    CellTwin's model changes with new observations: an extended Kalman filter updates its
    states sample by sample, capacity and resistance are estimated and kept in a history,
    and parameters can be recalibrated on request ([digital-twin layer](digital-twin.md)).
    Separate [thermal](thermal.md) and [ageing](ageing.md) models are not part of the
    twin; ageing forecasts are not yet reliable, and following an ageing cell has not
    been validated: the estimators have been checked on only two ageing cells
    ([Samsung](datasets/samsung_50e.md), [Stanford](datasets/stanford_m50t.md)).

## Who is it for?

- **Battery researchers and cell engineers** who need trustworthy equivalent-circuit
  parameters from their own test data, with uncertainty and identifiability checks.
- **Materials scientists and chemical engineers** who want a transparent, documented
  model whose every parameter has a stated physical meaning and unit.
- **Software engineers** building battery analytics who need a clean data schema and a
  tested numerical core.

## Design principles

1. **No silent data manipulation.** Missing values stay missing; duplicates and
   non-monotonic timestamps are reported, never removed without an explicit call.
2. **Explicit conventions.** Positive current is discharge; units are part of every
   column and argument name.
3. **Identifiability before accuracy.** A good fit is meaningless if the data cannot
   determine the parameters, so CellTwin checks the Jacobian and warns.
4. **Prediction is measured on independent data.** Calibration metrics are labelled as
   goodness of fit.
5. **Verified numerics.** The solver is exact for the assumed current shape and tested
   against closed-form solutions.

## Contents

- [Getting started](getting-started.md): installation and a first calibration.
- [Model persistence](persistence.md): saving and loading models and filters.
- [Data format](data-format.md): schema, import, validation, preprocessing.
- [Model theory](theory.md): equations, parameters, discretization, assumptions.
- [Parameter estimation](parameter-estimation.md): method, uncertainty, identifiability.
- [State estimation](state-estimation.md): extended Kalman filter for SOC and model states.
- [Parameter tracking](parameter-tracking.md): online capacity and resistance.
- [Digital-twin layer](digital-twin.md): history, recalibration, prediction uncertainty.
- [Thermal model](thermal.md), [ageing model](ageing.md) and
  [electrochemical models](electrochemical.md).
- [Scientific validation](validation.md): what has been verified and how.
- [API reference](api.md).
