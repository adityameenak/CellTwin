# State estimation

A calibrated model predicts the voltage for a given current, but on its own it cannot
correct its states: an unknown initial SOC or a drifting current sensor gives an
SOC error that never goes away. CellTwin's extended Kalman filter (EKF) runs the
calibrated model alongside the measurements and corrects its states with every
measured voltage.

The filter estimates **states**, not parameters: circuit parameters stay at their
calibrated values. Capacity and fast resistance can be estimated alongside it and fed
back as corrections; see [parameter tracking](parameter-tracking.md).

## States

The states are those of the Thevenin model in use (absent terms are omitted):

| State | Meaning |
|---|---|
| `soc` | State of charge |
| `vp1`, `vp2` | RC-branch polarization voltages [V] |
| `h` | Hysteresis state in [−1, 1] |
| `x_d` | Diffusion state of the concentration overpotential |
| `i_bias` | Current-sensor offset [A] (optional, `current_bias=True`) |

Every model supported by `TheveninModel` can be filtered: constant, SOC-dependent and
temperature-dependent parameters, with or without hysteresis, Butler-Volmer and
concentration terms.

## Prediction

Between samples the states are propagated with the **same exact discretization as
the simulator** (zero-order or linear current hold, circuit elements at the
interval's midpoint SOC and mean temperature). With no measurement updates the filter
mean reproduces `TheveninModel.simulate` to rounding error, which the test suite
checks for every model type.

The covariance is propagated with the Jacobian \(F\) of the step. All state
equations are linear in their own states; the only nonlinearity is the SOC
dependence of tabulated RC elements, whose Jacobian entries are central differences.
The process noise is

\[
Q_k = \operatorname{diag}(q^2)\,\Delta t_k + G G^\top \sigma_I^2,
\]

with random-walk intensities \(q\) per state and \(G = \partial f/\partial I\), which
maps current-sensor noise \(\sigma_I\) into SOC (Coulomb counting) and into the RC
and diffusion states.

## Measurement update

The terminal voltage

\[
V_k = \mathrm{OCV}(\mathrm{SOC}) + M h - I_k R_0(\mathrm{SOC}) - \eta_{ct}(I_k, T_k)
      - \textstyle\sum_i V_{p,i} - \eta_c(x_d, T_k)
\]

is linearized about the predicted state. The covariance update uses the Joseph form,
which keeps \(P\) symmetric positive semi-definite. Data handling follows CellTwin's
rules:

- A missing (NaN) voltage skips the update: the filter predicts through the gap and
  its uncertainty grows. Missing values are never filled in. Time and current must be
  complete.
- If the predicted SOC leaves the OCV curve's domain, the OCV is evaluated at the
  nearest end (the curve is never extrapolated) and the sample is counted in
  `n_soc_outside_ocv_domain`.
- Where the concentration overpotential is undefined (\(|x_d| \ge 1\)) the update is
  skipped. The hysteresis state is projected back into [−1, 1] after each update.

## Current-sensor offset

A constant offset \(b\) of the current sensor (measured = true + \(b\)) makes
Coulomb counting drift by \(b\,t/(3600\,Q)\) — 3.6 % SOC per hour for 0.1 A on a
2.8 Ah cell. A filter without a state for it can only treat that drift as random SOC
error. With `current_bias=True` the offset is a state, modelled as a slow random walk
(`EKFNoise.current_bias_rate`, default 1e-6 A/√s), and every state equation and the
voltage use the corrected current \(I_{meas} - b\). The offset is observable because
the voltage reveals the SOC drift it causes over time, and through the ohmic term.

Its prior is set in `reset(..., initial_current_bias_a=0.0, current_bias_std_a=0.1)`.
The extra state costs accuracy when there is no offset and the initial SOC is also
unknown: early on, a SOC error and an offset look alike (see the validation below).

## Noise model: model error, not sensor noise

The voltage "measurement noise" of an equivalent-circuit model is dominated by
**model error**: tens of millivolts on dynamic profiles, against about a millivolt
of sensor noise. Model error is also strongly **autocorrelated**: it follows the
operating point for minutes. Treating 10 Hz samples of such an error as independent
makes the filter far too confident.

`EKFNoise` therefore has a correlation time \(\tau_c\). Each update's variance is
inflated to

\[
R_k = \sigma_V^2 \max\!\left(1, \frac{2\tau_c}{\Delta t_k}\right) + \sigma_I^2
      \left(\frac{\partial V}{\partial I}\right)^2,
\]

where \(\Delta t_k\) is the time since the previous update. For an exponentially
correlated error sampled much faster than \(\tau_c\), this matches the information
rate: over a window of \(2\tau_c\) the filter receives about one independent
measurement's worth of information. It is a conservative approximation. The exact
alternative is to augment the state with a colored-noise state.

Both \(\sigma_V\) and \(\tau_c\) can be measured rather than guessed.
`EKFNoise.from_residuals` takes open-loop prediction residuals, ideally on data not
used for calibration. It returns their median RMS value and median correlation time
(the integral time scale of the residual autocorrelation, summed up to its first
zero crossing).

With \(\tau_c > 0\) the normalized innovation squared is no longer \(\chi^2_1\)
distributed, so use `soc_metrics(...)["within_3_sigma"]` against a reference SOC to
judge consistency. `nis_fraction_within_95()` is only meaningful for white noise.

## Usage

Batch use:

```python
from celltwin import EKFNoise, ExtendedKalmanFilter

# noise model from open-loop residuals on tuning data
evaluation = cell.evaluate(tuning_data, initial_soc=1.0)
noise = EKFNoise.from_residuals([(evaluation.simulation.time_s, evaluation.residuals_v)])

result = cell.estimate_states(test_data, initial_soc=0.5, initial_soc_std=0.3, noise=noise)
result.soc, result.soc_std  # posterior SOC and its standard deviation
result.to_frame()  # states, standard deviations, innovations
```

Online use, one sample at a time:

```python
ekf = cell.state_estimator(noise, current_bias=True)  # or ExtendedKalmanFilter(...)
ekf.reset(initial_soc=0.5, initial_soc_std=0.3)
for t, i, v, temp in stream:
    estimate = ekf.step(t, i, v, temp)  # StateEstimate: mean, covariance, soc, soc_std
```

## Validation on the LG 18650HG2 (−20 to 40 °C)

`examples/lg_hg2_state_estimation.py` runs the filter on drive cycles not used for
calibration, at all six temperatures. Full protocol and per-cycle results:
[dataset page](datasets/lg_hg2.md#state-estimation-ekf).

- **Model per temperature**: 1RC + hysteresis + Butler-Volmer, R0 tabulated over SOC,
  calibrated on that temperature's HPPC test.
- **Noise model**: from the open-loop residuals of the 25 °C model on the tuning cycles
  Mixed1–4 (σ<sub>V</sub> = 28.3 mV, τ<sub>c</sub> = 362 s). It was fixed before any test
  cycle was used and is applied at every temperature. Process noise keeps its defaults.
- **Reference SOC**: Coulomb counting from SOC 1 (the tests start after a full charge),
  with the C/20 capacity. It is a reference, not ground truth.

**Unknown initial SOC.** The filter starts 20 % into each record, under load, with
SOC 0.5 ± 0.3, an unknown hysteresis state and (with the offset state) offset 0 ± 0.2 A.
The initial error is 31–35 % (median).
Open-loop Coulomb counting from the same guess keeps that error for the whole record.
Errors are medians over the test cycles, in % SOC, from 10 minutes after the start:

| | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| Test cycles | 12 | 12 | 11 | 10 | 7 | 7 |
| EKF, correlated voltage error: RMSE | 5.77 | 7.19 | 4.24 | 1.42 | 0.73 | 0.60 |
| … maximum error | 12.57 | 9.58 | 5.36 | 4.97 | 1.76 | 1.49 |
| … fraction of errors within 3σ | 0.59 | 0.00 | 0.54 | 1.00 | 1.00 | 1.00 |
| EKF, white voltage error: RMSE | 4.05 | 5.17 | 4.03 | 1.88 | 1.23 | 1.36 |
| … fraction of errors within 3σ | 0.02 | 0.00 | 0.00 | 0.09 | 0.12 | 0.06 |
| EKF + offset state: RMSE | 10.01 | 7.28 | 4.46 | 1.45 | 0.96 | 1.15 |
| … fraction of errors within 3σ | 0.00 | 0.00 | 0.66 | 1.00 | 1.00 | 1.00 |

**Biased current sensor.** An artificial +0.1 A offset is added to the measured
current, and the filter starts from the correct state. The offset state's prior is
0 ± 0.2 A, twice the injected offset. As a control, the filter with the offset state
also runs on the unmodified current. Medians over the test cycles (median length 1.3–2.2 h),
errors in % SOC:

| | −20 °C | −10 °C | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|---|---|
| Coulomb counting of the biased current: final error | 5.04 | 6.65 | 7.20 | 7.68 | 7.81 | 7.79 |
| EKF: final error | 3.18 | 6.22 | 5.89 | 4.32 | 4.48 | 3.75 |
| … fraction of errors within 3σ | 0.72 | 0.38 | 0.30 | 0.32 | 0.28 | 0.23 |
| EKF + offset state: final error | 1.28 | 6.15 | 4.07 | 1.77 | 2.07 | 1.00 |
| … maximum error | 4.27 | 7.17 | 5.89 | 2.13 | 2.07 | 2.02 |
| … fraction of errors within 3σ | 0.71 | 0.72 | 0.75 | 1.00 | 1.00 | 1.00 |
| … estimated offset [A] | 0.065 | −0.003 | 0.044 | 0.079 | 0.074 | 0.090 |
| Control (no injected offset): final error | 1.23 | 6.07 | 3.81 | 1.75 | 2.04 | 0.97 |
| … estimated offset [A] | −0.033 | −0.102 | −0.055 | −0.019 | −0.025 | −0.010 |

![EKF on LG HG2 drive cycles](images/lg_hg2_state_estimation.png)

**What these results show:**

- **10–40 °C: SOC within about 1 % with honest uncertainty.** Median RMSE is 0.60–1.42 %
  and every error lies within the filter's 3σ bound. At 25 and 40 °C the first time within
  2 % is at most 26 minutes on any cycle.
- **The correlation time matters.** Treating the same 28 mV model error as white noise
  converges faster but is 1.3–2.3× less accurate at 10–40 °C. Its uncertainty is far too
  small: only 6–12 % of its errors lie within 3σ.
- **At 0 °C and below the model is not good enough.** Errors are 4–7 % RMSE. It never
  comes within 2 % on any cycle at −10 and 0 °C, nor on 7 of 12 cycles at −20 °C. The
  model's voltage error there (median 50–116 mV on these cycles) is 1.7–4× the 28 mV assumed, so the SOC estimate inherits a bias and its uncertainty is
  understated. The noise model was identified at 25 °C only, because no held-out
  non-test data exist at other temperatures.
- **Without an offset state a sensor bias is only partly corrected.** The plain filter
  removes 4–54 % of the Coulomb-counting drift (median per temperature), and its
  uncertainty is overconfident: it treats a steady drift as a series of random errors.
- **The offset state attributes the injected offset almost exactly.** On every cycle
  the estimate is compared with the control run on the same data. The median difference
  is 0.098–0.099 A at every temperature, against 0.1 A injected. The final SOC error is
  then within 0.06 % SOC of the control's (median), so what remains is model error, not
  the bias. At 10–40 °C that is 1.0–2.1 %, with every error inside 3σ.
- **The absolute offset estimate also absorbs model error.** Without any injected
  offset the filter infers −0.01 to −0.03 A at 10–40 °C and −0.03 to −0.10 A at 0 °C and
  below. Part of this could be a real offset of the test's current sensor, which the
  reference shares; the data cannot separate the two.
- **The offset state has a cost when it is not needed.** With an unknown initial SOC
  and no injected offset it raises the median RMSE at 25 and 40 °C (0.73 → 0.96 %,
  0.60 → 1.15 %) and nearly doubles it at −20 °C (5.77 → 10.01 %). Early on, a SOC error
  and an offset look alike. Enable it when a sensor offset is plausible, ideally with a
  prior that reflects the sensor's specification.

## Checkpoint and resume

Use `estimator.save_checkpoint("filter.json")` after a successful step, then
`ExtendedKalmanFilter.load_checkpoint("filter.json")` in a later process. Continue
with `step()` and the next timestamp; `run()` and `reset()` start over. The complete
model, noise, mean, covariance and recursion inputs are preserved. See the
[persistence guide](persistence.md#resuming-a-live-ekf) for validation and scope.

## Limitations

- Gaussian, white process noise; the correlation between the current noise in the
  measurement at \(t_k\) and in the prediction from \(t_k\) is neglected.
- The filter itself holds parameters and capacity fixed. Without
  [parameter tracking](parameter-tracking.md), a wrong capacity appears as SOC drift
  that the voltage must keep correcting.
- SOC is only weakly observable where the OCV curve is flat. Where the model's voltage
  error is large (cold operation) the SOC estimate inherits it.
- One extended (first-order) linearization; no unscented or particle filter yet.
- The current-offset state models a constant (slowly wandering) offset only, not a
  gain (scale) error of the current sensor, which looks like a capacity error.
- The voltage-error model is one σ and one correlation time. It does not scale with
  operating conditions (e.g. temperature), although model error does.

## Reference

G. L. Plett, *Battery Management Systems, Volume II: Equivalent-Circuit Methods*,
Artech House, 2016. Kalman-filter state estimation for battery cells.
