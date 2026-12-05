# Parameter estimation

## Problem statement

Given measured time \(t_k\), current \(I_k\) and voltage \(V_k\), a known OCV curve
and a known capacity, find

\[
\hat\theta = \arg\min_{\theta \in [\theta_\mathrm{lo}, \theta_\mathrm{hi}]}
  \sum_k \left(V_\mathrm{model}(t_k; \theta) - V_k\right)^2
\]

for \(\theta \subseteq \{R_0, R_1, C_1, \mathrm{SOC}_0\}\).

## Method

- **Optimizer**: `scipy.optimize.least_squares` with the trust-region reflective
  algorithm, which supports bounds. The Jacobian is computed by 3-point finite
  differences; tolerances default to \(10^{-10}\).
- **Transformation**: \(R_0, R_1, C_1\) are optimized as natural logarithms. This
  enforces positivity and puts parameters that differ by orders of magnitude (mΩ vs kF)
  on a comparable scale.
- **Bounds** (defaults; override per cell): \(R_0, R_1 \in [10^{-5}, 1]\) Ω,
  \(C_1 \in [1, 10^6]\) F. For \(\mathrm{SOC}_0\) the bounds are additionally
  narrowed to the range that keeps the whole SOC trajectory inside the OCV domain. If
  that range is empty, the capacity or current sign is inconsistent with the data and an
  error is raised.
- **Initial guesses**: \(R_0\) from the median voltage jump at current steps
  (\(R_0 \approx -\Delta V/\Delta I\)), \(R_1 = R_0\), \(C_1 = 30\,\mathrm{s}/R_1\).
- **Missing voltage samples** are excluded from the residuals and reported. Missing
  current is an error, because the states cannot be propagated without it.

## Why capacity and OCV are fixed inputs

From ordinary cycling data, capacity, OCV shape and resistances compensate for one
another: a slightly wrong capacity shifts the SOC trajectory, which a slightly wrong
OCV or resistance can absorb. CellTwin therefore takes capacity and the OCV-SOC curve
as inputs measured in dedicated tests (capacity check, low-rate OCV or GITT) and
estimates only the dynamic parameters and, optionally, the initial SOC.

## Initial SOC

If \(\mathrm{SOC}_0\) is not estimated, `DigitalTwin` infers it from the voltage of the
initial rest period via the inverse OCV, assuming the cell is relaxed. The voltage is
averaged over all initial rest samples. A single sample is not enough: near full
charge the OCV slope is about 2 V per unit SOC, so 1 mV of noise gives a 0.05 % SOC
error. In the synthetic example that error alone shifted \(R_1\) by several standard
errors. You can also pass `initial_soc` directly or estimate `"SOC0"` jointly.

## Uncertainty

At the optimum, with Jacobian \(J\) (with respect to the optimization variables) and
\(s^2 = \mathrm{SSR}/(n-p)\):

\[
\mathrm{Cov}(\hat x) \approx s^2 (J^\top J)^{-1}
\]

computed through an SVD (pseudo-inverse for rank-deficient problems). For
log-transformed parameters the standard error is \(\hat p \cdot \sigma_{\ln p}\) (first-order
delta method).

!!! warning "Interpretation"
    These standard errors assume independent, identically distributed Gaussian
    residuals and a correct model. With real cells, residuals are dominated by model
    error and are strongly autocorrelated, so the standard errors **underestimate** the
    true uncertainty. Uncertainty in fixed inputs (initial SOC, OCV, capacity) is not
    propagated. Always assess prediction on independent validation data.

## Identifiability diagnostics

Not every parameter can be determined from every dataset. CellTwin computes the
following from the Jacobian and issues `IdentifiabilityWarning`s:

| Diagnostic | Warning when | Meaning |
|---|---|---|
| Numerical rank of \(J\) | rank < number of parameters | Some parameter combination has no effect on the voltage |
| Condition number of column-normalized \(J\) | > 10⁴ | Sensitivities nearly collinear |
| Parameter correlation | \|ρ\| > 0.95 | Data cannot separate the two effects |
| Relative standard error | > 50 % | Parameter poorly constrained |
| Estimate at bound | within 10⁻⁶ of the bound range | Optimum not interior; estimate unreliable |
| RMS sensitivity | a 10 % change alters voltage < 10 % of residual RMS | Data carry little information |
| \(\tau_1\) vs sampling | \(\tau_1\) < median sampling interval | RC transient unresolved; R1/C1 confounded with R0 |
| \(\tau_1\) vs record | \(\tau_1\) > half the record length | Relaxation not observed |

### Designing informative experiments

- Include **current steps** sampled finely right after the step (to separate
  \(R_0\) from \(R_1\)) and **rests of several \(\tau_1\)** (to identify \(\tau_1\)).
  HPPC-style pulse tests are suitable.
- Sample faster than \(\tau_1\); event-driven logging (dense after steps) is ideal.
- Start from a relaxed state, or estimate the initial SOC.
- Calibrate at one temperature and a limited SOC range if parameters vary strongly.

## SOC-dependent parameters

`fit_thevenin_soc_dependent` (or `DigitalTwin.fit(model="thevenin_soc",
soc_breakpoints=...)`) estimates R0, R1 and/or C1 at each SOC breakpoint, in log space,
by the same least-squares method. Capacity, OCV and initial SOC are inputs. By default
a constant-parameter fit on the same data provides the starting table.

- **Excitation per breakpoint.** A breakpoint is informed only by data whose SOC lies
  in its neighbouring intervals. Place breakpoints so that each interval contains
  current steps and relaxations (e.g. one HPPC pulse set). Unexcited breakpoints show
  up as rank-deficiency or negligible-sensitivity warnings.
- **Smoothness penalty.** `smoothing_v` (in volts) adds
  \(s^2 \sum_j (\ln p_{j-1} - 2\ln p_j + \ln p_{j+1})^2\) to the *mean* squared voltage
  residual, independent of record length. A unit second difference of ln(parameter)
  therefore costs as much as \(s\) of RMS voltage error. Diagnostics use the data
  residuals only.
- **Runaway values.** Curvature does not penalize a steady slope, so a table can still
  climb to its bound where data are thin, typically near empty. `smoothing_order=1`
  penalizes differences between neighbouring breakpoints instead, which holds such
  points near their neighbours and flattens real variation if \(s\) is large. Check the
  fitted tables: values at a bound are not measurements.
- **Overfitting risk.** More parameters always fit the calibration data better. With a
  single RC branch and no hysteresis, R1/C1 tables can absorb unmodelled slow dynamics
  and lose predictive accuracy. Choose the parameterization and the smoothing on
  tuning data that are separate from the data used to report accuracy. The LG HG2
  example does this: it selects on four drive cycles and reports on seven others.

## Second RC branch and hysteresis

`fit_thevenin` accepts `R2`, `C2`, `M` and `GAMMA` in addition to `R0`, `R1`, `C1` and
`SOC0`. The model structure follows from the symbols that are estimated or supplied in
`initial_guess`: a second branch if `R2`/`C2` appear, hysteresis if `M`/`GAMMA`
appear. Every symbol of an active element must be either estimated or supplied. In the
SOC-dependent fit, circuit elements are tabulated and `M`/`GAMMA` are estimated as
scalars.

- **Initial hysteresis state.** Pass `initial_hysteresis` (+1 after a full charge, −1
  after a long discharge). A wrong \(h_0\) biases M and γ.
- **Identifiability.** M and γ need data that move the state, i.e. substantial charge
  and discharge throughput. τ2 needs relaxations lasting several τ2. A slow branch
  whose τ2 exceeds the record length acts as a series capacitor, which is a
  charge-proportional voltage term, and can absorb OCV or capacity errors. CellTwin
  flags such estimates when they reach a bound or when τ exceeds half the record.
- **Branch labels.** The two RC branches are interchangeable. If branch 1 ends up
  slower than branch 2, CellTwin notes it. In SOC tables, crossing time constants
  indicate that the branches are not separately identifiable.

### Hysteresis can stand in for slow relaxation

Pulse data often fit almost equally well with a large `M` and a fast second branch, or
a small `M` and a slow one. The two predict very differently under sustained current.
A low-rate charge and discharge test limits `M` independently:

```python
ocv = pseudo_ocv_from_low_rate_test(time_s, current_a, voltage_v)
bound = ocv.hysteresis_bound_v(current_a=0.25, resistance_ohm=pulse_resistance_ohm)
cell.fit(pulses, parameters=[..., "M", "GAMMA"], bounds={"M": (1e-4, bound)})
```

Half the gap between the branches is hysteresis plus the overpotential of the test
current. With a short-time resistance the overpotential is underestimated, so the
bound errs high. A fit that ends on the bound says the pulse data wanted more
hysteresis than the cell can have, which points at something missing from the model.
Two-branch fits can have several minima; try a start with a slow second branch
(`initial_guess`) and compare on data the fit did not use.

## Current-dependent resistance

Add `I0` to the estimated symbols of `fit_thevenin`, `fit_thevenin_soc_dependent` or
`fit_thevenin_arrhenius` to include the Butler-Volmer charge-transfer term (see
[Model theory](theory.md)). `I0` is a scalar, estimated in log space; the fit needs the
measured cell temperature (`temperature_c`; `DigitalTwin.fit` passes the dataset's
temperature column automatically). The default initial guess makes the small-signal
charge-transfer resistance half the initial R0.

- **Identifiability.** At a single current amplitude, the term is indistinguishable
  from extra series resistance: R0 and I0 are then strongly correlated, and the
  correlation diagnostics say so. Pulses at several amplitudes, in particular high
  currents, are needed to separate them. A very large I0 (at its upper bound) means the
  data show no measurable curvature of voltage versus current.
- **Temperature.** Because I0 is thermally activated, the term matters most at low
  temperature, where it is small and the curvature is large.

## Concentration overpotential

Add `ILIM` and `TAUD` to the estimated symbols (they come as a pair) to include the
concentration overpotential (see [Model theory](theory.md)). Both are scalars,
estimated in log space, and the fit needs the measured cell temperature. Defaults:
`ILIM` three times the largest current magnitude and `TAUD = 10 s`.

- **Lower bound of ILIM.** Unless you pass `bounds={"ILIM": ...}`, the lower bound is
  raised to just above the largest current magnitude in the calibration record
  (`limiting_current_floor`). The diffusion state then stays inside (−1, 1), so the
  model is defined at every calibration sample. The cell delivered those currents
  without the voltage collapse a sustained limiting current implies. An estimate on
  this bound means the data favour stronger curvature than the form allows at those
  currents.
- **Global Arrhenius fit.** `ILIM` and `TAUD` get an activation energy each.
  Parameter values that would make the voltage undefined in a record receive a 1 V
  residual at those samples.
- **Identifiability.** At small currents the term is an RC branch with τ = TAUD; it
  is separable from the first RC branch only if the time constants differ and the
  data excite the non-linearity (currents of a substantial fraction of ILIM).

## Temperature dependence

Two routes are available.

**1. Per-temperature calibration plus interpolation.** Fit each temperature's
calibration test separately (with `fit_thevenin` or `fit_thevenin_soc_dependent`) and
combine the sets in `TemperatureDependentParameters`. Use the *measured cell
temperature* (e.g. its mean during the calibration test) as each set's temperature.
`fit_arrhenius(temperatures, values)` then estimates an apparent activation energy for
any parameter by linear regression of \(\ln p\) on \(1/T\), and reports \(R^2\) and
residuals so that non-Arrhenius behaviour is visible.

**2. Global Arrhenius fit.** `fit_thevenin_arrhenius(records)` fits all calibration
tests jointly.

- Each parameter is \(p_\mathrm{ref}\exp[E_a/R\,(1/T - 1/T_\mathrm{ref})]\), evaluated
  at the measured temperature of every sample.
- Optionally R0 is an SOC table sharing one activation energy.
- Each `CalibrationRecord` carries its own data, OCV curve, capacity and initial state.
- This uses far fewer parameters than independent fits, enforces a smooth, physically
  motivated temperature trend, and accounts for self-heating inside the calibration
  tests.
- The result is returned as `TemperatureDependentParameters` sampled on a temperature
  grid; this is exact between grid points. Widen `temperature_grid_c` to allow
  Arrhenius extrapolation beyond the calibrated range.
- By default the reference temperature is the centroid of the records' temperatures in
  \(1/T\). This weakens the statistical coupling between each reference value and its
  activation energy without changing the fitted laws.

The trade-off: a single Arrhenius law per parameter can be too rigid over a wide
temperature range, especially for lumped parameters (hysteresis, capacitances) without
an Arrhenius mechanism. Compare both routes on held-out data, including
leave-one-temperature-out tests, as in `examples/lg_hg2_temperature.py`.

## Calibration vs validation

`FitResult.metrics` measure **goodness of fit** on the calibration data. Predictive
accuracy must come from `DigitalTwin.evaluate` on a different dataset, ideally with a
different current profile and SOC range. CellTwin warns if the evaluation data are
identical to the calibration data.
