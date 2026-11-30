# Model theory

## First-order Thevenin model

The model represents the cell as an ideal voltage source equal to the open-circuit
voltage, in series with an ohmic resistance \(R_0\) and one parallel
\(R_1 C_1\) branch. With current \(I\) **positive during discharge**:

\[
\frac{d\,\mathrm{SOC}}{dt} = -\frac{I}{3600\,Q}
\]

\[
\frac{dV_p}{dt} = -\frac{V_p}{R_1 C_1} + \frac{I}{C_1}
\]

\[
V = \mathrm{OCV}(\mathrm{SOC}) - I R_0 - V_p
\]

The factor 3600 converts the capacity \(Q\) from Ah to A·s.

## Parameters and their physical meaning

| Parameter | Unit | Physical interpretation | Typical magnitude* |
|---|---|---|---|
| \(\mathrm{OCV}(\mathrm{SOC})\) | V | Equilibrium potential difference between the electrodes; set by electrode thermodynamics (stoichiometry window, staging). Measured with low-rate cycling or GITT. | 2.5–4.4 V |
| \(R_0\) | Ω | Ohmic resistance: electronic resistance of current collectors, tabs and electrode matrix, plus ionic resistance of the electrolyte in separator and pores and contact resistances. Produces the instantaneous voltage step \(\Delta V = -R_0\,\Delta I\). | mΩ to tens of mΩ |
| \(R_1\) | Ω | Polarization resistance: lumped charge-transfer (Butler–Volmer kinetics, linearized) and short-time mass-transport overpotentials. The quasi-steady overpotential under constant current is \(I R_1\). | similar order as \(R_0\) |
| \(C_1\) | F | Polarization capacitance: lumped electrochemical double-layer charging and short-time diffusion. Its magnitude has no direct geometric meaning; \(\tau_1\) is the physically interpretable quantity. | 10²–10⁵ F |
| \(\tau_1 = R_1 C_1\) | s | Relaxation time of the polarization voltage after a current change. | seconds to minutes |
| \(Q\) | Ah | Usable capacity between the SOC = 0 and SOC = 1 definitions. Preferably measured at the test temperature and rate. | – |
| \(V_p\) | V | Polarization voltage (state variable). | mV to ~100 mV |

\* Orders of magnitude for consumer-format cells, given only as orientation for
choosing bounds. They are not reference values.

## Exact discretization

Measured data are sampled at discrete, often irregular, times. Between two samples
CellTwin assumes a current shape and integrates the linear state equations exactly.

**Zero-order hold** (`current_interpolation="zoh"`, default). \(I(t) = I_k\) on
\([t_k, t_{k+1})\). With \(\Delta t_k = t_{k+1} - t_k\) and
\(a_k = e^{-\Delta t_k/\tau_1}\):

\[
V_{p,k+1} = a_k\,V_{p,k} + R_1\,(1 - a_k)\,I_k
\qquad
\mathrm{SOC}_{k+1} = \mathrm{SOC}_k - \frac{I_k\,\Delta t_k}{3600\,Q}
\]

**First-order hold** (`current_interpolation="linear"`). \(I(t)\) varies linearly
from \(I_k\) to \(I_{k+1}\):

\[
V_{p,k+1} = a_k V_{p,k} + R_1\left[(1-a_k) I_k
  + \left(1 - \frac{1-a_k}{\Delta t_k/\tau_1}\right)(I_{k+1} - I_k)\right]
\]

with trapezoidal SOC integration. For \(\Delta t_k/\tau_1 < 10^{-4}\) the bracketed
factor is evaluated by its Taylor series to avoid cancellation.

Properties:

- **Exact** for the assumed current shape: no time-step error.
- **Unconditionally stable**: \(0 < a_k < 1\) for every \(\Delta t_k > 0\), so step
  sizes from microseconds to days are handled without overflow.
- **No resampling** of irregular experimental data is needed.

Choose `"zoh"` for piecewise-constant applied current logged at step starts (pulse
tests, most cycler programs). Choose `"linear"` for smoothly varying, densely sampled
current (e.g. drive-cycle power profiles).

## SOC-dependent parameters

`SOCDependentParameters` tabulates R0, R1 and C1 at SOC breakpoints. Values between
breakpoints are interpolated linearly, and the end values are held outside the grid.
SOC does not depend on the polarization state, so the SOC trajectory is computed
first. Each sampling interval then uses R1 and C1 at its **midpoint SOC**, and the
exact RC update above is applied with those values:

\[
V_{p,k+1} = a_k V_{p,k} + R_1(\bar s_k)\,(1 - a_k)\,I_k,\qquad
a_k = e^{-\Delta t_k / (R_1(\bar s_k) C_1(\bar s_k))},\qquad
\bar s_k = \tfrac12(\mathrm{SOC}_k + \mathrm{SOC}_{k+1})
\]

This is second-order accurate in the SOC change per step (verified by a convergence
test) and remains unconditionally stable. R0 is evaluated at each sample's SOC.

## Second RC branch and hysteresis

**Second RC branch.** An optional second branch (R2, C2) is added in series:

\[
V = \mathrm{OCV}(\mathrm{SOC}) + M h - I R_0 - V_{p1} - V_{p2},
\qquad \frac{dV_{p2}}{dt} = -\frac{V_{p2}}{R_2 C_2} + \frac{I}{C_2}
\]

Each branch is integrated exactly as above. Typically \(\tau_2 = R_2 C_2\) is much
longer than \(\tau_1\) and represents slower, diffusion-dominated relaxation. The two
branches are mathematically interchangeable. CellTwin starts the fit with
\(\tau_1 \approx 10\) s and \(\tau_2 \approx 600\) s, and notes when the "first"
branch ends up slower.

**One-state hysteresis** (Plett, 2015). A dimensionless state \(h \in [-1, 1]\) evolves
with charge throughput:

\[
\frac{dh}{dt} = -\gamma \frac{|I|}{3600\,Q}\big(h + \operatorname{sign}(I)\big)
\]

Discharge drives \(h \to -1\), charge drives \(h \to +1\), and rest leaves \(h\)
unchanged. The equilibrium voltage is \(\mathrm{OCV} + M h\), so the OCV curve should
be the **average** of the charge and discharge equilibrium branches. The C/20 average
from `pseudo_ocv_from_low_rate_test` is exactly that. Over an interval with charge
throughput \(\Delta q = |I|\Delta t/(3600 Q)\) the exact update is

\[
h_{k+1} = e^{-\gamma\Delta q} h_k - \big(1 - e^{-\gamma\Delta q}\big)\operatorname{sign}(I_k)
\]

| Parameter | Unit | Meaning |
|---|---|---|
| \(R_2, C_2\) | Ω, F | Second (usually slow) polarization branch; \(\tau_2 = R_2 C_2\) |
| \(M\) | V | Hysteresis magnitude: half the fully developed charge/discharge equilibrium gap |
| \(\gamma\) | – | Hysteresis rate: one e-fold change of \(h\) per \(1/\gamma\) of SOC throughput |
| \(h_0\) | – | Initial hysteresis state: +1 after a full charge, −1 after a long discharge |

## Current-dependent resistance (Butler-Volmer)

In the linear circuit above the voltage drop across R0 and the RC branches is
proportional to current. Charge-transfer kinetics are not: the overpotential needed to
drive a reaction grows roughly logarithmically at high current. An optional term adds
the symmetric Butler-Volmer overpotential, solved for \(\eta\):

\[
I = 2 I_0 \sinh\!\left(\frac{\alpha F \eta}{R T}\right)
\quad\Longrightarrow\quad
\eta(I, T) = \frac{R T}{\alpha F}\,\operatorname{asinh}\!\left(\frac{I}{2 I_0}\right),
\qquad \alpha = 0.5
\]

\[
V = \mathrm{OCV}(\mathrm{SOC}) + M h - I R_0 - V_{p1} - V_{p2} - \eta(I, T)
\]

- **Small currents.** \(\eta \approx I \cdot RT/(F I_0)\): the term acts as an extra
  ohmic resistance \(R_\mathrm{ct} = RT/(F I_0)\).
- **Large currents.** \(\eta \approx (2RT/F)\ln(I/I_0)\) (Tafel regime): the effective
  resistance \(\eta/I\) falls with current.
- **Temperature.** \(T\) is the measured cell temperature at each sample, so
  `temperature_c` is required whenever the term is present. \(I_0\) itself is usually
  strongly thermally activated; it can be scheduled on temperature like any other
  parameter (per-temperature sets or a global Arrhenius fit).
- **One parameter.** The exchange current \(I_0\) [A] is a single scalar for the whole
  cell. It lumps both electrodes and their electrochemically active areas; it is not a
  current density. \(\alpha\) is fixed at 0.5 (symmetric kinetics), because the
  available pulse data cannot separate anodic and cathodic transfer coefficients.
- **Instantaneous.** The overpotential follows the current with no dynamics of its
  own; the double-layer charging time is assumed short compared with the sampling
  interval. With the term present, R0 represents the remaining, purely ohmic part of
  the instantaneous resistance.

| Parameter | Unit | Meaning |
|---|---|---|
| \(I_0\) | A | Cell-level exchange current; small-signal charge-transfer resistance \(RT/(F I_0)\) |

## Concentration (diffusion) overpotential

When current flows, the reacting species is depleted at one side of a diffusion layer
and accumulates at the other. The resulting concentration overpotential builds up
over a diffusion time and grows steeply as the current approaches a limiting current.
An optional term represents it with one dimensionless diffusion state \(x\) (the
relative surface depletion, lumped for the cell):

\[
\tau_d \frac{dx}{dt} = \frac{I}{I_\mathrm{lim}} - x,
\qquad
\eta_c(x, T) = \frac{R T}{F}\,\ln\frac{1 + x}{1 - x} = \frac{2RT}{F}\operatorname{atanh}(x)
\]

\[
V = \mathrm{OCV}(\mathrm{SOC}) + M h - I R_0 - V_{p1} - V_{p2} - \eta_{ct} - \eta_c
\]

- **Sustained current.** Under constant current \(x \to I/I_\mathrm{lim}\). The
  overpotential diverges as the current approaches the limiting current
  \(I_\mathrm{lim}\), the classical Nernstian picture of a fully depleted diffusion
  layer.
- **Small currents.** \(\eta_c \approx (2RT/F)\,x\): the term is a linear RC branch
  with resistance \(2RT/(F I_\mathrm{lim})\) and time constant \(\tau_d\).
- **Exact integration.** The state equation is linear, so it is integrated exactly
  like an RC branch. The state stays within the range of \(I/I_\mathrm{lim}\) visited,
  so it can reach \(\pm 1\) only if a current at or above \(I_\mathrm{lim}\) is
  sustained. There the voltage is undefined and returned as NaN with a warning.
- **Symmetric.** Charge and discharge use the same \(I_\mathrm{lim}\) and \(\tau_d\);
  there is no dependence on SOC.
- **Temperature.** \(T\) is the measured cell temperature, which is therefore required.
  \(I_\mathrm{lim}\) and \(\tau_d\) can be scheduled on temperature like the other
  parameters.

| Parameter | Unit | Meaning |
|---|---|---|
| \(I_\mathrm{lim}\) | A | Limiting current; small-signal resistance \(2RT/(F I_\mathrm{lim})\) |
| \(\tau_d\) | s | Diffusion time constant of the depletion |

## Temperature dependence

`TemperatureDependentParameters` holds one calibrated parameter set per temperature
(constant or SOC tables, all with the same structure). Between calibration
temperatures every positive parameter is interpolated **linearly in \(\ln p\) versus
\(1/T\)**:

\[
\ln p(T) = (1-w)\ln p_i + w \ln p_{i+1},\qquad
w = \frac{1/T - 1/T_i}{1/T_{i+1} - 1/T_i}
\]

This piecewise Arrhenius interpolation reproduces the calibrated values exactly, and
reproduces any pure Arrhenius law \(p \propto e^{E_a/RT}\) exactly. Outside the
calibrated range the end values are held.

**Scheduling on measured temperature.** Pass the measured cell temperature
(`temperature_c`, one value per sample) to `TheveninModel.simulate`. R0 follows each
sample's temperature, and the RC branches and the hysteresis rate follow each
interval's mean temperature, so self-heating during a test changes the parameters as
it happens. Capacity, which sets the SOC scale, is interpolated linearly in
temperature at the first sample and then held. Pass the OCV curve that applies at the
test's ambient temperature.

Temperature here is an **input**, not a state: CellTwin does not yet predict
temperature. A lumped thermal model is on the roadmap.

| Assumption | Consequence |
|---|---|
| Parameters depend on temperature through the calibrated sets (or Arrhenius laws) | Accuracy depends on how well each calibration identifies its parameters |
| Capacity and OCV fixed per simulation | Large temperature swings within one test change the SOC scale in reality but not in the model |

## Operating limits

`OperatingLimits` defines voltage and SOC windows. When a simulation leaves the window,
`on_limit` selects the behaviour: `"warn"` (default), `"stop"` (truncate before the
first violating sample, like a cycler cut-off), `"raise"` or `"ignore"`. Where SOC
leaves the tabulated OCV domain, OCV and terminal voltage are returned as NaN. The OCV
curve is never extrapolated.

## Assumptions and their consequences

| Assumption | Consequence | Planned extension |
|---|---|---|
| Temperature is an input (measured), not predicted | Temperature-dependent parameters need the measured cell temperature; no thermal prediction | Lumped thermal model |
| Circuit elements independent of current; optional charge-transfer term with symmetric kinetics (α = 0.5) and a scalar \(I_0\) | Diffusion-related nonlinearity at high rates and low SOC is not represented | SOC tables, temperature dependence, a Butler-Volmer term and a one-time-constant concentration overpotential available |
| One or two RC branches | Long diffusion tails are approximated by at most two time constants | Fractional elements |
| One-state hysteresis with constant M and γ (optional) | No SOC dependence of the hysteresis magnitude, no instantaneous hysteresis | SOC-dependent M |
| Fixed capacity, Coulombic efficiency 1 | No ageing within a simulation | Degradation models |
| Calibration starts relaxed (\(V_p(t_0) = 0\)) | A non-relaxed start biases estimates | Fit \(V_p(t_0)\) |

## Reference

G. L. Plett, *Battery Management Systems, Volume I: Battery Modeling*, Artech House,
2015. A standard treatment of equivalent-circuit models and their discretization.

A. J. Bard and L. R. Faulkner, *Electrochemical Methods: Fundamentals and
Applications*, 2nd ed., Wiley, 2001. Electrode kinetics and the Butler-Volmer
equation.
