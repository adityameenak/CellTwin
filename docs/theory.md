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

## Operating limits

`OperatingLimits` defines voltage and SOC windows. When a simulation leaves the window,
`on_limit` selects the behaviour: `"warn"` (default), `"stop"` (truncate before the
first violating sample, like a cycler cut-off), `"raise"` or `"ignore"`. Where SOC
leaves the tabulated OCV domain, OCV and terminal voltage are returned as NaN. The OCV
curve is never extrapolated.

## Assumptions and their consequences

| Assumption | Consequence | Planned extension |
|---|---|---|
| Isothermal; parameters independent of temperature | Parameters valid only near the calibration temperature (CellTwin warns on > 5 °C mismatch) | Lumped thermal model, temperature-dependent parameters |
| Parameters independent of current (and of SOC unless tabulated) | Errors grow at SOC extremes and high rates where kinetics are nonlinear | SOC tables available; temperature and current dependence planned |
| Single RC branch | Long diffusion tails (minutes to hours) are approximated poorly | 2RC / fractional elements |
| No hysteresis | Systematic charge/discharge OCV offset (significant for LFP and silicon anodes) | Hysteresis state |
| Fixed capacity, Coulombic efficiency 1 | No ageing within a simulation | Degradation models |
| Calibration starts relaxed (\(V_p(t_0) = 0\)) | A non-relaxed start biases estimates | Fit \(V_p(t_0)\) |

## Reference

G. L. Plett, *Battery Management Systems, Volume I: Battery Modeling*, Artech House,
2015. A standard treatment of equivalent-circuit models and their discretization.
