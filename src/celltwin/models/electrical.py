r"""Thevenin equivalent-circuit model of a lithium-ion cell (1RC or 2RC, optional hysteresis).

Circuit
-------
An ideal voltage source :math:`\mathrm{OCV}(\mathrm{SOC})` in series with an ohmic
resistance :math:`R_0` and one parallel :math:`R_1 C_1` branch::

    +---[ R0 ]---+---[ R1 ]---+
    |            |            |
  OCV(SOC)       +---| C1 |---+---- V_terminal

Governing equations (current :math:`I` positive during discharge)
-----------------------------------------------------------------
.. math::

    \frac{d\,\mathrm{SOC}}{dt} = -\frac{I}{3600\,Q}, \qquad
    \frac{dV_p}{dt} = -\frac{V_p}{R_1 C_1} + \frac{I}{C_1}, \qquad
    V = \mathrm{OCV}(\mathrm{SOC}) - I R_0 - V_p

with :math:`Q` the capacity [Ah] and :math:`V_p` the polarization voltage across the
RC branch.

Discretization
--------------
Both state equations are linear in the states, so they are integrated *exactly*
between samples for an assumed current shape (no Euler error, unconditionally stable
for any step size, valid for irregular sampling). With :math:`\Delta t_k = t_{k+1}-t_k`,
:math:`\tau = R_1 C_1` and :math:`a_k = e^{-\Delta t_k/\tau}`:

* ``current_interpolation="zoh"`` (default; zero-order hold, current :math:`I_k` held
  on :math:`[t_k, t_{k+1})`):

  .. math::

      V_{p,k+1} = a_k V_{p,k} + R_1 (1 - a_k) I_k, \qquad
      \mathrm{SOC}_{k+1} = \mathrm{SOC}_k - \frac{I_k \Delta t_k}{3600 Q}

* ``current_interpolation="linear"`` (first-order hold, current linear between samples):

  .. math::

      V_{p,k+1} = a_k V_{p,k} + R_1\Big[(1-a_k) I_k
          + \big(1 - \tfrac{1-a_k}{\Delta t_k/\tau}\big)(I_{k+1} - I_k)\Big]

  and trapezoidal SOC integration.

Use ``"zoh"`` when the current is applied as piecewise-constant steps whose new value
is logged at the step start (typical of pulse tests); use ``"linear"`` for smoothly
varying, densely sampled current.

SOC-dependent parameters
------------------------
With :class:`SOCDependentParameters`, R0, R1 and C1 are look-up tables over SOC,
interpolated linearly between breakpoints and held at the end values outside them.
Because SOC does not depend on the polarization state, the SOC trajectory is computed
first. Each sampling interval then uses R1 and C1 evaluated at the interval's midpoint
SOC, and the exact RC update above is applied with those values. This is
second-order accurate in the SOC change per step, which is tiny for any realistic
sampling, and it keeps unconditional stability. R0 is evaluated at each sample's SOC.

Second RC branch and hysteresis
-------------------------------
Optionally a second RC branch (R2, C2) is added in series, typically with a longer
time constant to represent slow, diffusion-dominated relaxation. Each branch is
integrated exactly as above and the terminal voltage subtracts both:
:math:`V = \mathrm{OCV} + M h - I R_0 - V_{p1} - V_{p2}`.

Optional hysteresis follows the one-state model of Plett (2015). A state
:math:`h \in [-1, 1]` evolves as

.. math::

    \frac{dh}{dt} = -\gamma \frac{|I|}{3600\,Q}\,\big(h + \operatorname{sign}(I)\big),

so that discharge drives :math:`h \to -1`, charge drives :math:`h \to +1`, and rest
leaves it unchanged. It adds :math:`M h` to the OCV, which should therefore be the
average of the charge and discharge equilibrium curves. Over an interval with charge
throughput :math:`\Delta q = |I|\Delta t/(3600 Q)`, the exact update is
:math:`h_{k+1} = e^{-\gamma\Delta q} h_k - (1 - e^{-\gamma\Delta q})\operatorname{sign}(I_k)`.

Current-dependent (Butler-Volmer) charge-transfer overpotential
--------------------------------------------------------------
Optionally a charge-transfer overpotential with symmetric Butler-Volmer kinetics
(transfer coefficient :math:`\alpha = 0.5`) is added in series with :math:`R_0`:

.. math::

    \eta_{ct}(I, T) = \frac{R T}{\alpha F}\,
        \operatorname{asinh}\!\left(\frac{I}{2 I_0}\right),
    \qquad V = \mathrm{OCV} + M h - I R_0 - \eta_{ct} - V_{p1} - V_{p2}

with exchange current :math:`I_0` [A], cell temperature :math:`T` [K], gas constant
:math:`R` and Faraday constant :math:`F`. The double-layer time constant of the
charge-transfer reaction (typically milliseconds) is far below practical sampling
intervals, so :math:`\eta_{ct}` is treated as instantaneous and is evaluated at each
sample's current and measured temperature. At small currents it acts as a resistance
:math:`R T / (F I_0)`. At large currents it grows only logarithmically, so the
effective resistance decreases with current, as observed for kinetically limited
cells, especially at low temperature. A model with :math:`I_0` therefore requires
``temperature_c`` in :meth:`TheveninModel.simulate`.

Concentration (diffusion) overpotential
---------------------------------------
Optionally a concentration overpotential is added. A dimensionless diffusion state
:math:`x` (the relative depletion of the reacting species at the electrode surface,
lumped for the cell) follows the current with a first-order lag:

.. math::

    \tau_d \frac{dx}{dt} = \frac{I}{I_{lim}} - x, \qquad
    \eta_{c}(x, T) = \frac{R T}{F}\,\ln\frac{1 + x}{1 - x}
                   = \frac{2 R T}{F}\,\operatorname{atanh}(x)

with limiting current :math:`I_{lim}` [A] and diffusion time constant
:math:`\tau_d` [s]. Under a sustained current :math:`x \to I / I_{lim}`; the
overpotential grows without bound as the current approaches the limiting current, as
in the classical Nernstian description of a depleted diffusion layer. For small
:math:`x` it is a linear RC branch with resistance :math:`2RT/(F I_{lim})` and time
constant :math:`\tau_d`. The state equation is linear and integrated exactly like an RC
branch, so :math:`x` stays inside the range of :math:`I/I_{lim}` visited. Where
:math:`|x| \ge 1` (the limiting current was sustained) the overpotential is undefined
and the terminal voltage is returned as NaN. A model with :math:`I_{lim}` requires
``temperature_c``.

Physical assumptions
--------------------
* Isothermal: parameters do not depend on temperature.
* Parameters are constant (:class:`TheveninParameters`) or circuit elements depend on
  SOC only (:class:`SOCDependentParameters`); no dependence on current magnitude or
  direction, or age.
* Linear RC dynamics: one or two time constants represent charge-transfer,
  double-layer and diffusion effects.
* Hysteresis, if enabled, has a constant magnitude M and rate gamma, is symmetric
  about the OCV curve, and has no instantaneous component.
* The charge-transfer term, if enabled, is symmetric (alpha = 0.5) and instantaneous;
  the concentration term, if enabled, has one diffusion time constant and is
  symmetric in charge and discharge; all other circuit elements are linear.
* Capacity is fixed, and Coulombic efficiency is 1 in the SOC equation.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import OperatingLimitError, OperatingLimitWarning, ParameterError
from celltwin.models.ocv import OCVCurve
from celltwin.utils.arrays import validate_time_current
from celltwin.utils.units import SECONDS_PER_HOUR

CurrentInterpolation = Literal["zoh", "linear"]
LimitAction = Literal["warn", "stop", "raise", "ignore"]

PARAMETER_ATTRIBUTES: dict[str, str] = {
    "R0": "r0_ohm",
    "R1": "r1_ohm",
    "C1": "c1_farad",
    "R2": "r2_ohm",
    "C2": "c2_farad",
    "M": "hysteresis_v",
    "GAMMA": "hysteresis_rate",
    "I0": "exchange_current_a",
    "ILIM": "limiting_current_a",
    "TAUD": "diffusion_time_s",
}
"""Map from conventional symbols to parameter attribute names."""

PARAMETER_UNITS: dict[str, str] = {
    "R0": "Ohm",
    "R1": "Ohm",
    "C1": "F",
    "R2": "Ohm",
    "C2": "F",
    "M": "V",
    "GAMMA": "-",
    "I0": "A",
    "ILIM": "A",
    "TAUD": "s",
    "SOC0": "-",
    **{
        f"EA_{symbol}": "kJ/mol"
        for symbol in ("R0", "R1", "C1", "R2", "C2", "M", "GAMMA", "I0", "ILIM", "TAUD")
    },
}
"""Units by symbol; ``EA_<symbol>`` are activation energies of the Arrhenius fit."""

CIRCUIT_SYMBOLS: tuple[str, ...] = ("R0", "R1", "C1", "R2", "C2")
"""Circuit elements; these can be tabulated over SOC."""

HYSTERESIS_SYMBOLS: tuple[str, ...] = ("M", "GAMMA")
"""Hysteresis parameters (scalars)."""

CHARGE_TRANSFER_SYMBOLS: tuple[str, ...] = ("I0",)
"""Butler-Volmer exchange current (scalar)."""

CONCENTRATION_SYMBOLS: tuple[str, ...] = ("ILIM", "TAUD")
"""Concentration overpotential: limiting current and diffusion time constant (scalars)."""

SCALAR_PARAMETER_SYMBOLS: tuple[str, ...] = (
    HYSTERESIS_SYMBOLS + CHARGE_TRANSFER_SYMBOLS + CONCENTRATION_SYMBOLS
)
"""Parameters that are scalars even in SOC-dependent parameter sets."""

FARADAY_CONSTANT = 96485.33212
"""Faraday constant [C/mol]."""

MOLAR_GAS_CONSTANT = 8.314462618
"""Molar gas constant [J/(mol K)]."""

CHARGE_TRANSFER_ALPHA = 0.5
"""Transfer coefficient of the symmetric Butler-Volmer term."""


def charge_transfer_overpotential(
    current_a: ArrayLike, exchange_current_a: ArrayLike, temperature_c: ArrayLike
) -> NDArray[np.float64]:
    """Symmetric Butler-Volmer overpotential ``(RT / (alpha F)) asinh(I / (2 I0))`` [V].

    Positive for discharge current (it lowers the terminal voltage). Inputs broadcast.
    """
    temperature_k = np.asarray(temperature_c, dtype=float) + 273.15
    scale = MOLAR_GAS_CONSTANT * temperature_k / (CHARGE_TRANSFER_ALPHA * FARADAY_CONSTANT)
    return scale * np.arcsinh(
        np.asarray(current_a, dtype=float) / (2.0 * np.asarray(exchange_current_a, dtype=float))
    )


def concentration_overpotential(
    diffusion_state: ArrayLike, temperature_c: ArrayLike
) -> NDArray[np.float64]:
    """Concentration overpotential ``(RT / F) ln((1 + x) / (1 - x))`` [V].

    Positive for a positive (discharge) diffusion state; NaN where ``|x| >= 1`` (the
    limiting current was sustained, so the overpotential is undefined). Inputs
    broadcast.
    """
    x = np.asarray(diffusion_state, dtype=float)
    temperature_k = np.asarray(temperature_c, dtype=float) + 273.15
    inside = np.abs(x) < 1.0
    safe = np.where(inside, x, 0.0)
    eta = (
        MOLAR_GAS_CONSTANT * temperature_k / FARADAY_CONSTANT * (np.log1p(safe) - np.log1p(-safe))
    )
    return np.where(inside, eta, np.nan)


def integrate_diffusion_state(
    time_s: NDArray[np.float64],
    current_a: NDArray[np.float64],
    limiting_current_a: float | NDArray[np.float64],
    diffusion_time_s: float | NDArray[np.float64],
    initial_state: float = 0.0,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """Exact discrete-time solution of ``tau_d dx/dt = I / I_lim - x``.

    The same linear first-order system as an RC branch with ``R = 1 / I_lim`` and
    ``C = tau_d * I_lim``. Parameters are scalars or arrays with one value per
    sampling interval.
    """
    resistance = 1.0 / np.asarray(limiting_current_a, dtype=float)
    capacitance = np.asarray(diffusion_time_s, dtype=float) / resistance
    return integrate_polarization(
        time_s, current_a, resistance, capacitance, initial_state, interpolation
    )


class CircuitValues(NamedTuple):
    """Circuit element values evaluated at one or more SOC values."""

    r0_ohm: NDArray[np.float64]
    r1_ohm: NDArray[np.float64]
    c1_farad: NDArray[np.float64]
    r2_ohm: NDArray[np.float64] | None = None
    c2_farad: NDArray[np.float64] | None = None


def _positive_scalar(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ParameterError(f"{name} must be a number; got {value!r}.") from exc
    if not np.isfinite(number) or number <= 0.0:
        raise ParameterError(f"{name} must be positive and finite; got {value!r}.")
    return number


def _check_pair(first: Any, second: Any, names: tuple[str, str], element: str) -> None:
    if (first is None) != (second is None):
        raise ParameterError(f"{names[0]} and {names[1]} must both be given for the {element}.")


@dataclass(frozen=True)
class TheveninParameters:
    """Parameters of the Thevenin model: one or two RC branches, optional hysteresis.

    Attributes
    ----------
    r0_ohm
        Ohmic (series) resistance R0 [Ohm]: electronic and ionic resistance of current
        collectors, electrodes, electrolyte and contacts; produces the instantaneous
        voltage step when current changes.
    r1_ohm
        Polarization resistance R1 [Ohm] of the first RC branch: lumped charge-transfer
        and short-time mass-transport resistance; quasi-steady overpotential ``I * R1``.
    c1_farad
        Polarization capacitance C1 [F] of the first RC branch; ``tau1 = R1 * C1``.
    capacity_ah
        Usable capacity Q [Ah] relating charge throughput to SOC.
    r2_ohm, c2_farad
        Optional second RC branch [Ohm, F], typically representing slower
        (diffusion-dominated) relaxation with ``tau2 = R2 * C2``. Both or neither.
    hysteresis_v
        Optional hysteresis magnitude M [V]. With a fully developed hysteresis state
        the equilibrium voltage is ``OCV + M`` after charging and ``OCV - M`` after
        discharging, so the OCV curve should be the average of the charge and
        discharge branches (as produced by
        :func:`celltwin.estimation.pseudo_ocv_from_low_rate_test`).
    hysteresis_rate
        Optional hysteresis rate gamma [-]: the hysteresis state relaxes towards its
        limit by a factor ``exp(-gamma * |dSOC|)`` per SOC throughput. Both hysteresis
        parameters or neither.
    exchange_current_a
        Optional Butler-Volmer exchange current I0 [A] of the instantaneous
        charge-transfer overpotential (see module documentation). Requires the cell
        temperature in simulation.
    limiting_current_a, diffusion_time_s
        Optional concentration overpotential: limiting current I_lim [A] and diffusion
        time constant tau_d [s] (see module documentation). Both or neither; requires
        the cell temperature in simulation.
    """

    r0_ohm: float
    r1_ohm: float
    c1_farad: float
    capacity_ah: float
    r2_ohm: float | None = None
    c2_farad: float | None = None
    hysteresis_v: float | None = None
    hysteresis_rate: float | None = None
    exchange_current_a: float | None = None
    limiting_current_a: float | None = None
    diffusion_time_s: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.default is None:
                continue
            object.__setattr__(self, field.name, _positive_scalar(value, field.name))
        _check_pair(self.r2_ohm, self.c2_farad, ("r2_ohm", "c2_farad"), "second RC branch")
        _check_pair(
            self.hysteresis_v,
            self.hysteresis_rate,
            ("hysteresis_v", "hysteresis_rate"),
            "hysteresis model",
        )
        _check_pair(
            self.limiting_current_a,
            self.diffusion_time_s,
            ("limiting_current_a", "diffusion_time_s"),
            "concentration overpotential",
        )

    @property
    def n_rc(self) -> int:
        """Number of RC branches (1 or 2)."""
        return 1 if self.r2_ohm is None else 2

    @property
    def has_hysteresis(self) -> bool:
        """True if the hysteresis model is active."""
        return self.hysteresis_v is not None

    @property
    def has_charge_transfer(self) -> bool:
        """True if the Butler-Volmer charge-transfer term is active."""
        return self.exchange_current_a is not None

    @property
    def has_concentration(self) -> bool:
        """True if the concentration overpotential is active."""
        return self.limiting_current_a is not None

    @property
    def needs_temperature(self) -> bool:
        """True if simulation needs the cell temperature."""
        return self.has_charge_transfer or self.has_concentration

    @property
    def symbols(self) -> tuple[str, ...]:
        """Symbols of the parameters present in this model."""
        return tuple(s for s, a in PARAMETER_ATTRIBUTES.items() if getattr(self, a) is not None)

    @property
    def tau1_s(self) -> float:
        """RC time constant ``tau1 = R1 * C1`` [s]."""
        return self.r1_ohm * self.c1_farad

    @property
    def tau2_s(self) -> float | None:
        """RC time constant ``tau2 = R2 * C2`` [s], or None without a second branch."""
        return None if self.r2_ohm is None else self.r2_ohm * self.c2_farad  # type: ignore[operator]

    def to_dict(self) -> dict[str, float | None]:
        """Parameters as a plain dictionary (attribute names as keys)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TheveninParameters:
        """Build from a dictionary produced by :meth:`to_dict`."""
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    def with_values(self, **changes: float | None) -> TheveninParameters:
        """Return a copy with some attributes replaced (validation re-applied)."""
        return replace(self, **changes)  # type: ignore[arg-type]  # validated by __post_init__

    def get(self, symbol: str) -> float:
        """Return a parameter by its symbol (``"R0"``, ``"R1"``, ``"C1"``, ``"R2"``, ...)."""
        if symbol not in PARAMETER_ATTRIBUTES:
            raise ParameterError(
                f"Unknown parameter {symbol!r}; expected one of {list(PARAMETER_ATTRIBUTES)}."
            )
        value = getattr(self, PARAMETER_ATTRIBUTES[symbol])
        if value is None:
            raise ParameterError(f"{symbol} is not part of this model.")
        return float(value)

    def at_soc(self, soc: ArrayLike) -> CircuitValues:
        """Element values at the given SOC (constant, broadcast to the shape of ``soc``)."""
        shape = np.shape(soc)

        def full(value: float | None) -> NDArray[np.float64] | None:
            return None if value is None else np.full(shape, value)

        return CircuitValues(
            np.full(shape, self.r0_ohm),
            np.full(shape, self.r1_ohm),
            np.full(shape, self.c1_farad),
            full(self.r2_ohm),
            full(self.c2_farad),
        )


def _readonly(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.array(values, dtype=float)
    if array.ndim != 1:
        raise ParameterError(f"{name} must be one-dimensional.")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class SOCDependentParameters:
    """Thevenin parameters with circuit elements tabulated over state of charge.

    R0, R1, C1 (and optionally R2, C2) are given at common SOC breakpoints and
    interpolated linearly in between. Outside the breakpoint range the end values are
    held constant; choose breakpoints that span the SOC range of interest. Hysteresis
    parameters, if used, are scalars.

    Attributes
    ----------
    soc_breakpoints
        Strictly increasing SOC values in [0, 1] (at least two).
    r0_ohm, r1_ohm, c1_farad
        Values at each breakpoint [Ohm, Ohm, F]; positive and finite. See
        :class:`TheveninParameters` for their physical meaning.
    capacity_ah
        Usable capacity Q [Ah].
    r2_ohm, c2_farad
        Optional second-branch tables [Ohm, F]; both or neither.
    hysteresis_v, hysteresis_rate
        Optional scalar hysteresis magnitude M [V] and rate gamma [-]; both or neither.
    exchange_current_a
        Optional scalar Butler-Volmer exchange current I0 [A].
    limiting_current_a, diffusion_time_s
        Optional scalar concentration-overpotential parameters [A, s]; both or neither.
    """

    soc_breakpoints: NDArray[np.float64]
    r0_ohm: NDArray[np.float64]
    r1_ohm: NDArray[np.float64]
    c1_farad: NDArray[np.float64]
    capacity_ah: float
    r2_ohm: NDArray[np.float64] | None = None
    c2_farad: NDArray[np.float64] | None = None
    hysteresis_v: float | None = None
    hysteresis_rate: float | None = None
    exchange_current_a: float | None = None
    limiting_current_a: float | None = None
    diffusion_time_s: float | None = None

    def __post_init__(self) -> None:
        soc = _readonly(self.soc_breakpoints, "soc_breakpoints")
        if soc.size < 2:
            raise ParameterError("At least two SOC breakpoints are required.")
        if not np.all(np.isfinite(soc)) or np.min(soc) < 0.0 or np.max(soc) > 1.0:
            raise ParameterError("SOC breakpoints must be finite and lie in [0, 1].")
        if np.any(np.diff(soc) <= 0.0):
            raise ParameterError("SOC breakpoints must be strictly increasing.")
        object.__setattr__(self, "soc_breakpoints", soc)
        _check_pair(self.r2_ohm, self.c2_farad, ("r2_ohm", "c2_farad"), "second RC branch")
        _check_pair(
            self.hysteresis_v,
            self.hysteresis_rate,
            ("hysteresis_v", "hysteresis_rate"),
            "hysteresis model",
        )
        _check_pair(
            self.limiting_current_a,
            self.diffusion_time_s,
            ("limiting_current_a", "diffusion_time_s"),
            "concentration overpotential",
        )
        for name in ("r0_ohm", "r1_ohm", "c1_farad", "r2_ohm", "c2_farad"):
            if getattr(self, name) is None:
                continue
            values = _readonly(getattr(self, name), name)
            if values.shape != soc.shape:
                raise ParameterError(
                    f"{name} has {values.size} values for {soc.size} SOC breakpoints."
                )
            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
                raise ParameterError(f"{name} values must be positive and finite.")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "capacity_ah", _positive_scalar(self.capacity_ah, "capacity_ah"))
        for name in (
            "hysteresis_v",
            "hysteresis_rate",
            "exchange_current_a",
            "limiting_current_a",
            "diffusion_time_s",
        ):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _positive_scalar(getattr(self, name), name))

    @classmethod
    def from_constant(
        cls, parameters: TheveninParameters, soc_breakpoints: ArrayLike
    ) -> SOCDependentParameters:
        """Table with the same constant values at every breakpoint."""
        soc = np.asarray(soc_breakpoints, dtype=float)

        def full(value: float | None) -> NDArray[np.float64] | None:
            return None if value is None else np.full(soc.shape, value)

        return cls(
            soc_breakpoints=soc,
            r0_ohm=np.full(soc.shape, parameters.r0_ohm),
            r1_ohm=np.full(soc.shape, parameters.r1_ohm),
            c1_farad=np.full(soc.shape, parameters.c1_farad),
            capacity_ah=parameters.capacity_ah,
            r2_ohm=full(parameters.r2_ohm),
            c2_farad=full(parameters.c2_farad),
            hysteresis_v=parameters.hysteresis_v,
            hysteresis_rate=parameters.hysteresis_rate,
            exchange_current_a=parameters.exchange_current_a,
            limiting_current_a=parameters.limiting_current_a,
            diffusion_time_s=parameters.diffusion_time_s,
        )

    def resampled(self, soc_breakpoints: ArrayLike) -> SOCDependentParameters:
        """Table interpolated onto new breakpoints."""
        soc = np.asarray(soc_breakpoints, dtype=float)
        values = self.at_soc(soc)
        return SOCDependentParameters(
            soc,
            values.r0_ohm,
            values.r1_ohm,
            values.c1_farad,
            capacity_ah=self.capacity_ah,
            r2_ohm=values.r2_ohm,
            c2_farad=values.c2_farad,
            hysteresis_v=self.hysteresis_v,
            hysteresis_rate=self.hysteresis_rate,
            exchange_current_a=self.exchange_current_a,
            limiting_current_a=self.limiting_current_a,
            diffusion_time_s=self.diffusion_time_s,
        )

    @property
    def n_rc(self) -> int:
        """Number of RC branches (1 or 2)."""
        return 1 if self.r2_ohm is None else 2

    @property
    def has_hysteresis(self) -> bool:
        """True if the hysteresis model is active."""
        return self.hysteresis_v is not None

    @property
    def has_charge_transfer(self) -> bool:
        """True if the Butler-Volmer charge-transfer term is active."""
        return self.exchange_current_a is not None

    @property
    def has_concentration(self) -> bool:
        """True if the concentration overpotential is active."""
        return self.limiting_current_a is not None

    @property
    def needs_temperature(self) -> bool:
        """True if simulation needs the cell temperature."""
        return self.has_charge_transfer or self.has_concentration

    @property
    def symbols(self) -> tuple[str, ...]:
        """Symbols of the parameters present in this model."""
        return tuple(s for s, a in PARAMETER_ATTRIBUTES.items() if getattr(self, a) is not None)

    @property
    def tau1_s(self) -> NDArray[np.float64]:
        """RC time constant ``R1 * C1`` at each breakpoint [s]."""
        return self.r1_ohm * self.c1_farad

    @property
    def tau2_s(self) -> NDArray[np.float64] | None:
        """RC time constant ``R2 * C2`` at each breakpoint [s], or None."""
        return None if self.r2_ohm is None else self.r2_ohm * self.c2_farad  # type: ignore[operator]

    def at_soc(self, soc: ArrayLike) -> CircuitValues:
        """Element values at the given SOC (linear interpolation, end values held)."""
        s = np.asarray(soc, dtype=float)

        def interp(table: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
            return None if table is None else np.interp(s, self.soc_breakpoints, table)

        return CircuitValues(
            np.interp(s, self.soc_breakpoints, self.r0_ohm),
            np.interp(s, self.soc_breakpoints, self.r1_ohm),
            np.interp(s, self.soc_breakpoints, self.c1_farad),
            interp(self.r2_ohm),
            interp(self.c2_farad),
        )

    def get(self, symbol: str) -> NDArray[np.float64] | float:
        """Breakpoint values of a circuit element, or the value of a hysteresis parameter."""
        if symbol not in PARAMETER_ATTRIBUTES:
            raise ParameterError(
                f"Unknown parameter {symbol!r}; expected one of {list(PARAMETER_ATTRIBUTES)}."
            )
        value = getattr(self, PARAMETER_ATTRIBUTES[symbol])
        if value is None:
            raise ParameterError(f"{symbol} is not part of this model.")
        return float(value) if symbol in SCALAR_PARAMETER_SYMBOLS else np.array(value)

    def with_values(self, **changes: ArrayLike | float | None) -> SOCDependentParameters:
        """Return a copy with some attributes replaced (validation re-applied)."""
        return replace(self, **changes)  # type: ignore[arg-type]  # validated by __post_init__

    def table(self) -> pd.DataFrame:
        """Breakpoint table (soc, element values and time constants)."""
        columns: dict[str, NDArray[np.float64]] = {
            "soc": self.soc_breakpoints,
            "r0_ohm": self.r0_ohm,
            "r1_ohm": self.r1_ohm,
            "c1_farad": self.c1_farad,
            "tau1_s": self.tau1_s,
        }
        if self.r2_ohm is not None:
            assert self.c2_farad is not None
            columns.update(
                {
                    "r2_ohm": self.r2_ohm,
                    "c2_farad": self.c2_farad,
                    "tau2_s": self.r2_ohm * self.c2_farad,
                }
            )
        return pd.DataFrame(columns)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary with lists (JSON-serializable)."""

        def listed(value: NDArray[np.float64] | None) -> list[float] | None:
            return None if value is None else value.tolist()

        return {
            "soc_breakpoints": self.soc_breakpoints.tolist(),
            "r0_ohm": self.r0_ohm.tolist(),
            "r1_ohm": self.r1_ohm.tolist(),
            "c1_farad": self.c1_farad.tolist(),
            "capacity_ah": self.capacity_ah,
            "r2_ohm": listed(self.r2_ohm),
            "c2_farad": listed(self.c2_farad),
            "hysteresis_v": self.hysteresis_v,
            "hysteresis_rate": self.hysteresis_rate,
            "exchange_current_a": self.exchange_current_a,
            "limiting_current_a": self.limiting_current_a,
            "diffusion_time_s": self.diffusion_time_s,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SOCDependentParameters:
        """Build from a dictionary produced by :meth:`to_dict`."""

        def array(key: str) -> NDArray[np.float64] | None:
            return None if values.get(key) is None else np.asarray(values[key])

        return cls(
            soc_breakpoints=np.asarray(values["soc_breakpoints"]),
            r0_ohm=np.asarray(values["r0_ohm"]),
            r1_ohm=np.asarray(values["r1_ohm"]),
            c1_farad=np.asarray(values["c1_farad"]),
            capacity_ah=values["capacity_ah"],
            r2_ohm=array("r2_ohm"),
            c2_farad=array("c2_farad"),
            hysteresis_v=values.get("hysteresis_v"),
            hysteresis_rate=values.get("hysteresis_rate"),
            exchange_current_a=values.get("exchange_current_a"),
            limiting_current_a=values.get("limiting_current_a"),
            diffusion_time_s=values.get("diffusion_time_s"),
        )


CircuitParameters = TheveninParameters | SOCDependentParameters
"""Either constant or SOC-dependent Thevenin parameters."""


@dataclass(frozen=True)
class OperatingLimits:
    """Allowed operating window for simulations.

    Attributes
    ----------
    voltage_min_v, voltage_max_v
        Terminal-voltage limits [V] (e.g. the manufacturer's discharge cut-off and
        charge cut-off voltages). None disables the check.
    soc_min, soc_max
        SOC limits (dimensionless, within [0, 1]).
    """

    voltage_min_v: float | None = None
    voltage_max_v: float | None = None
    soc_min: float = 0.0
    soc_max: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ParameterError("SOC limits must satisfy 0 <= soc_min < soc_max <= 1.")
        if (
            self.voltage_min_v is not None
            and self.voltage_max_v is not None
            and not self.voltage_min_v < self.voltage_max_v
        ):
            raise ParameterError("voltage_min_v must be lower than voltage_max_v.")


@dataclass(frozen=True)
class LimitEvent:
    """First sample at which a simulation left its operating window."""

    index: int
    time_s: float
    quantity: Literal["voltage", "soc"]
    bound: Literal["min", "max"]
    value: float
    limit: float

    def __str__(self) -> str:
        unit = " V" if self.quantity == "voltage" else ""
        return (
            f"{self.quantity} {self.bound} limit {self.limit:.6g}{unit} crossed at sample "
            f"{self.index} (t = {self.time_s:.6g} s, value {self.value:.6g}{unit})"
        )


@dataclass
class SimulationResult:
    """Time series produced by :meth:`TheveninModel.simulate`.

    Attributes
    ----------
    time_s, current_a
        Input profile (truncated if the simulation stopped at a limit).
    soc
        State of charge (dimensionless).
    polarization_voltage_v
        Total voltage across the RC branch(es) [V].
    ocv_v
        Open-circuit voltage [V]; NaN where SOC left the OCV curve's domain.
    terminal_voltage_v
        Predicted terminal voltage [V]; NaN where the OCV is undefined.
    parameters
        Parameters used.
    limit_event
        First limit violation, if any.
    truncated
        True if the result was cut at ``limit_event`` (``on_limit="stop"``).
    rc_voltages_v
        Voltage across each RC branch [V], shape ``(n_rc, n_samples)``.
    hysteresis_state
        Hysteresis state h in [-1, 1] (None without hysteresis); the hysteresis voltage
        is ``M * h``.
    temperature_c
        Cell temperature used to schedule temperature-dependent parameters [degC]
        (None for temperature-independent parameters).
    hysteresis_voltage_series_v
        Hysteresis voltage ``M * h`` as simulated (M may vary with temperature).
    charge_transfer_overpotential_v
        Butler-Volmer charge-transfer overpotential [V] (None without that term).
    diffusion_state
        Dimensionless diffusion state x of the concentration overpotential (None
        without that term).
    concentration_overpotential_v
        Concentration overpotential [V]; NaN where ``|x| >= 1`` (None without that
        term).
    """

    time_s: NDArray[np.float64]
    current_a: NDArray[np.float64]
    soc: NDArray[np.float64]
    polarization_voltage_v: NDArray[np.float64]
    ocv_v: NDArray[np.float64]
    terminal_voltage_v: NDArray[np.float64]
    parameters: Any
    limit_event: LimitEvent | None = None
    truncated: bool = False
    rc_voltages_v: NDArray[np.float64] | None = None
    hysteresis_state: NDArray[np.float64] | None = None
    temperature_c: NDArray[np.float64] | None = None
    hysteresis_voltage_series_v: NDArray[np.float64] | None = None
    charge_transfer_overpotential_v: NDArray[np.float64] | None = None
    diffusion_state: NDArray[np.float64] | None = None
    concentration_overpotential_v: NDArray[np.float64] | None = None

    def __len__(self) -> int:
        return self.time_s.size

    @property
    def hysteresis_voltage_v(self) -> NDArray[np.float64]:
        """Hysteresis voltage ``M * h`` [V] (zeros without hysteresis)."""
        if self.hysteresis_voltage_series_v is not None:
            return self.hysteresis_voltage_series_v
        if self.hysteresis_state is None or getattr(self.parameters, "hysteresis_v", None) is None:
            return np.zeros(self.time_s.size)
        return self.parameters.hysteresis_v * self.hysteresis_state

    def to_frame(self) -> pd.DataFrame:
        """Results as a DataFrame with unit-suffixed column names."""
        columns: dict[str, NDArray[np.float64]] = {
            "time_s": self.time_s,
            "current_a": self.current_a,
            "soc": self.soc,
            "polarization_voltage_v": self.polarization_voltage_v,
            "ocv_v": self.ocv_v,
            "terminal_voltage_v": self.terminal_voltage_v,
        }
        if self.rc_voltages_v is not None and self.rc_voltages_v.shape[0] > 1:
            for k, branch in enumerate(self.rc_voltages_v, start=1):
                columns[f"rc{k}_voltage_v"] = branch
        if self.hysteresis_state is not None:
            columns["hysteresis_state"] = self.hysteresis_state
            columns["hysteresis_voltage_v"] = self.hysteresis_voltage_v
        if self.temperature_c is not None:
            columns["temperature_c"] = self.temperature_c
        if self.charge_transfer_overpotential_v is not None:
            columns["charge_transfer_overpotential_v"] = self.charge_transfer_overpotential_v
        if self.diffusion_state is not None:
            columns["diffusion_state"] = self.diffusion_state
            columns["concentration_overpotential_v"] = self.concentration_overpotential_v  # type: ignore[assignment]
        return pd.DataFrame(columns)


def _check_interpolation(interpolation: str) -> None:
    if interpolation not in ("zoh", "linear"):
        raise ParameterError("current_interpolation must be 'zoh' or 'linear'.")


def integrate_soc_change(
    time_s: NDArray[np.float64],
    current_a: NDArray[np.float64],
    capacity_ah: float,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """SOC change relative to the first sample, ``SOC(t) - SOC(t0)``.

    Inputs are assumed validated (finite, strictly increasing time).
    """
    _check_interpolation(interpolation)
    steps = np.diff(time_s)
    if interpolation == "zoh":
        charge_as = current_a[:-1] * steps
    else:
        charge_as = 0.5 * (current_a[:-1] + current_a[1:]) * steps
    return np.concatenate(([0.0], -np.cumsum(charge_as) / (SECONDS_PER_HOUR * capacity_ah)))


def integrate_polarization(
    time_s: NDArray[np.float64],
    current_a: NDArray[np.float64],
    r1_ohm: float | NDArray[np.float64],
    c1_farad: float | NDArray[np.float64],
    initial_polarization_v: float = 0.0,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """Exact discrete-time solution of ``dVp/dt = -Vp/(R1 C1) + I/C1``.

    ``r1_ohm`` and ``c1_farad`` are scalars, or arrays with one value per sampling
    interval (length ``n - 1``) held constant over that interval. Inputs are assumed
    validated (finite, strictly increasing time).
    """
    _check_interpolation(interpolation)
    x = np.diff(time_s) / (r1_ohm * c1_farad)
    decay = np.exp(-x)
    gain = -np.expm1(-x)  # 1 - exp(-x), accurate for small x
    if interpolation == "zoh":
        forcing = r1_ohm * gain * current_a[:-1]
    else:
        # 1 - (1 - e^-x)/x; series expansion avoids cancellation for small x
        ramp = np.where(
            x > 1e-4, 1.0 - gain / np.where(x > 1e-4, x, 1.0), x / 2.0 - x**2 / 6.0 + x**3 / 24.0
        )
        forcing = r1_ohm * (gain * current_a[:-1] + ramp * (current_a[1:] - current_a[:-1]))

    return _first_order_recurrence(decay, forcing, initial_polarization_v)


def _first_order_recurrence(
    decay: NDArray[np.float64], forcing: NDArray[np.float64], initial: float
) -> NDArray[np.float64]:
    """Evaluate ``x[k+1] = decay[k] * x[k] + forcing[k]`` from ``x[0] = initial``."""
    out = np.empty(decay.size + 1)
    value = float(initial)
    out[0] = value
    for k, (a_k, u_k) in enumerate(zip(decay.tolist(), forcing.tolist(), strict=True), start=1):
        value = a_k * value + u_k
        out[k] = value
    return out


def integrate_hysteresis(
    time_s: NDArray[np.float64],
    current_a: NDArray[np.float64],
    capacity_ah: float,
    hysteresis_rate: float | NDArray[np.float64],
    initial_state: float = 0.0,
    interpolation: CurrentInterpolation = "zoh",
) -> NDArray[np.float64]:
    """Exact discrete-time solution of the one-state hysteresis model.

    ``dh/dt = -gamma * |I| / (3600 Q) * (h + sign(I))``: during discharge (I > 0) the
    state relaxes towards -1, during charge towards +1, and it is unchanged at rest.
    Over each interval, with charge throughput ``dq = |I| dt / (3600 Q)``,

    ``h[k+1] = exp(-gamma dq) h[k] - (1 - exp(-gamma dq)) sign(I)``.

    With ``interpolation="linear"`` the interval's mean current sets both throughput
    and direction (exact unless the current changes sign within the interval).
    """
    _check_interpolation(interpolation)
    if not np.isfinite(initial_state) or not -1.0 <= initial_state <= 1.0:
        raise ParameterError("initial hysteresis state must lie in [-1, 1].")
    interval_current = (
        current_a[:-1] if interpolation == "zoh" else 0.5 * (current_a[:-1] + current_a[1:])
    )
    x = (
        hysteresis_rate
        * np.abs(interval_current)
        * np.diff(time_s)
        / (SECONDS_PER_HOUR * capacity_ah)
    )
    decay = np.exp(-x)
    forcing = np.expm1(-x) * np.sign(interval_current)  # -(1 - e^-x) * sign(I)
    return _first_order_recurrence(decay, forcing, initial_state)


class TheveninModel:
    """Thevenin equivalent-circuit model with one or two RC branches and optional hysteresis.

    Parameters
    ----------
    parameters
        Circuit parameters and capacity: constant (:class:`TheveninParameters`),
        tabulated over SOC (:class:`SOCDependentParameters`), or calibrated at several
        temperatures (:class:`~celltwin.models.TemperatureDependentParameters`, which
        requires ``temperature_c`` in :meth:`simulate`).
    ocv_curve
        Open-circuit voltage as a function of SOC.
    limits
        Operating window used to flag or stop simulations. Defaults to SOC in [0, 1]
        with no voltage limits.
    current_interpolation
        ``"zoh"`` (default) or ``"linear"``; see the module documentation.

    Examples
    --------
    >>> import numpy as np
    >>> from celltwin.models import OCVCurve, TheveninModel, TheveninParameters
    >>> ocv = OCVCurve([0.0, 1.0], [3.0, 4.2], interpolation="linear")
    >>> params = TheveninParameters(r0_ohm=0.01, r1_ohm=0.01, c1_farad=2000.0, capacity_ah=3.0)
    >>> result = TheveninModel(params, ocv).simulate(
    ...     time_s=np.arange(0.0, 60.0), current_a=np.full(60, 3.0), initial_soc=1.0
    ... )
    >>> round(float(result.terminal_voltage_v[0]), 3)  # 4.2 V - 3 A * 0.01 Ohm
    4.17
    """

    def __init__(
        self,
        parameters: Any,
        ocv_curve: OCVCurve,
        limits: OperatingLimits | None = None,
        current_interpolation: CurrentInterpolation = "zoh",
    ) -> None:
        from celltwin.models.temperature import TemperatureDependentParameters

        if not isinstance(
            parameters,
            TheveninParameters | SOCDependentParameters | TemperatureDependentParameters,
        ):
            raise ParameterError(
                "parameters must be TheveninParameters, SOCDependentParameters or "
                "TemperatureDependentParameters."
            )
        if not isinstance(ocv_curve, OCVCurve):
            raise ParameterError("ocv_curve must be an OCVCurve instance.")
        _check_interpolation(current_interpolation)
        self.parameters = parameters
        self.ocv_curve = ocv_curve
        self.limits = limits if limits is not None else OperatingLimits()
        self.current_interpolation: CurrentInterpolation = current_interpolation

    def simulate(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        initial_soc: float,
        initial_polarization_v: float | ArrayLike = 0.0,
        on_limit: LimitAction = "warn",
        initial_hysteresis: float = 0.0,
        temperature_c: ArrayLike | None = None,
    ) -> SimulationResult:
        """Simulate the response to a measured or synthetic current profile.

        Parameters
        ----------
        time_s
            Strictly increasing sample times [s]; irregular spacing is supported.
        current_a
            Current [A] at each sample, positive = discharge.
        initial_soc
            SOC at ``time_s[0]`` in [0, 1].
        initial_polarization_v
            RC-branch voltage(s) at ``time_s[0]`` [V]; 0 for a fully relaxed cell. With
            two RC branches give a pair ``(Vp1, Vp2)`` (a scalar is accepted only if 0).
        on_limit
            Action when SOC or voltage leaves the operating window, or SOC leaves the
            OCV curve's domain:

            * ``"warn"`` (default): issue :class:`OperatingLimitWarning`, keep all samples.
            * ``"stop"``: truncate before the first violating sample (like a cycler
              cut-off; resolution is limited by the sampling interval).
            * ``"raise"``: raise :class:`OperatingLimitError`.
            * ``"ignore"``: keep all samples silently.

            Where SOC is outside the OCV domain, OCV and terminal voltage are NaN
            (undefined), never extrapolated.
        initial_hysteresis
            Hysteresis state at ``time_s[0]`` in [-1, 1]: -1 after a long discharge, +1
            after a long charge (e.g. a full CC-CV charge), 0 if unknown. Ignored when
            the model has no hysteresis.
        temperature_c
            Cell temperature [degC], one value per sample or a scalar. Required for
            temperature-dependent parameters, which follow it sample by sample (the
            capacity is evaluated at the first sample), and for models with a
            Butler-Volmer or concentration term. Ignored otherwise.

        Returns
        -------
        SimulationResult
        """
        if on_limit not in ("warn", "stop", "raise", "ignore"):
            raise ParameterError("on_limit must be 'warn', 'stop', 'raise' or 'ignore'.")
        time, current = validate_time_current(time_s, current_a, min_samples=1)
        if not (np.isfinite(initial_soc) and 0.0 <= initial_soc <= 1.0):
            raise ParameterError(f"initial_soc must lie in [0, 1]; got {initial_soc!r}.")
        from celltwin.models.temperature import TemperatureDependentParameters

        p = self.parameters
        temperature = None
        if isinstance(p, TemperatureDependentParameters):
            if temperature_c is None:
                raise ParameterError(
                    "temperature_c is required for temperature-dependent parameters."
                )
            temperature = np.array(
                np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape)
            )
            if not np.all(np.isfinite(temperature)):
                raise ParameterError(
                    "temperature_c contains non-finite values; CellTwin does not fill "
                    "missing temperatures."
                )
            capacity = p.capacity_at(float(temperature[0]))
        else:
            capacity = p.capacity_ah
            if p.needs_temperature:
                if temperature_c is None:
                    raise ParameterError(
                        "temperature_c is required for models with a charge-transfer "
                        "(Butler-Volmer) or concentration term."
                    )
                temperature = np.array(
                    np.broadcast_to(np.asarray(temperature_c, dtype=float), time.shape)
                )
                if not np.all(np.isfinite(temperature)):
                    raise ParameterError("temperature_c contains non-finite values.")
        initial_rc = np.atleast_1d(np.asarray(initial_polarization_v, dtype=float))
        if initial_rc.size == 1 and p.n_rc == 2:
            if initial_rc[0] != 0.0:
                raise ParameterError(
                    "With two RC branches, initial_polarization_v must be a pair (Vp1, Vp2)."
                )
            initial_rc = np.zeros(2)
        if initial_rc.size != p.n_rc or not np.all(np.isfinite(initial_rc)):
            raise ParameterError(
                f"initial_polarization_v must hold {p.n_rc} finite value(s) for this model."
            )
        if not np.isfinite(initial_hysteresis) or not -1.0 <= initial_hysteresis <= 1.0:
            raise ParameterError("initial_hysteresis must lie in [-1, 1].")

        soc = initial_soc + integrate_soc_change(
            time, current, capacity, self.current_interpolation
        )
        hysteresis_rate: Any = getattr(p, "hysteresis_rate", None)
        hysteresis_magnitude: Any = getattr(p, "hysteresis_v", None)
        exchange_current: Any = getattr(p, "exchange_current_a", None)
        limiting_current: Any = getattr(p, "limiting_current_a", None)
        diffusion_time: Any = getattr(p, "diffusion_time_s", None)
        r0: float | NDArray[np.float64]
        branches: list[tuple[float | NDArray[np.float64], float | NDArray[np.float64]]]
        if isinstance(p, TemperatureDependentParameters):
            assert temperature is not None
            at_samples = p.evaluate(soc, temperature)
            at_intervals = p.evaluate(
                0.5 * (soc[:-1] + soc[1:]),
                0.5 * (temperature[:-1] + temperature[1:]),  # type: ignore[index]
            )
            r0 = at_samples.r0_ohm
            branches = [(at_intervals.r1_ohm, at_intervals.c1_farad)]
            if at_intervals.r2_ohm is not None:
                branches.append((at_intervals.r2_ohm, at_intervals.c2_farad))  # type: ignore[arg-type]
            hysteresis_rate = at_intervals.hysteresis_rate
            hysteresis_magnitude = at_samples.hysteresis_v
            exchange_current = at_samples.exchange_current_a
            limiting_current = at_intervals.limiting_current_a
            diffusion_time = at_intervals.diffusion_time_s
        elif isinstance(p, TheveninParameters):
            r0 = p.r0_ohm
            branches = [(p.r1_ohm, p.c1_farad)]
            if p.r2_ohm is not None:
                branches.append((p.r2_ohm, p.c2_farad))  # type: ignore[arg-type]
        else:
            r0 = p.at_soc(soc).r0_ohm
            interval = p.at_soc(0.5 * (soc[:-1] + soc[1:]))
            branches = [(interval.r1_ohm, interval.c1_farad)]  # type: ignore[list-item]
            if interval.r2_ohm is not None:
                branches.append((interval.r2_ohm, interval.c2_farad))  # type: ignore[arg-type]
        rc_voltages = np.vstack(
            [
                integrate_polarization(time, current, r, c, v0, self.current_interpolation)
                for (r, c), v0 in zip(branches, initial_rc, strict=True)
            ]
        )
        polarization = rc_voltages.sum(axis=0)
        hysteresis_state = None
        hysteresis_voltage: float | NDArray[np.float64] = 0.0
        if p.has_hysteresis:
            hysteresis_state = integrate_hysteresis(
                time,
                current,
                capacity,
                hysteresis_rate,
                initial_hysteresis,
                self.current_interpolation,
            )
            hysteresis_voltage = hysteresis_magnitude * hysteresis_state
        ocv = self.ocv_curve.evaluate_or_nan(soc)
        overpotential = None
        if exchange_current is not None:
            assert temperature is not None
            overpotential = charge_transfer_overpotential(current, exchange_current, temperature)
        terminal = ocv + hysteresis_voltage - current * r0 - polarization
        if overpotential is not None:
            terminal = terminal - overpotential
        diffusion_state = concentration = None
        if limiting_current is not None:
            diffusion_state = integrate_diffusion_state(
                time, current, limiting_current, diffusion_time, 0.0, self.current_interpolation
            )
            concentration = concentration_overpotential(diffusion_state, temperature)  # type: ignore[arg-type]
            terminal = terminal - concentration

        event = self._first_limit_event(time, soc, terminal)
        truncated = False
        if event is not None:
            if on_limit == "raise":
                raise OperatingLimitError(str(event))
            if on_limit == "stop":
                if event.index == 0:
                    raise OperatingLimitError(f"Initial state violates limits: {event}")
                end = event.index
                time, current, soc = time[:end], current[:end], soc[:end]
                polarization, ocv, terminal = polarization[:end], ocv[:end], terminal[:end]
                rc_voltages = rc_voltages[:, :end]
                if hysteresis_state is not None:
                    hysteresis_state = hysteresis_state[:end]
                if np.ndim(hysteresis_voltage) > 0:
                    hysteresis_voltage = hysteresis_voltage[:end]  # type: ignore[index]
                if temperature is not None:
                    temperature = temperature[:end]
                if overpotential is not None:
                    overpotential = overpotential[:end]
                if diffusion_state is not None:
                    diffusion_state = diffusion_state[:end]
                    concentration = concentration[:end]  # type: ignore[index]
                truncated = True
            elif on_limit == "warn":
                warnings.warn(str(event), OperatingLimitWarning, stacklevel=2)

        if diffusion_state is not None and on_limit != "ignore":
            exceeded = int(np.sum(np.abs(diffusion_state) >= 1.0))
            if exceeded:
                warnings.warn(
                    f"The limiting current of the concentration overpotential was sustained "
                    f"at {exceeded} sample(s); terminal voltage is undefined (NaN) there.",
                    OperatingLimitWarning,
                    stacklevel=2,
                )
        undefined = np.isnan(ocv)
        if undefined.any() and on_limit != "ignore":
            warnings.warn(
                f"SOC left the OCV domain [{self.ocv_curve.soc_min:g}, "
                f"{self.ocv_curve.soc_max:g}] at {int(undefined.sum())} sample(s); terminal "
                "voltage is undefined (NaN) there.",
                OperatingLimitWarning,
                stacklevel=2,
            )
        return SimulationResult(
            time_s=time,
            current_a=current,
            soc=soc,
            polarization_voltage_v=polarization,
            ocv_v=ocv,
            terminal_voltage_v=terminal,
            parameters=p,
            limit_event=event,
            truncated=truncated,
            rc_voltages_v=rc_voltages,
            hysteresis_state=hysteresis_state,
            temperature_c=temperature,
            hysteresis_voltage_series_v=(
                np.asarray(hysteresis_voltage) if hysteresis_state is not None else None
            ),
            charge_transfer_overpotential_v=overpotential,
            diffusion_state=diffusion_state,
            concentration_overpotential_v=concentration,
        )

    def _first_limit_event(
        self,
        time: NDArray[np.float64],
        soc: NDArray[np.float64],
        terminal: NDArray[np.float64],
    ) -> LimitEvent | None:
        tol = 1e-12
        soc_low = max(self.limits.soc_min, self.ocv_curve.soc_min)
        soc_high = min(self.limits.soc_max, self.ocv_curve.soc_max)
        checks: list[tuple[NDArray[np.bool_], str, str, float, NDArray[np.float64]]] = [
            (soc < soc_low - tol, "soc", "min", soc_low, soc),
            (soc > soc_high + tol, "soc", "max", soc_high, soc),
        ]
        with np.errstate(invalid="ignore"):
            if self.limits.voltage_min_v is not None:
                v_min = self.limits.voltage_min_v
                checks.append((terminal < v_min, "voltage", "min", v_min, terminal))
            if self.limits.voltage_max_v is not None:
                v_max = self.limits.voltage_max_v
                checks.append((terminal > v_max, "voltage", "max", v_max, terminal))

        first: LimitEvent | None = None
        for mask, quantity, bound, limit, values in checks:
            hits = np.flatnonzero(mask)
            if hits.size and (first is None or hits[0] < first.index):
                index = int(hits[0])
                first = LimitEvent(
                    index=index,
                    time_s=float(time[index]),
                    quantity=quantity,  # type: ignore[arg-type]
                    bound=bound,  # type: ignore[arg-type]
                    value=float(values[index]),
                    limit=float(limit),
                )
        return first
