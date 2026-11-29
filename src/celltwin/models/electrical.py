r"""First-order Thevenin (1RC) equivalent-circuit model of a lithium-ion cell.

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

Physical assumptions
--------------------
* Isothermal: parameters do not depend on temperature.
* Parameters are constant (:class:`TheveninParameters`) or depend on SOC only
  (:class:`SOCDependentParameters`); no dependence on current magnitude or direction,
  or age.
* Linear RC dynamics: a single time constant represents charge-transfer and
  double-layer effects; slow diffusion is only approximated.
* No hysteresis: the same OCV curve applies to charge and discharge.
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

PARAMETER_ATTRIBUTES: dict[str, str] = {"R0": "r0_ohm", "R1": "r1_ohm", "C1": "c1_farad"}
"""Map from conventional symbols to :class:`TheveninParameters` attribute names."""

PARAMETER_UNITS: dict[str, str] = {"R0": "Ohm", "R1": "Ohm", "C1": "F", "SOC0": "-"}


class CircuitValues(NamedTuple):
    """Circuit element values evaluated at one or more SOC values."""

    r0_ohm: NDArray[np.float64]
    r1_ohm: NDArray[np.float64]
    c1_farad: NDArray[np.float64]


@dataclass(frozen=True)
class TheveninParameters:
    """Parameters of the first-order Thevenin model.

    Attributes
    ----------
    r0_ohm
        Ohmic (series) resistance R0 [Ohm]: electronic and ionic resistance of current
        collectors, electrodes, electrolyte and contacts; produces the instantaneous
        voltage step when current changes.
    r1_ohm
        Polarization resistance R1 [Ohm]: lumped charge-transfer and short-time
        mass-transport resistance; sets the quasi-steady overpotential ``I * R1``.
    c1_farad
        Polarization capacitance C1 [F]: lumped double-layer and short-time diffusion
        dynamics; together with R1 sets the relaxation time constant ``tau1 = R1 * C1``.
    capacity_ah
        Usable capacity Q [Ah] relating charge throughput to SOC.
    """

    r0_ohm: float
    r1_ohm: float
    c1_farad: float
    capacity_ah: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ParameterError(f"{field.name} must be a number; got {value!r}.") from exc
            if not np.isfinite(value) or value <= 0.0:
                raise ParameterError(f"{field.name} must be positive and finite; got {value!r}.")
            object.__setattr__(self, field.name, value)

    @property
    def tau1_s(self) -> float:
        """RC time constant ``tau1 = R1 * C1`` [s]."""
        return self.r1_ohm * self.c1_farad

    def to_dict(self) -> dict[str, float]:
        """Parameters as a plain dictionary (attribute names as keys)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, float]) -> TheveninParameters:
        """Build from a dictionary produced by :meth:`to_dict`."""
        return cls(**{field.name: values[field.name] for field in fields(cls)})

    def with_values(self, **changes: float) -> TheveninParameters:
        """Return a copy with some attributes replaced (validation re-applied)."""
        return replace(self, **changes)

    def get(self, symbol: str) -> float:
        """Return a parameter by its symbol (``"R0"``, ``"R1"`` or ``"C1"``)."""
        try:
            return float(getattr(self, PARAMETER_ATTRIBUTES[symbol]))
        except KeyError:
            raise ParameterError(
                f"Unknown parameter {symbol!r}; expected one of {list(PARAMETER_ATTRIBUTES)}."
            ) from None

    def at_soc(self, soc: ArrayLike) -> CircuitValues:
        """Element values at the given SOC (constant, broadcast to the shape of ``soc``)."""
        shape = np.shape(soc)
        return CircuitValues(
            np.full(shape, self.r0_ohm), np.full(shape, self.r1_ohm), np.full(shape, self.c1_farad)
        )


def _readonly(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.array(values, dtype=float)
    if array.ndim != 1:
        raise ParameterError(f"{name} must be one-dimensional.")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class SOCDependentParameters:
    """Thevenin parameters tabulated over state of charge.

    R0, R1 and C1 are given at common SOC breakpoints and interpolated linearly in
    between. Outside the breakpoint range the end values are held constant; choose
    breakpoints that span the SOC range of interest.

    Attributes
    ----------
    soc_breakpoints
        Strictly increasing SOC values in [0, 1] (at least two).
    r0_ohm, r1_ohm, c1_farad
        Values at each breakpoint [Ohm, Ohm, F]; positive and finite. See
        :class:`TheveninParameters` for their physical meaning.
    capacity_ah
        Usable capacity Q [Ah].
    """

    soc_breakpoints: NDArray[np.float64]
    r0_ohm: NDArray[np.float64]
    r1_ohm: NDArray[np.float64]
    c1_farad: NDArray[np.float64]
    capacity_ah: float

    def __post_init__(self) -> None:
        soc = _readonly(self.soc_breakpoints, "soc_breakpoints")
        if soc.size < 2:
            raise ParameterError("At least two SOC breakpoints are required.")
        if not np.all(np.isfinite(soc)) or soc.min() < 0.0 or soc.max() > 1.0:
            raise ParameterError("SOC breakpoints must be finite and lie in [0, 1].")
        if np.any(np.diff(soc) <= 0.0):
            raise ParameterError("SOC breakpoints must be strictly increasing.")
        object.__setattr__(self, "soc_breakpoints", soc)
        for name in ("r0_ohm", "r1_ohm", "c1_farad"):
            values = _readonly(getattr(self, name), name)
            if values.shape != soc.shape:
                raise ParameterError(
                    f"{name} has {values.size} values for {soc.size} SOC breakpoints."
                )
            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
                raise ParameterError(f"{name} values must be positive and finite.")
            object.__setattr__(self, name, values)
        capacity = float(self.capacity_ah)
        if not np.isfinite(capacity) or capacity <= 0.0:
            raise ParameterError("capacity_ah must be positive and finite.")
        object.__setattr__(self, "capacity_ah", capacity)

    @classmethod
    def from_constant(
        cls, parameters: TheveninParameters, soc_breakpoints: ArrayLike
    ) -> SOCDependentParameters:
        """Table with the same constant values at every breakpoint."""
        soc = np.asarray(soc_breakpoints, dtype=float)
        return cls(
            soc_breakpoints=soc,
            r0_ohm=np.full(soc.shape, parameters.r0_ohm),
            r1_ohm=np.full(soc.shape, parameters.r1_ohm),
            c1_farad=np.full(soc.shape, parameters.c1_farad),
            capacity_ah=parameters.capacity_ah,
        )

    def resampled(self, soc_breakpoints: ArrayLike) -> SOCDependentParameters:
        """Table interpolated onto new breakpoints."""
        soc = np.asarray(soc_breakpoints, dtype=float)
        values = self.at_soc(soc)
        return SOCDependentParameters(soc, *values, capacity_ah=self.capacity_ah)

    @property
    def tau1_s(self) -> NDArray[np.float64]:
        """RC time constant ``R1 * C1`` at each breakpoint [s]."""
        return self.r1_ohm * self.c1_farad

    def at_soc(self, soc: ArrayLike) -> CircuitValues:
        """Element values at the given SOC (linear interpolation, end values held)."""
        s = np.asarray(soc, dtype=float)
        return CircuitValues(
            np.interp(s, self.soc_breakpoints, self.r0_ohm),
            np.interp(s, self.soc_breakpoints, self.r1_ohm),
            np.interp(s, self.soc_breakpoints, self.c1_farad),
        )

    def get(self, symbol: str) -> NDArray[np.float64]:
        """Breakpoint values of ``"R0"``, ``"R1"`` or ``"C1"``."""
        try:
            return np.array(getattr(self, PARAMETER_ATTRIBUTES[symbol]))
        except KeyError:
            raise ParameterError(
                f"Unknown parameter {symbol!r}; expected one of {list(PARAMETER_ATTRIBUTES)}."
            ) from None

    def with_values(self, **changes: ArrayLike) -> SOCDependentParameters:
        """Return a copy with some attributes replaced (validation re-applied)."""
        return replace(self, **changes)

    def table(self) -> pd.DataFrame:
        """Breakpoint table with columns soc, r0_ohm, r1_ohm, c1_farad, tau1_s."""
        return pd.DataFrame(
            {
                "soc": self.soc_breakpoints,
                "r0_ohm": self.r0_ohm,
                "r1_ohm": self.r1_ohm,
                "c1_farad": self.c1_farad,
                "tau1_s": self.tau1_s,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary with lists (JSON-serializable)."""
        return {
            "soc_breakpoints": self.soc_breakpoints.tolist(),
            "r0_ohm": self.r0_ohm.tolist(),
            "r1_ohm": self.r1_ohm.tolist(),
            "c1_farad": self.c1_farad.tolist(),
            "capacity_ah": self.capacity_ah,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SOCDependentParameters:
        """Build from a dictionary produced by :meth:`to_dict`."""
        return cls(
            soc_breakpoints=np.asarray(values["soc_breakpoints"]),
            r0_ohm=np.asarray(values["r0_ohm"]),
            r1_ohm=np.asarray(values["r1_ohm"]),
            c1_farad=np.asarray(values["c1_farad"]),
            capacity_ah=values["capacity_ah"],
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
        Voltage across the RC branch [V].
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
    """

    time_s: NDArray[np.float64]
    current_a: NDArray[np.float64]
    soc: NDArray[np.float64]
    polarization_voltage_v: NDArray[np.float64]
    ocv_v: NDArray[np.float64]
    terminal_voltage_v: NDArray[np.float64]
    parameters: CircuitParameters
    limit_event: LimitEvent | None = None
    truncated: bool = False

    def __len__(self) -> int:
        return self.time_s.size

    def to_frame(self) -> pd.DataFrame:
        """Results as a DataFrame with unit-suffixed column names."""
        return pd.DataFrame(
            {
                "time_s": self.time_s,
                "current_a": self.current_a,
                "soc": self.soc,
                "polarization_voltage_v": self.polarization_voltage_v,
                "ocv_v": self.ocv_v,
                "terminal_voltage_v": self.terminal_voltage_v,
            }
        )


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

    polarization = np.empty(time_s.size)
    value = float(initial_polarization_v)
    polarization[0] = value
    for k, (a_k, u_k) in enumerate(zip(decay.tolist(), forcing.tolist(), strict=True), start=1):
        value = a_k * value + u_k
        polarization[k] = value
    return polarization


class TheveninModel:
    """First-order Thevenin equivalent-circuit model.

    Parameters
    ----------
    parameters
        Circuit parameters and capacity: constant (:class:`TheveninParameters`) or
        tabulated over SOC (:class:`SOCDependentParameters`).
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
        parameters: CircuitParameters,
        ocv_curve: OCVCurve,
        limits: OperatingLimits | None = None,
        current_interpolation: CurrentInterpolation = "zoh",
    ) -> None:
        if not isinstance(parameters, TheveninParameters | SOCDependentParameters):
            raise ParameterError(
                "parameters must be TheveninParameters or SOCDependentParameters."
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
        initial_polarization_v: float = 0.0,
        on_limit: LimitAction = "warn",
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
            RC-branch voltage at ``time_s[0]`` [V]; 0 for a fully relaxed cell.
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

        Returns
        -------
        SimulationResult
        """
        if on_limit not in ("warn", "stop", "raise", "ignore"):
            raise ParameterError("on_limit must be 'warn', 'stop', 'raise' or 'ignore'.")
        time, current = validate_time_current(time_s, current_a, min_samples=1)
        if not (np.isfinite(initial_soc) and 0.0 <= initial_soc <= 1.0):
            raise ParameterError(f"initial_soc must lie in [0, 1]; got {initial_soc!r}.")
        if not np.isfinite(initial_polarization_v):
            raise ParameterError("initial_polarization_v must be finite.")

        p = self.parameters
        soc = initial_soc + integrate_soc_change(
            time, current, p.capacity_ah, self.current_interpolation
        )
        if isinstance(p, TheveninParameters):
            r0: float | NDArray[np.float64] = p.r0_ohm
            r1: float | NDArray[np.float64] = p.r1_ohm
            c1: float | NDArray[np.float64] = p.c1_farad
        else:
            r0 = p.at_soc(soc).r0_ohm
            interval = p.at_soc(0.5 * (soc[:-1] + soc[1:]))
            r1, c1 = interval.r1_ohm, interval.c1_farad
        polarization = integrate_polarization(
            time, current, r1, c1, initial_polarization_v, self.current_interpolation
        )
        ocv = self.ocv_curve.evaluate_or_nan(soc)
        terminal = ocv - current * r0 - polarization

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
                truncated = True
            elif on_limit == "warn":
                warnings.warn(str(event), OperatingLimitWarning, stacklevel=2)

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
