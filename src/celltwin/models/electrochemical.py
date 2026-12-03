r"""Physics-based single-particle models through `PyBaMM <https://pybamm.org>`_ (optional).

Install with ``pip install celltwin[pybamm]``. CellTwin does not reimplement these
models: it gives PyBaMM's SPM and SPMe CellTwin's conventions (positive current is
discharge, SOC from coulomb counting of a stated capacity) so that they can be compared
with the equivalent-circuit models on the same data.

A published parameter set describes **one particular cell**. To apply it to another,
this module

1. scales the electrode area to the cell's capacity,
2. sets each electrode's maximum concentration so that SOC 0 to 1 spans a
   :class:`StoichiometryWindow` (which can be fitted to a measured OCV curve), and
3. multiplies a few kinetic and transport properties by factors
   (:class:`ElectrochemicalParameters`) that can be fitted to data.

The result is an adapted model, not a measurement of the cell's physical properties.
The parameter set's voltage cut-offs are disabled, so that drive cycles which touch
them can run; a solver reason of "Minimum voltage" means the predicted voltage
collapsed to zero. An SPMe run is stopped where the electrolyte runs out of lithium
(below :data:`ELECTROLYTE_FLOOR_MOL_M3`), because PyBaMM's SPMe would otherwise
continue to negative concentrations. The full porous-electrode (DFN) model is not
offered: as set up here its solver failed at the current steps of ordinary records.

The cell is isothermal at the temperature given. Parameter sets differ in which
properties depend on temperature (in ``Chen2020`` only the exchange-current densities
do), so do not expect temperature behaviour to be right without checking.

References: V. Sulzer et al., "Python Battery Mathematical Modelling (PyBaMM)", *J.
Open Research Software* 9(1), 14, 2021, doi:10.5334/jors.309. SPMe: S. G. Marquis et
al., *J. Electrochem. Soc.* 166(15), A3693, 2019, doi:10.1149/2.0341915jes. Default
parameter set (an LG M50 21700 cell): C.-H. Chen et al., *J. Electrochem. Soc.* 167(8),
080534, 2020, doi:10.1149/1945-7111/ab9050.

PyBaMM collects usage telemetry unless told not to. When CellTwin is the first to
import it, ``PYBAMM_DISABLE_TELEMETRY`` is set to ``true`` unless you have set that
environment variable yourself.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import OperatingLimitWarning, OptionalDependencyError, ParameterError
from celltwin.models.electrical import integrate_soc_change
from celltwin.utils.arrays import validate_time_current
from celltwin.utils.units import KELVIN_OFFSET

ModelName = Literal["SPM", "SPMe"]
FARADAY = 96485.33212  # C/mol
_FORMAT = "celltwin.electrochemical"
_DOCUMENT_KEYS = {
    "current_sign_convention",
    "pybamm_version",
    "capacity_ah",
    "model",
    "parameter_set",
    "window",
    "parameters",
}
#: electrolyte concentration [mol/m3] below which an SPMe run is stopped
ELECTROLYTE_FLOOR_MOL_M3 = 1.0

_ELECTRODES = ("Negative", "Positive")


def import_pybamm() -> Any:
    """Import PyBaMM, with its telemetry off unless the environment says otherwise."""
    if sys.modules.get("pybamm") is None:
        os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    try:
        import pybamm
    except ImportError as error:
        raise OptionalDependencyError(
            "This feature needs PyBaMM. Install it with: pip install 'celltwin[pybamm]'"
        ) from error
    return pybamm


@dataclass(frozen=True)
class StoichiometryWindow:
    """Electrode lithiation at SOC 0 and SOC 1.

    ``x`` is the negative electrode (rises on charge), ``y`` the positive (falls).
    """

    x0: float
    x100: float
    y0: float
    y100: float

    def __post_init__(self) -> None:
        values = (self.x0, self.x100, self.y0, self.y100)
        if not all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
            raise ParameterError("Stoichiometries must lie in [0, 1].")
        if not (self.x0 < self.x100 and self.y100 < self.y0):
            raise ParameterError("The window needs x0 < x100 and y100 < y0.")

    def at(self, soc: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Negative and positive stoichiometry at the given SOC."""
        z = np.asarray(soc, dtype=float)
        x = self.x0 + z * (self.x100 - self.x0)
        y = self.y0 + z * (self.y100 - self.y0)
        return np.asarray(x), np.asarray(y)


@dataclass(frozen=True)
class ElectrochemicalParameters:
    """Adjustments to the parameter set; the defaults leave it unchanged.

    Attributes
    ----------
    contact_resistance_ohm
        Series resistance added to the model.
    negative_diffusivity_scale, positive_diffusivity_scale
        Factors on the particle diffusivities.
    negative_exchange_current_scale, positive_exchange_current_scale
        Factors on the exchange-current densities.
    electrolyte_diffusivity_scale
        Factor on the electrolyte diffusivity (no effect in the SPM).
    """

    contact_resistance_ohm: float = 0.0
    negative_diffusivity_scale: float = 1.0
    positive_diffusivity_scale: float = 1.0
    negative_exchange_current_scale: float = 1.0
    positive_exchange_current_scale: float = 1.0
    electrolyte_diffusivity_scale: float = 1.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            low_ok = value >= 0.0 if f.name == "contact_resistance_ohm" else value > 0.0
            if not (np.isfinite(value) and low_ok):
                raise ParameterError(f"{f.name} is out of range: {value!r}.")

    def with_values(self, **changes: float) -> ElectrochemicalParameters:
        """Copy with some values replaced."""
        return replace(self, **changes)


@dataclass
class ElectrochemicalResult:
    """Simulated voltage at the requested times.

    Attributes
    ----------
    time_s, current_a
        The samples as given.
    terminal_voltage_v
        NaN from the point where the solver stopped, if it did.
    soc
        Coulomb-counted from the initial SOC with the model's capacity.
    completed
        False if the solver stopped early (a particle surface or the electrolyte ran
        empty).
    termination
        The solver's reason.
    """

    time_s: NDArray[np.float64]
    current_a: NDArray[np.float64]
    terminal_voltage_v: NDArray[np.float64]
    soc: NDArray[np.float64]
    completed: bool
    termination: str

    def to_frame(self) -> pd.DataFrame:
        """Time, current, voltage and SOC."""
        return pd.DataFrame(
            {
                "time_s": self.time_s,
                "current_a": self.current_a,
                "terminal_voltage_v": self.terminal_voltage_v,
                "soc": self.soc,
            }
        )


def average_current(
    time_s: NDArray[np.float64], current_a: NDArray[np.float64], step_s: float | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Piecewise-constant current: interval edges and one current per interval.

    The input is held from each sample to the next (zero-order hold). With ``step_s``,
    it is replaced by its mean over intervals of that length, which conserves charge at
    every edge. Neighbouring intervals with identical current are merged.
    """
    if step_s is None:
        edges = time_s
        current = current_a[:-1]
    else:
        if not (np.isfinite(step_s) and step_s > 0.0):
            raise ParameterError("current_step_s must be positive.")
        count = max(1, int(np.ceil((time_s[-1] - time_s[0]) / step_s - 1e-9)))
        edges = time_s[0] + step_s * np.arange(count + 1, dtype=float)
        edges[-1] = time_s[-1]
        charge = np.concatenate(([0.0], np.cumsum(current_a[:-1] * np.diff(time_s))))
        current = np.diff(np.interp(edges, time_s, charge)) / np.diff(edges)
        # a mean over samples of one value is that value, whatever rounding says
        first = np.searchsorted(time_s, edges[:-1], side="right") - 1
        last = np.searchsorted(time_s, edges[1:], side="left") - 1
        changes = np.concatenate(([0], np.cumsum(np.diff(current_a) != 0.0)))
        constant = changes[first] == changes[last]
        current = np.where(constant, current_a[first], current)
    keep = np.concatenate(([True], np.diff(current) != 0.0))
    return np.append(edges[:-1][keep], edges[-1]), current[keep]


class ElectrochemicalModel:
    """A PyBaMM full-cell model adapted to one cell.

    Parameters
    ----------
    capacity_ah
        Charge between SOC 0 and SOC 1 for this cell.
    model
        ``"SPM"`` or ``"SPMe"`` (default).
    parameter_set
        Name of a PyBaMM full-cell parameter set with single-phase electrodes.
    window
        Electrode stoichiometries at SOC 0 and 1. By default those the parameter set
        has between its own voltage limits, which will generally **not** match another
        cell's OCV; see :func:`~celltwin.fit_stoichiometry_window`.
    parameters
        Adjustments to the set.
    """

    def __init__(
        self,
        capacity_ah: float,
        *,
        model: ModelName = "SPMe",
        parameter_set: str = "Chen2020",
        window: StoichiometryWindow | None = None,
        parameters: ElectrochemicalParameters | None = None,
    ) -> None:
        if not (np.isfinite(capacity_ah) and capacity_ah > 0.0):
            raise ParameterError("capacity_ah must be positive.")
        if model not in ("SPM", "SPMe"):
            raise ParameterError("model must be 'SPM' or 'SPMe'.")
        self.capacity_ah = float(capacity_ah)
        self.model = model
        self.parameter_set = parameter_set
        self.parameters = parameters or ElectrochemicalParameters()
        base = self._base_values()
        needed = [f"Maximum concentration in {e.lower()} electrode [mol.m-3]" for e in _ELECTRODES]
        needed += [f"{e} electrode OCP [V]" for e in _ELECTRODES]
        needed += ["Nominal cell capacity [A.h]", "Electrode width [m]"]
        missing = [key for key in needed if key not in base.keys()]  # noqa: SIM118
        if missing:
            raise ParameterError(
                f"Parameter set {parameter_set!r} is not a supported full-cell set; it lacks "
                f"{missing}."
            )
        if window is None:
            pybamm = import_pybamm()
            solver = pybamm.lithium_ion.ElectrodeSOHSolver(base)
            x0, x100, y100, y0 = (float(v) for v in solver.get_min_max_stoichiometries())
            window = StoichiometryWindow(x0=x0, x100=x100, y0=y0, y100=y100)
        self.window = window

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save the adapted model's settings as versioned JSON.

        The parameter set is stored **by name**: its values come from the installed
        PyBaMM, whose version is recorded, so another version may predict differently.
        """
        from celltwin.core.persistence import save_document  # core imports the models

        body = {
            "current_sign_convention": "discharge_positive",
            "pybamm_version": str(import_pybamm().__version__),
            "capacity_ah": self.capacity_ah,
            "model": self.model,
            "parameter_set": self.parameter_set,
            "window": asdict(self.window),
            "parameters": asdict(self.parameters),
        }
        return save_document(_FORMAT, body, _restore, path, overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> ElectrochemicalModel:
        """Read a model written by :meth:`save` (needs PyBaMM)."""
        from celltwin.core.persistence import load_document

        return load_document(_FORMAT, _DOCUMENT_KEYS, _restore, path)

    def _base_values(self) -> Any:
        pybamm = import_pybamm()
        try:
            return pybamm.ParameterValues(self.parameter_set)
        except (KeyError, ValueError) as error:
            raise ParameterError(f"Unknown parameter set {self.parameter_set!r}.") from error

    def electrode_potentials(
        self, x: ArrayLike, y: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Open-circuit potentials [V] of the negative and positive electrodes."""
        pybamm = import_pybamm()
        values = self._base_values()
        result = []
        for electrode, sto in zip(_ELECTRODES, (x, y), strict=True):
            points = np.atleast_1d(np.asarray(sto, dtype=float))
            expression = values[f"{electrode} electrode OCP [V]"](pybamm.Array(points))
            result.append(np.ravel(values.process_symbol(expression).evaluate()).astype(float))
        return result[0], result[1]

    def ocv(self, soc: ArrayLike) -> NDArray[np.float64]:
        """Open-circuit voltage [V] of the adapted cell."""
        negative, positive = self.electrode_potentials(*self.window.at(soc))
        return np.asarray(positive - negative).reshape(np.shape(soc))

    def simulate(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        initial_soc: float,
        *,
        temperature_c: float = 25.0,
        current_step_s: float | None = None,
    ) -> ElectrochemicalResult:
        """Voltage response from a relaxed state.

        Parameters
        ----------
        time_s, current_a
            Samples; current (positive on discharge) is held until the next sample.
        initial_soc
            SOC at the first sample; concentrations start uniform.
        temperature_c
            The isothermal cell temperature.
        current_step_s
            Replace the current by its mean over steps of this length before solving
            (see :func:`average_current`). Voltage is still returned at every sample.
            Use it for densely sampled records: solve time grows with the number of
            current changes.
        """
        run = self.prepare(
            time_s,
            current_a,
            initial_soc,
            temperature_c=temperature_c,
            current_step_s=current_step_s,
        )
        result = run(self.parameters)
        if not result.completed:
            warnings.warn(
                f"The solver stopped early ({result.termination}); later voltages are NaN.",
                OperatingLimitWarning,
                stacklevel=2,
            )
        return result

    def prepare(
        self,
        time_s: ArrayLike,
        current_a: ArrayLike,
        initial_soc: float,
        *,
        temperature_c: float = 25.0,
        current_step_s: float | None = None,
    ) -> Callable[[ElectrochemicalParameters], ElectrochemicalResult]:
        """Build the solver once for a record; call the result with trial parameters."""
        pybamm = import_pybamm()
        time, current = validate_time_current(time_s, current_a, min_samples=2)
        if not 0.0 <= initial_soc <= 1.0:
            raise ParameterError("initial_soc must lie in [0, 1].")
        if not (np.isfinite(temperature_c) and temperature_c > -KELVIN_OFFSET):
            raise ParameterError("temperature_c must be above 0 K.")
        soc = initial_soc + integrate_soc_change(time, current, self.capacity_ah)

        edges, steps = average_current(time, current, current_step_s)
        values = self._base_values()
        # piecewise-constant current for the solver: each step ends just before the next
        # the final sample's own current applies at the final instant
        starts, ends = edges[:-1], edges[1:]
        gap = np.minimum(1e-6, 0.5 * (ends - starts))
        knots = np.column_stack((starts, ends - gap)).ravel() - time[0]
        levels = np.repeat(steps, 2)
        knots = np.append(knots, time[-1] - time[0])
        levels = np.append(levels, current[-1])
        values["Current function [A]"] = pybamm.Interpolant(knots, levels, pybamm.t)
        self._adapt(values, initial_soc, temperature_c)

        physics = getattr(pybamm.lithium_ion, self.model)({"contact resistance": "true"})
        if self.model == "SPMe":
            # the SPMe has no such limit itself: it integrates on to negative
            # concentrations and returns meaningless voltages
            concentration = physics.variables["Electrolyte concentration [mol.m-3]"]
            physics.events.append(
                pybamm.Event(
                    "Electrolyte depleted", pybamm.min(concentration) - ELECTROLYTE_FLOOR_MOL_M3
                )
            )
        simulation = pybamm.Simulation(
            physics,
            parameter_values=values,
            solver=pybamm.IDAKLUSolver(
                rtol=1e-6,
                atol=1e-8,
                output_variables=["Terminal voltage [V]"],
                on_failure="ignore",
            ),
        )
        relative = time - time[0]

        def run(parameters: ElectrochemicalParameters) -> ElectrochemicalResult:
            voltage = np.full(time.shape, np.nan)
            try:
                solution = simulation.solve(knots, t_interp=relative, inputs=asdict(parameters))
            except pybamm.SolverError as error:
                completed, termination = False, str(error)
            else:
                solved_t = np.asarray(solution.t)
                termination = str(solution.termination)
                completed = termination == "final time"
                reached = relative <= solved_t[-1] + 1e-9
                voltage[reached] = np.interp(
                    relative[reached], solved_t, solution["Terminal voltage [V]"].data
                )
            return ElectrochemicalResult(
                time.copy(), current.copy(), voltage, soc.copy(), completed, termination
            )

        return run

    def _adapt(self, values: Any, initial_soc: float, temperature_c: float) -> None:
        """Scale the set to this cell and expose the adjustable values as inputs."""
        pybamm = import_pybamm()
        area_factor = self.capacity_ah / float(values["Nominal cell capacity [A.h]"])
        values["Electrode width [m]"] = values["Electrode width [m]"] * area_factor
        values["Nominal cell capacity [A.h]"] = self.capacity_ah
        area = values["Electrode width [m]"] * values["Electrode height [m]"]
        window = self.window
        x, y = window.at(initial_soc)
        spans = (window.x100 - window.x0, window.y0 - window.y100)
        for electrode, span, sto in zip(_ELECTRODES, spans, (x, y), strict=True):
            lower = electrode.lower()
            volume = (
                values[f"{electrode} electrode active material volume fraction"]
                * values[f"{electrode} electrode thickness [m]"]
                * area
            )
            maximum = self.capacity_ah * 3600.0 / (span * FARADAY * volume)
            values[f"Maximum concentration in {lower} electrode [mol.m-3]"] = maximum
            values[f"Initial concentration in {lower} electrode [mol.m-3]"] = float(sto) * maximum
        kelvin = temperature_c + KELVIN_OFFSET
        values["Ambient temperature [K]"] = kelvin
        values["Initial temperature [K]"] = kelvin
        # the solver's own voltage events would end drive cycles that touch the limits
        values["Lower voltage cut-off [V]"] = 0.0
        values["Upper voltage cut-off [V]"] = 10.0

        values.update(
            {"Contact resistance [Ohm]": pybamm.InputParameter("contact_resistance_ohm")},
            check_already_exists=False,
        )
        scaled = {
            "Negative particle diffusivity [m2.s-1]": "negative_diffusivity_scale",
            "Positive particle diffusivity [m2.s-1]": "positive_diffusivity_scale",
            "Negative electrode exchange-current density [A.m-2]": (
                "negative_exchange_current_scale"
            ),
            "Positive electrode exchange-current density [A.m-2]": (
                "positive_exchange_current_scale"
            ),
            "Electrolyte diffusivity [m2.s-1]": "electrolyte_diffusivity_scale",
        }
        for key, name in scaled.items():
            values[key] = _scaled(values[key], pybamm.InputParameter(name))


def _restore(body: dict[str, Any]) -> ElectrochemicalModel:
    if body["current_sign_convention"] != "discharge_positive":
        raise ParameterError("Saved models must use discharge_positive current.")
    for name in ("pybamm_version", "model", "parameter_set"):
        if not isinstance(body[name], str):
            raise ParameterError(f"{name} must be a string.")
    numbers = [body["capacity_ah"]]
    for name, cls in (("window", StoichiometryWindow), ("parameters", ElectrochemicalParameters)):
        values = body[name]
        if not isinstance(values, dict) or set(values) != {f.name for f in fields(cls)}:
            raise ParameterError(f"{name} has missing or unknown fields.")
        numbers += values.values()
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in numbers):
        raise ParameterError("Model values must be numbers.")
    return ElectrochemicalModel(
        body["capacity_ah"],
        model=body["model"],
        parameter_set=body["parameter_set"],
        window=StoichiometryWindow(**body["window"]),
        parameters=ElectrochemicalParameters(**body["parameters"]),
    )


def _scaled(value: Any, factor: Any) -> Any:
    """``factor * value`` for a constant or a function of the state."""
    if callable(value):

        def product(*args: Any) -> Any:
            return factor * value(*args)

        return product
    return factor * value
