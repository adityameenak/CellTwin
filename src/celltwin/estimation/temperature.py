r"""Arrhenius analysis of parameters calibrated at several temperatures.

For thermally activated processes, such as charge transfer or ionic conduction in the
electrolyte, resistances follow

.. math::

    p(T) = p_\mathrm{ref}\,\exp\!\left[\frac{E_a}{R}\left(\frac{1}{T} -
    \frac{1}{T_\mathrm{ref}}\right)\right]

so :math:`\ln p` is linear in :math:`1/T`. :func:`fit_arrhenius` estimates
:math:`p_\mathrm{ref}` and the apparent activation energy :math:`E_a` by linear least
squares on :math:`\ln p`, and reports :math:`R^2` and residuals so that departures from
Arrhenius behaviour are visible.

A positive :math:`E_a` means the parameter decreases with temperature, as expected for
resistances. Parameters that increase with temperature (often capacitances) give a
negative apparent :math:`E_a`. For parameters without an Arrhenius mechanism (e.g. a
lumped capacitance or a hysteresis magnitude), :math:`E_a` is only an empirical
temperature coefficient.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from celltwin.exceptions import IdentifiabilityWarning, ParameterError
from celltwin.models.temperature import GAS_CONSTANT
from celltwin.utils.units import KELVIN_OFFSET


@dataclass(frozen=True)
class ArrheniusFit:
    """Arrhenius law fitted to a parameter at several temperatures.

    Attributes
    ----------
    reference_value
        Fitted value at the reference temperature (same unit as the input values).
    activation_energy_j_per_mol
        Apparent activation energy :math:`E_a` [J/mol].
    reference_temperature_c
        Reference temperature [degC].
    r_squared
        Coefficient of determination of the fit in ln-space.
    temperatures_c, values
        Data used.
    """

    reference_value: float
    activation_energy_j_per_mol: float
    reference_temperature_c: float
    r_squared: float
    temperatures_c: NDArray[np.float64]
    values: NDArray[np.float64]

    @property
    def activation_energy_kj_per_mol(self) -> float:
        """Apparent activation energy [kJ/mol]."""
        return self.activation_energy_j_per_mol / 1000.0

    def predict(self, temperature_c: ArrayLike) -> NDArray[np.float64]:
        """Arrhenius-law value at the given temperature(s)."""
        inverse = 1.0 / (np.asarray(temperature_c, dtype=float) + KELVIN_OFFSET)
        reference = 1.0 / (self.reference_temperature_c + KELVIN_OFFSET)
        return self.reference_value * np.exp(
            self.activation_energy_j_per_mol / GAS_CONSTANT * (inverse - reference)
        )

    @property
    def relative_residuals(self) -> NDArray[np.float64]:
        """``values / predicted - 1`` at the data temperatures."""
        return self.values / self.predict(self.temperatures_c) - 1.0


LIMITING_CURRENT_PENALTY_V = 1.0
"""Residual [V] assigned in the global fit where the concentration model is undefined."""


def fit_arrhenius(
    temperatures_c: ArrayLike, values: ArrayLike, reference_temperature_c: float = 25.0
) -> ArrheniusFit:
    """Fit an Arrhenius law to positive values measured at several temperatures.

    Parameters
    ----------
    temperatures_c
        Temperatures [degC] (at least two distinct values).
    values
        Positive parameter values at those temperatures.
    reference_temperature_c
        Temperature at which ``reference_value`` is reported [degC].

    Returns
    -------
    ArrheniusFit
    """
    temperature = np.asarray(temperatures_c, dtype=float)
    value = np.asarray(values, dtype=float)
    if temperature.shape != value.shape or temperature.ndim != 1:
        raise ParameterError("temperatures_c and values must be 1-D arrays of equal length.")
    if np.unique(temperature).size < 2:
        raise ParameterError("At least two distinct temperatures are required.")
    if not (np.all(np.isfinite(value)) and np.all(value > 0)):
        raise ParameterError("Arrhenius fitting requires positive, finite values.")
    x = 1.0 / (temperature + KELVIN_OFFSET) - 1.0 / (reference_temperature_c + KELVIN_OFFSET)
    y = np.log(value)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    total = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum((y - fitted) ** 2)) / total if total > 0 else 1.0
    return ArrheniusFit(
        reference_value=float(np.exp(intercept)),
        activation_energy_j_per_mol=float(slope * GAS_CONSTANT),
        reference_temperature_c=float(reference_temperature_c),
        r_squared=r_squared,
        temperatures_c=temperature,
        values=value,
    )


# ---------------------------------------------------------------------- global fit
@dataclass(frozen=True)
class CalibrationRecord:
    """One calibration test for :func:`fit_thevenin_arrhenius`.

    Attributes
    ----------
    data
        Test record with a complete ``temperature_c`` column (cell temperature).
    ocv_curve
        OCV curve valid at the test's temperature (e.g. its C/20 pseudo-OCV).
    capacity_ah
        Capacity at the test's temperature [Ah] (defines the SOC scale with the OCV).
    initial_soc, initial_hysteresis
        State at the first sample.
    label
        Name used in reports (e.g. ``"-20 degC HPPC"``).
    """

    data: Any
    ocv_curve: Any
    capacity_ah: float
    initial_soc: float = 1.0
    initial_hysteresis: float = 0.0
    label: str = ""


@dataclass
class ArrheniusModelFit:
    """Outcome of :func:`fit_thevenin_arrhenius`.

    Attributes
    ----------
    parameters
        :class:`~celltwin.models.TemperatureDependentParameters` sampled from the
        fitted Arrhenius laws on a temperature grid (exact between grid points).
    reference_temperature_c
        Temperature at which reference values are reported [degC].
    reference_parameters
        Parameter set at the reference temperature (capacity from the grid).
    activation_energies_kj_per_mol
        Apparent activation energy per symbol [kJ/mol] (0 for symbols held constant
        in temperature).
    estimates, diagnostics
        Per-parameter estimates and identifiability diagnostics (activation energies
        are named ``"EA_<symbol>"``).
    record_metrics
        Calibration error metrics per record label.
    success, message, n_function_evaluations
        Optimizer information.
    """

    parameters: Any
    reference_temperature_c: float
    reference_parameters: Any
    activation_energies_kj_per_mol: dict[str, float]
    estimates: dict[str, Any]
    diagnostics: Any
    record_metrics: dict[str, Any]
    success: bool
    message: str
    n_function_evaluations: int

    def summary(self) -> str:
        """Formatted report of reference values, activation energies and fit quality."""
        lines = [
            f"Global Arrhenius fit over {len(self.record_metrics)} records, reference "
            f"{self.reference_temperature_c:g} degC; converged: {self.success} ({self.message})",
            f"  {'parameter':<16}{'estimate':>14}{'std. error':>13}",
        ]
        for est in self.estimates.values():
            lines.append(
                f"  {est.name + ' [' + est.unit + ']':<16}{est.value:>14.6g}"
                f"{est.standard_error:>13.3g}" + ("  AT BOUND" if est.at_bound else "")
            )
        lines.append("  calibration residuals per record:")
        lines += [f"    {label}: {metrics}" for label, metrics in self.record_metrics.items()]
        if self.diagnostics.warnings:
            lines.append("  identifiability warnings:")
            lines += [f"    - {text}" for text in self.diagnostics.warnings]
        return "\n".join(lines)


def fit_thevenin_arrhenius(
    records: Sequence[CalibrationRecord],
    *,
    parameters: Sequence[str] = ("R0", "R1", "C1", "M", "GAMMA"),
    soc_breakpoints: ArrayLike | None = None,
    constant_in_temperature: Sequence[str] = (),
    reference_temperature_c: float | None = None,
    initial_guess: Any = None,
    activation_energy_bounds_kj_per_mol: tuple[float, float] = (-100.0, 150.0),
    temperature_grid_c: ArrayLike | None = None,
    capacity_points: Mapping[float, float] | None = None,
    current_interpolation: str = "zoh",
    max_nfev: int | None = None,
    tolerance: float = 1e-8,
) -> ArrheniusModelFit:
    r"""Fit Arrhenius temperature laws to several calibration tests jointly.

    Every parameter follows :math:`p(T) = p_\mathrm{ref}\exp[E_a/R\,(1/T - 1/T_\mathrm{ref})]`
    and is evaluated at the measured cell temperature of each sample, so self-heating
    within a test is accounted for. With ``soc_breakpoints``, R0 is an SOC table at the
    reference temperature scaled by one shared Arrhenius factor (separable form).
    Each record uses its own OCV curve and capacity; the estimated quantities are the
    reference values and activation energies, by bounded least squares (log space for
    reference values) on all records' voltage residuals together.

    Parameters
    ----------
    records
        Calibration tests, typically one pulse test per temperature.
    parameters
        Model structure: symbols among ``("R0", "R1", "C1", "R2", "C2", "M", "GAMMA",
        "I0", "ILIM", "TAUD")``; ``R0``, ``R1`` and ``C1`` are required, R2/C2, M/GAMMA
        and ILIM/TAUD come in pairs. The Butler-Volmer (``I0``) and concentration
        (``ILIM``, ``TAUD``) terms use each sample's measured temperature. Parameter
        values at which a record's diffusion state reaches +-1 (the limiting current is
        sustained, so the model voltage is undefined) receive a residual of 1 V at those
        samples.
    soc_breakpoints
        If given, R0 is tabulated over SOC (shape shared across temperature).
    constant_in_temperature
        Symbols whose activation energy is fixed at 0.
    reference_temperature_c
        Reference temperature [degC] for the reported reference values. Default: the
        centroid of the records' mean temperatures in 1/T, which minimizes the
        correlation between reference values and activation energies. Any other choice
        gives the same fitted laws; only the parameterization changes.
    initial_guess
        :class:`~celltwin.models.TemperatureDependentParameters` with a matching
        structure (e.g. per-temperature fits); its sets are Arrhenius-fitted to start.
        ``None`` runs a constant-parameter fit per record first.
    activation_energy_bounds_kj_per_mol
        Bounds on every activation energy.
    temperature_grid_c
        Grid on which the result is sampled; default: the range of the records' mean
        temperatures in steps of at most 5 degC. Outside the grid, values are held,
        so widen it to allow Arrhenius extrapolation.
    capacity_points
        ``{temperature_c: capacity_ah}`` used to interpolate capacity on the grid;
        default: the records' capacities at their mean temperatures.
    current_interpolation, max_nfev, tolerance
        Solver and optimizer settings.

    Returns
    -------
    ArrheniusModelFit
    """
    from scipy.optimize import least_squares

    from celltwin.estimation.metrics import compute_error_metrics
    from celltwin.estimation.parameter_fitting import _diagnose, fit_thevenin
    from celltwin.models.electrical import (
        SOCDependentParameters,
        TheveninParameters,
        charge_transfer_overpotential,
        concentration_overpotential,
        integrate_diffusion_state,
        integrate_hysteresis,
        integrate_polarization,
        integrate_soc_change,
    )
    from celltwin.models.temperature import TemperatureDependentParameters

    symbols = tuple(parameters)
    allowed = ("R0", "R1", "C1", "R2", "C2", "M", "GAMMA", "I0", "ILIM", "TAUD")
    if not {"R0", "R1", "C1"} <= set(symbols) or any(s not in allowed for s in symbols):
        raise ParameterError(
            f"parameters must include R0, R1, C1 and only symbols from {allowed}."
        )
    if (
        ("R2" in symbols) != ("C2" in symbols)
        or ("M" in symbols) != ("GAMMA" in symbols)
        or ("ILIM" in symbols) != ("TAUD" in symbols)
    ):
        raise ParameterError("R2/C2, M/GAMMA and ILIM/TAUD must be given in pairs.")
    if not set(constant_in_temperature) <= set(symbols):
        raise ParameterError("constant_in_temperature must be a subset of parameters.")
    records = list(records)
    if len(records) < 2:
        raise ParameterError("At least two calibration records are required.")
    has_rc2, has_h, has_ct = "R2" in symbols, "M" in symbols, "I0" in symbols
    has_conc = "ILIM" in symbols
    breakpoints = None if soc_breakpoints is None else np.asarray(soc_breakpoints, dtype=float)
    if reference_temperature_c is None:
        inverse_means = [
            1.0 / (float(np.mean(r.data.temperature_c)) + KELVIN_OFFSET) for r in records
        ]
        reference_temperature_c = 1.0 / float(np.mean(inverse_means)) - KELVIN_OFFSET
    t_ref_inverse = 1.0 / (reference_temperature_c + KELVIN_OFFSET)

    prepared = []
    for k, record in enumerate(records):
        data = record.data
        temperature = data.temperature_c
        if temperature is None or not np.all(np.isfinite(temperature)):
            raise ParameterError(f"Record {k} lacks a complete temperature_c column.")
        time, current, voltage = data.time_s, data.current_a, data.voltage_v
        soc = record.initial_soc + integrate_soc_change(
            time,
            current,
            record.capacity_ah,
            current_interpolation,  # type: ignore[arg-type]
        )
        if not np.all(record.ocv_curve.contains(soc)):
            raise ParameterError(f"Record {k}: SOC trajectory leaves the OCV domain.")
        valid = np.isfinite(voltage)
        prepared.append(
            {
                "label": record.label or f"record {k}",
                "time": time,
                "current": current,
                "voltage": voltage,
                "valid": valid,
                "soc": soc,
                "soc_mid": 0.5 * (soc[:-1] + soc[1:]),
                "x": 1.0 / (temperature + KELVIN_OFFSET) - t_ref_inverse,
                "x_mid": 1.0 / (0.5 * (temperature[:-1] + temperature[1:]) + KELVIN_OFFSET)
                - t_ref_inverse,
                "ocv": record.ocv_curve(soc),
                "temperature": temperature,
                "record": record,
                "mean_temperature": float(np.mean(temperature)),
            }
        )

    # ---- starting values from per-temperature parameter sets
    if initial_guess is None:
        sets, temps = [], []
        for item in prepared:
            r = item["record"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sets.append(
                    fit_thevenin(
                        r.data.time_s,
                        r.data.current_a,
                        r.data.voltage_v,
                        r.ocv_curve,
                        r.capacity_ah,
                        parameters=list(symbols),
                        initial_soc=r.initial_soc,
                        initial_hysteresis=r.initial_hysteresis,
                        current_interpolation=current_interpolation,  # type: ignore[arg-type]
                        temperature_c=r.data.temperature_c,
                    ).parameters
                )
            temps.append(item["mean_temperature"])
        order = np.argsort(temps)
        initial_guess = TemperatureDependentParameters(
            np.array(temps)[order], [sets[i] for i in order]
        )
    if not isinstance(initial_guess, TemperatureDependentParameters):
        raise ParameterError("initial_guess must be TemperatureDependentParameters or None.")
    starting: dict[str, tuple[float, float]] = {}
    for symbol in symbols:
        starting_values = [
            float(np.mean(np.atleast_1d(p.get(symbol)))) for p in initial_guess.parameter_sets
        ]
        fit = fit_arrhenius(initial_guess.temperatures_c, starting_values, reference_temperature_c)
        energy = (
            0.0
            if symbol in constant_in_temperature
            else float(
                np.clip(fit.activation_energy_kj_per_mol, *activation_energy_bounds_kj_per_mol)
            )
        )
        starting[symbol] = (fit.reference_value, energy)
    r0_shape = None
    if breakpoints is not None:
        reference_set = initial_guess.at_temperature(reference_temperature_c)
        r0_shape = (
            reference_set.at_soc(breakpoints).r0_ohm
            if isinstance(reference_set, SOCDependentParameters)
            else np.full(breakpoints.size, starting["R0"][0])
        )

    # ---- parameter vector: [ln ref values (R0 table or scalar) ..., activation energies ...]
    names: list[str] = []
    x0: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    from celltwin.estimation.parameter_fitting import DEFAULT_BOUNDS

    for symbol in symbols:
        low, high = DEFAULT_BOUNDS[symbol]
        if symbol == "R0" and breakpoints is not None:
            for b, value in zip(breakpoints, r0_shape, strict=True):  # type: ignore[arg-type]
                names.append(f"R0@{b:g}")
                x0.append(float(np.log(np.clip(value, low, high))))
                lower.append(np.log(low))
                upper.append(np.log(high))
        else:
            names.append(symbol)
            x0.append(float(np.log(np.clip(starting[symbol][0], low, high))))
            lower.append(np.log(low))
            upper.append(np.log(high))
    energy_symbols = [s for s in symbols if s not in constant_in_temperature]
    e_low, e_high = activation_energy_bounds_kj_per_mol
    for symbol in energy_symbols:
        names.append(f"EA_{symbol}")
        x0.append(starting[symbol][1])
        lower.append(e_low)
        upper.append(e_high)
    n_ref = len(names) - len(energy_symbols)
    x0_arr = np.clip(np.array(x0), np.array(lower) + 1e-9, np.array(upper) - 1e-9)

    def unpack(x: NDArray[np.float64]) -> tuple[dict[str, Any], dict[str, float]]:
        refs: dict[str, Any] = {}
        k = 0
        for symbol in symbols:
            if symbol == "R0" and breakpoints is not None:
                refs["R0"] = np.exp(x[k : k + breakpoints.size])
                k += breakpoints.size
            else:
                refs[symbol] = float(np.exp(x[k]))
                k += 1
        energies = dict.fromkeys(symbols, 0.0)
        energies.update({s: float(x[n_ref + i]) for i, s in enumerate(energy_symbols)})
        return refs, energies

    def factor(energy_kj: float, x_inv: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.exp(energy_kj * 1000.0 / GAS_CONSTANT * x_inv)

    def predict(
        item: dict[str, Any], refs: dict[str, Any], energies: dict[str, float]
    ) -> NDArray[np.float64]:
        if breakpoints is not None:
            r0_base = np.interp(item["soc"], breakpoints, refs["R0"])
        else:
            r0_base = refs["R0"]
        r0 = r0_base * factor(energies["R0"], item["x"])
        r1 = refs["R1"] * factor(energies["R1"], item["x_mid"])
        c1 = refs["C1"] * factor(energies["C1"], item["x_mid"])
        polarization: NDArray[np.float64] = integrate_polarization(
            item["time"],
            item["current"],
            r1,
            c1,
            0.0,
            current_interpolation,  # type: ignore[arg-type]
        )
        if has_rc2:
            polarization = np.add(
                polarization,
                integrate_polarization(
                    item["time"],
                    item["current"],
                    refs["R2"] * factor(energies["R2"], item["x_mid"]),
                    refs["C2"] * factor(energies["C2"], item["x_mid"]),
                    0.0,
                    current_interpolation,  # type: ignore[arg-type]
                ),
            )
        model = item["ocv"] - item["current"] * r0 - polarization
        if has_h:
            state = integrate_hysteresis(
                item["time"],
                item["current"],
                item["record"].capacity_ah,
                refs["GAMMA"] * factor(energies["GAMMA"], item["x_mid"]),
                item["record"].initial_hysteresis,
                current_interpolation,  # type: ignore[arg-type]
            )
            model = model + refs["M"] * factor(energies["M"], item["x"]) * state
        if has_ct:
            model = model - charge_transfer_overpotential(
                item["current"],
                refs["I0"] * factor(energies["I0"], item["x"]),
                item["temperature"],
            )
        if has_conc:
            diffusion = integrate_diffusion_state(
                item["time"],
                item["current"],
                refs["ILIM"] * factor(energies["ILIM"], item["x_mid"]),
                refs["TAUD"] * factor(energies["TAUD"], item["x_mid"]),
                0.0,
                current_interpolation,  # type: ignore[arg-type]
            )
            model = model - concentration_overpotential(diffusion, item["temperature"])
        return model

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        refs, energies = unpack(x)
        parts = []
        for item in prepared:
            r = (predict(item, refs, energies) - item["voltage"])[item["valid"]]
            parts.append(np.where(np.isfinite(r), r, LIMITING_CURRENT_PENALTY_V))
        return np.concatenate(parts)

    solution = least_squares(
        residuals,
        x0_arr,
        bounds=(np.array(lower), np.array(upper)),
        method="trf",
        jac="2-point",
        ftol=tolerance,
        xtol=tolerance,
        gtol=tolerance,
        max_nfev=max_nfev,
    )
    refs, energies = unpack(solution.x)

    # ---- sample on a temperature grid
    means = np.array([item["mean_temperature"] for item in prepared])
    if temperature_grid_c is None:
        low_t, high_t = float(means.min()), float(means.max())
        n = max(int(np.ceil((high_t - low_t) / 5.0)) + 1, 2)
        grid = np.linspace(low_t, high_t, n)
    else:
        grid = np.asarray(temperature_grid_c, dtype=float)
    if capacity_points is None:
        cap_t = means
        cap_q = np.array([item["record"].capacity_ah for item in prepared])
    else:
        cap_t = np.array(list(capacity_points.keys()), dtype=float)
        cap_q = np.array(list(capacity_points.values()), dtype=float)
    order = np.argsort(cap_t)
    cap_t, cap_q = cap_t[order], cap_q[order]

    def set_at(temperature_c: float) -> Any:
        x_inv = 1.0 / (temperature_c + KELVIN_OFFSET) - t_ref_inverse
        scaled = {s: refs[s] * factor(energies[s], np.asarray(x_inv)) for s in symbols}
        capacity = float(np.interp(temperature_c, cap_t, cap_q))
        common = {
            "hysteresis_v": float(scaled["M"]) if has_h else None,
            "hysteresis_rate": float(scaled["GAMMA"]) if has_h else None,
            "exchange_current_a": float(scaled["I0"]) if has_ct else None,
            "limiting_current_a": float(scaled["ILIM"]) if has_conc else None,
            "diffusion_time_s": float(scaled["TAUD"]) if has_conc else None,
        }
        if breakpoints is not None:
            return SOCDependentParameters(
                breakpoints,
                np.asarray(scaled["R0"]),
                np.full(breakpoints.size, float(scaled["R1"])),
                np.full(breakpoints.size, float(scaled["C1"])),
                r2_ohm=np.full(breakpoints.size, float(scaled["R2"])) if has_rc2 else None,
                c2_farad=np.full(breakpoints.size, float(scaled["C2"])) if has_rc2 else None,
                capacity_ah=capacity,
                **common,
            )
        return TheveninParameters(
            float(scaled["R0"]),
            float(scaled["R1"]),
            float(scaled["C1"]),
            r2_ohm=float(scaled["R2"]) if has_rc2 else None,
            c2_farad=float(scaled["C2"]) if has_rc2 else None,
            capacity_ah=capacity,
            **common,
        )

    model_parameters = TemperatureDependentParameters(grid, [set_at(float(t)) for t in grid])

    # ---- diagnostics and per-record metrics
    values: dict[str, float] = {}
    k = 0
    for symbol in symbols:
        if symbol == "R0" and breakpoints is not None:
            for b, value in zip(breakpoints, refs["R0"], strict=True):
                values[f"R0@{b:g}"] = float(value)
        else:
            values[symbol] = float(refs[symbol])
    values.update({f"EA_{s}": energies[s] for s in energy_symbols})
    initial_values = dict(
        zip(
            names,
            [float(np.exp(v)) if i < n_ref else float(v) for i, v in enumerate(x0_arr)],
            strict=True,
        )
    )
    bounds_by_name = {
        name: (float(np.exp(lower[i])), float(np.exp(upper[i]))) if i < n_ref else (e_low, e_high)
        for i, name in enumerate(names)
    }
    tau = [
        refs["R1"] * refs["C1"] * factor(energies["R1"] + energies["C1"], np.asarray(t))
        for t in (1.0 / (means + KELVIN_OFFSET) - t_ref_inverse)
    ]
    estimates, diagnostics = _diagnose(
        names=tuple(names),
        x=solution.x,
        jacobian=np.atleast_2d(solution.jac),
        residual=np.asarray(solution.fun),
        lower=np.array(lower),
        upper=np.array(upper),
        values=values,
        initial=initial_values,
        bounds=bounds_by_name,
        time=prepared[0]["time"],
        log_names=frozenset(names[:n_ref]),
        tau_s=np.array(tau, dtype=float),
    )
    for text in diagnostics.warnings:
        warnings.warn(text, IdentifiabilityWarning, stacklevel=2)
    record_metrics = {}
    for item in prepared:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            record_metrics[item["label"]] = compute_error_metrics(
                item["voltage"], predict(item, refs, energies)
            )
    return ArrheniusModelFit(
        parameters=model_parameters,
        reference_temperature_c=float(reference_temperature_c),
        reference_parameters=set_at(float(reference_temperature_c)),
        activation_energies_kj_per_mol={s: float(energies[s]) for s in symbols},
        estimates=estimates,
        diagnostics=diagnostics,
        record_metrics=record_metrics,
        success=bool(solution.success),
        message=str(solution.message),
        n_function_evaluations=int(solution.nfev),
    )
