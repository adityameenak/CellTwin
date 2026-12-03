"""Fit the ageing law to observed capacity fade or resistance growth, and forecast it."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeResult, least_squares

from celltwin.estimation.parameter_fitting import (
    IdentifiabilityDiagnostics,
    ParameterEstimate,
    _diagnose,
)
from celltwin.exceptions import IdentifiabilityWarning, ParameterError
from celltwin.models.degradation import AgeingParameters, UsageProfile, simulate_ageing

AGEING_SYMBOLS: dict[str, str] = {
    "K_CAL": "calendar_rate",
    "Z_CAL": "calendar_exponent",
    "EA_CAL": "calendar_activation_energy_kj_per_mol",
    "SOC_CAL": "calendar_soc_coefficient",
    "K_CYC": "cycle_rate",
    "Z_CYC": "cycle_exponent",
    "EA_CYC": "cycle_activation_energy_kj_per_mol",
    "C_CYC": "cycle_c_rate_coefficient",
}
AGEING_UNITS = {
    "K_CAL": "1/day^z",
    "Z_CAL": "-",
    "EA_CAL": "kJ/mol",
    "SOC_CAL": "-",
    "K_CYC": "1/Ah^z",
    "Z_CYC": "-",
    "EA_CYC": "kJ/mol",
    "C_CYC": "-",
}
DEFAULT_AGEING_BOUNDS: dict[str, tuple[float, float]] = {
    "K_CAL": (1e-12, 1.0),
    "Z_CAL": (0.2, 3.0),
    "EA_CAL": (0.0, 200.0),
    "SOC_CAL": (-10.0, 10.0),
    "K_CYC": (1e-12, 1.0),
    "Z_CYC": (0.2, 3.0),
    "EA_CYC": (0.0, 200.0),
    "C_CYC": (-10.0, 10.0),
}
_LOG = frozenset({"K_CAL", "K_CYC"})


@dataclass(frozen=True)
class AgeingRecord:
    """One cell's history: usage from the start, and the loss observed along the way.

    ``loss[i]`` is the loss fraction at the end of usage interval ``i`` relative to the
    start of the record (capacity lost, or relative resistance increase); NaN where it
    was not measured. The record must start where the loss is zero by definition.
    """

    usage: UsageProfile
    loss: NDArray[np.float64]
    label: str | None = None

    def __post_init__(self) -> None:
        values = np.array(self.loss, dtype=float)
        if values.shape != (len(self.usage),):
            raise ParameterError("loss needs one value (or NaN) per usage interval.")
        if np.any(np.isinf(values)):
            raise ParameterError("loss must be finite or NaN.")
        values.setflags(write=False)
        object.__setattr__(self, "loss", values)

    @classmethod
    def from_arrays(
        cls, usage: UsageProfile, loss: ArrayLike, *, label: str | None = None
    ) -> AgeingRecord:
        """Build a record; lengths and values are validated."""
        return cls(usage, loss, label)  # type: ignore[arg-type]  # converted by __post_init__


@dataclass
class AgeingFitResult:
    """Outcome of :func:`fit_ageing`.

    Errors are goodness of fit on the data used. Standard errors assume independent
    residuals, which ageing data rarely have, so they are usually too small.
    """

    parameters: AgeingParameters
    estimates: dict[str, ParameterEstimate]
    diagnostics: IdentifiabilityDiagnostics
    predicted: list[NDArray[np.float64]]
    rmse: float
    success: bool
    message: str

    @property
    def loss_fitted(self) -> bool:
        """False if the fitted law predicts almost no loss anywhere on the fitted data.

        This happens when the observed loss is zero or negative (for example a resistance
        that falls after the baseline test). The optimiser then drives the rates towards
        zero, exponents and coefficients are meaningless, and a forecast is just "no
        change since the baseline".
        """
        largest = max(float(np.max(np.abs(p))) for p in self.predicted)
        return largest > max(0.1 * self.rmse, 1e-6)

    def summary(self) -> str:
        """Table of estimates and warnings."""
        lines = [f"  {'parameter':<10}{'estimate':>14}{'std. error':>13}  unit"]
        for estimate in self.estimates.values():
            lines.append(
                f"  {estimate.name:<10}{estimate.value:>14.6g}"
                f"{estimate.standard_error:>13.3g}  {estimate.unit}"
            )
        lines.append(f"  RMSE on the fitted data: {100 * self.rmse:.3g} % loss")
        lines.extend(f"  warning: {text}" for text in self.diagnostics.warnings)
        return "\n".join(lines)


def _default_rate(
    records: Sequence[AgeingRecord], exponent: float, column: str, bounds: tuple[float, float]
) -> float:
    """Rate that reaches the largest observed loss over the longest record."""
    observed = np.concatenate([r.loss[np.isfinite(r.loss)] for r in records])
    largest = float(np.max(np.abs(observed)))
    extent = max(float(np.sum(getattr(r.usage, column))) for r in records)
    guess = max(largest, 1e-3) / max(extent, 1.0) ** exponent
    return float(np.clip(guess, *bounds))


def _predict(parameters: AgeingParameters, records: Sequence[AgeingRecord]) -> list[NDArray]:  # type: ignore[type-arg]
    return [simulate_ageing(parameters, r.usage).total for r in records]


class _Problem:
    """Least-squares setup shared by the fit and its bootstrap refits."""

    def __init__(
        self,
        records: Sequence[AgeingRecord],
        estimate: Sequence[str],
        initial: AgeingParameters,
        bounds: Mapping[str, tuple[float, float]] | None,
    ) -> None:
        self.records = list(records)
        names = tuple(estimate)
        if not names or len(set(names)) != len(names) or set(names) - set(AGEING_SYMBOLS):
            raise ParameterError(
                f"estimate must name distinct symbols from {list(AGEING_SYMBOLS)}."
            )
        if not self.records:
            raise ParameterError("At least one record is required.")
        self.names = names
        self.limits = {n: DEFAULT_AGEING_BOUNDS[n] for n in names}
        for name, pair in (bounds or {}).items():
            if name not in self.limits:
                raise ParameterError(f"Bounds given for {name}, which is not estimated.")
            self.limits[name] = pair
        self.masks = [np.isfinite(r.loss) for r in self.records]
        self.observed = np.concatenate(
            [r.loss[m] for r, m in zip(self.records, self.masks, strict=True)]
        )
        if self.observed.size <= len(names):
            raise ParameterError("More observed losses than estimated parameters are required.")
        guess: dict[str, float] = {}
        for name in names:
            low, high = self.limits[name]
            if not low < high or (name in _LOG and low <= 0.0):
                raise ParameterError(f"Invalid bounds for {name}.")
            value = float(getattr(initial, AGEING_SYMBOLS[name]))
            if name == "K_CAL" and value == 0.0:
                value = _default_rate(
                    self.records, initial.calendar_exponent, "duration_days", (low, high)
                )
            if name == "K_CYC" and value == 0.0:
                value = _default_rate(
                    self.records, initial.cycle_exponent, "throughput_ah", (low, high)
                )
            if not low <= value <= high:
                raise ParameterError(f"Initial {name} = {value:g} lies outside its bounds.")
            guess[name] = value
        self.guess = guess
        self.initial = initial

    def to_x(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        return np.array([np.log(values[n]) if n in _LOG else values[n] for n in self.names])

    def parameters(self, x: NDArray[np.float64]) -> AgeingParameters:
        changes = {
            AGEING_SYMBOLS[n]: float(np.exp(v) if n in _LOG else v)
            for n, v in zip(self.names, x, strict=True)
        }
        return self.initial.with_values(**changes)

    def solve(self, observed: NDArray[np.float64], start: NDArray[np.float64]) -> OptimizeResult:
        def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
            predicted = _predict(self.parameters(x), self.records)
            joined = np.concatenate([p[m] for p, m in zip(predicted, self.masks, strict=True)])
            return np.asarray(joined - observed)

        lower = self.to_x({n: self.limits[n][0] for n in self.names})
        upper = self.to_x({n: self.limits[n][1] for n in self.names})
        scale = np.where([n in _LOG for n in self.names], 1.0, (upper - lower) / 20.0)
        return least_squares(residuals, start, bounds=(lower, upper), x_scale=scale)


def fit_ageing(
    records: AgeingRecord | Sequence[AgeingRecord],
    *,
    estimate: Sequence[str] = ("K_CYC", "Z_CYC"),
    initial: AgeingParameters | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> AgeingFitResult:
    """Estimate ageing parameters from one or more records.

    Parameters
    ----------
    records
        Observed histories. Separating calendar from cycle ageing, or estimating an
        activation energy or a stress coefficient, needs records that differ in that
        respect; from one cell under constant conditions they are not identifiable, and
        the diagnostics say so.
    estimate
        Symbols to fit: ``K_CAL``, ``Z_CAL``, ``EA_CAL``, ``SOC_CAL``, ``K_CYC``,
        ``Z_CYC``, ``EA_CYC``, ``C_CYC``. All others keep their value in ``initial``.
    initial
        Starting and fixed values. A rate of zero that is not estimated switches that
        part off, which is the default.
    bounds
        Bounds by symbol, replacing :data:`DEFAULT_AGEING_BOUNDS`.
    """
    sequence = [records] if isinstance(records, AgeingRecord) else list(records)
    problem = _Problem(sequence, estimate, initial or AgeingParameters(), bounds)
    solution = problem.solve(problem.observed, problem.to_x(problem.guess))
    parameters = problem.parameters(solution.x)
    names = problem.names
    values = {n: float(getattr(parameters, AGEING_SYMBOLS[n])) for n in names}
    estimates, diagnostics = _diagnose(
        names=names,
        x=solution.x,
        jacobian=solution.jac,
        residual=solution.fun,
        lower=problem.to_x({n: problem.limits[n][0] for n in names}),
        upper=problem.to_x({n: problem.limits[n][1] for n in names}),
        values=values,
        initial=problem.guess,
        bounds=problem.limits,
        time=np.zeros(1),
        log_names=_LOG & frozenset(names),
        tau_s=None,
        units=AGEING_UNITS,
        response=("loss", 100.0, "percentage points"),
    )
    result = AgeingFitResult(
        parameters=parameters,
        estimates=estimates,
        diagnostics=diagnostics,
        predicted=_predict(parameters, sequence),
        rmse=float(np.sqrt(np.mean(solution.fun**2))),
        success=bool(solution.success),
        message=str(solution.message),
    )
    if not result.loss_fitted:
        diagnostics.warnings.insert(
            0,
            "The fitted law predicts almost no loss: the data show no growth it can follow "
            "(losses are zero or negative), so the estimates are meaningless.",
        )
    for message in diagnostics.warnings:
        warnings.warn(message, IdentifiabilityWarning, stacklevel=2)
    return result


@dataclass
class AgeingForecast:
    """Loss over a future usage profile, from a fit to the history so far.

    Attributes
    ----------
    fit
        The fit to the observed history.
    quantiles
        Quantile levels of the arrays below, each ``(n_levels, n_future_intervals)``.
    trend
        Spread of the fitted law alone (parameter uncertainty).
    observation
        Trend plus resampled residuals: where a future *measurement* may fall.
    point
        Prediction of the fitted parameters.
    threshold
        Loss defining the end of life, if given.
    crossing
        Per bootstrap sample, the index of the first future interval whose trend loss
        reaches ``threshold`` (inf if none does within the profile).
    """

    fit: AgeingFitResult
    quantiles: tuple[float, ...]
    point: NDArray[np.float64]
    trend: NDArray[np.float64]
    observation: NDArray[np.float64]
    threshold: float | None
    crossing: NDArray[np.float64] | None

    def fraction_reaching_threshold(self) -> float:
        """Share of samples that reach the threshold within the future profile."""
        if self.crossing is None:
            raise ParameterError("No threshold was given.")
        return float(np.mean(np.isfinite(self.crossing)))

    def crossing_quantiles(self) -> NDArray[np.float64]:
        """Quantiles of the end-of-life interval index; inf where not reached."""
        if self.crossing is None:
            raise ParameterError("No threshold was given.")
        return np.quantile(self.crossing, self.quantiles, method="inverted_cdf")

    def to_frame(self) -> pd.DataFrame:
        """Point prediction and quantiles per future interval."""
        columns: dict[str, NDArray[np.float64]] = {"point": self.point}
        for k, q in enumerate(self.quantiles):
            columns[f"trend_q{100 * q:g}"] = self.trend[k]
            columns[f"observation_q{100 * q:g}"] = self.observation[k]
        return pd.DataFrame(columns)


def forecast_ageing(
    observed: AgeingRecord,
    future: UsageProfile,
    *,
    estimate: Sequence[str] = ("K_CYC", "Z_CYC"),
    initial: AgeingParameters | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    threshold: float | None = None,
    n_bootstrap: int = 200,
    block_length: int | None = None,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    seed: int = 0,
) -> AgeingForecast:
    """Fit a cell's history and extrapolate it over an assumed future usage.

    Uncertainty comes from a circular moving-block bootstrap of the fit residuals: the
    law is refitted to resampled histories, and resampled residual blocks are added to
    give the spread of future measurements. ``block_length`` defaults to a tenth of the
    observations (at least 2), to keep their correlation.

    This covers scatter and parameter uncertainty **given that the law is right**. It
    cannot cover a change of ageing regime (for example a knee), so a forecast far
    beyond the data can be wrong by much more than its band.
    """
    if n_bootstrap < 1:
        raise ParameterError("n_bootstrap must be at least 1.")
    levels = tuple(float(q) for q in quantiles)
    if not levels or any(not 0.0 < q < 1.0 for q in levels):
        raise ParameterError("quantiles must lie in (0, 1).")
    if threshold is not None and not np.isfinite(threshold):
        raise ParameterError("threshold must be finite.")
    fit = fit_ageing(observed, estimate=estimate, initial=initial, bounds=bounds)
    problem = _Problem([observed], estimate, initial or AgeingParameters(), bounds)
    mask = problem.masks[0]
    fitted = fit.predicted[0][mask]
    residual = observed.loss[mask] - fitted
    residual = residual - residual.mean()
    n = residual.size
    block = max(2, n // 10) if block_length is None else int(block_length)
    if not 1 <= block <= n:
        raise ParameterError("block_length must lie between 1 and the number of observations.")
    rng = np.random.default_rng(seed)

    def resample(size: int) -> NDArray[np.float64]:
        starts = rng.integers(0, n, size=size // block + 1)
        index = (starts[:, None] + np.arange(block)) % n
        return np.asarray(residual[index.ravel()[:size]])

    whole = observed.usage.append(future)
    past = len(observed.usage)
    names = problem.names
    centre = problem.to_x({name: getattr(fit.parameters, AGEING_SYMBOLS[name]) for name in names})
    trend = np.empty((n_bootstrap, len(future)))
    noisy = np.empty_like(trend)
    for b in range(n_bootstrap):
        solution = problem.solve(fitted + resample(n), centre)
        trend[b] = simulate_ageing(problem.parameters(solution.x), whole).total[past:]
        noisy[b] = trend[b] + resample(len(future))

    crossing = None
    if threshold is not None:
        reached = trend >= threshold
        crossing = np.where(reached.any(axis=1), np.argmax(reached, axis=1), np.inf)
    return AgeingForecast(
        fit=fit,
        quantiles=levels,
        point=simulate_ageing(fit.parameters, whole).total[past:],
        trend=np.quantile(trend, levels, axis=0),
        observation=np.quantile(noisy, levels, axis=0),
        threshold=threshold,
        crossing=crossing,
    )
