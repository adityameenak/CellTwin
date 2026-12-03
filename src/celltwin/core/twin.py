"""High-level workflow object tying data, OCV, model calibration and evaluation together.

What updates from new observations
----------------------------------
* **States** (SOC, RC voltages, hysteresis, diffusion): sample by sample with an
  extended Kalman filter (:meth:`DigitalTwin.estimate_states`,
  :meth:`DigitalTwin.state_estimator`).
* **Capacity and fast resistance**: estimated alongside
  (:meth:`DigitalTwin.parameter_tracker`) and, record by record, kept in
  :attr:`DigitalTwin.history` (:meth:`DigitalTwin.update`).
* **Circuit parameters**: refitted only on request, and adopted only if they predict a
  separate record better (:meth:`DigitalTwin.recalibrate`, undone by
  :meth:`DigitalTwin.rollback`).

:func:`celltwin.predict_ahead` predicts voltage and SOC with uncertainty from the
filter's estimate.

Limits: the twin has no thermal or ageing model inside it (those in
:mod:`celltwin.models.thermal` and :mod:`celltwin.models.degradation` are standalone),
so it does not forecast how the cell will change; following an ageing cell has not been
validated on aged-cell data; and prediction bands are only as good as the noise model
behind them.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from celltwin.core.history import CellHistory, HistoryRecord
from celltwin.data.dataset import CyclingData
from celltwin.data.loader import ColumnMapping, from_dataframe, load_csv
from celltwin.estimation.capacity import CapacityEstimator
from celltwin.estimation.metrics import ErrorMetrics, compute_error_metrics
from celltwin.estimation.parameter_fitting import FitResult, fit_thevenin, soc_from_rest_voltage
from celltwin.estimation.parameter_tracking import ParameterTracker, ParameterTrackingResult
from celltwin.estimation.resistance import ResistanceEstimator
from celltwin.estimation.soc_dependent_fitting import fit_thevenin_soc_dependent
from celltwin.estimation.state_estimation import (
    EKFNoise,
    ExtendedKalmanFilter,
    StateEstimationResult,
)
from celltwin.exceptions import CellTwinWarning, ModelNotCalibratedError, ParameterError
from celltwin.models.electrical import (
    CircuitParameters,
    CurrentInterpolation,
    LimitAction,
    OperatingLimits,
    SimulationResult,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
)
from celltwin.models.ocv import OCVCurve, OCVInterpolation
from celltwin.models.temperature import TemperatureDependentParameters

if TYPE_CHECKING:
    from matplotlib.figure import Figure

DataSource = CyclingData | pd.DataFrame | str | Path

TEMPERATURE_MISMATCH_WARNING_C = 5.0
"""Mean-temperature difference [degC] between calibration and evaluation data above which
a warning is issued (the model is isothermal)."""


RESISTANCE_STD_FLOOR = 0.05
"""Smallest prior standard deviation of a resistance factor carried between records."""


@dataclass
class EvaluationResult:
    """Prediction accuracy of a calibrated model on one dataset.

    Attributes
    ----------
    metrics
        Voltage error metrics.
    simulation
        Model prediction.
    measured_voltage_v
        Measured terminal voltage [V].
    initial_soc, initial_soc_source
        Initial SOC used for the prediction and how it was obtained.
    data_source
        Description of the evaluation data.
    uses_calibration_data
        True if the evaluation data are identical to the calibration data, in which case
        the metrics measure goodness of fit, not predictive accuracy.
    """

    metrics: ErrorMetrics
    simulation: SimulationResult
    measured_voltage_v: NDArray[np.float64]
    initial_soc: float
    initial_soc_source: str
    data_source: str | None
    uses_calibration_data: bool

    @property
    def residuals_v(self) -> NDArray[np.float64]:
        """Simulated minus measured voltage [V]."""
        return self.simulation.terminal_voltage_v - self.measured_voltage_v

    def summary(self) -> str:
        """One-paragraph description of the evaluation."""
        kind = (
            "calibration data (goodness of fit)"
            if self.uses_calibration_data
            else ("independent data (prediction)")
        )
        return (
            f"Evaluation on {self.data_source or 'data'} - {kind}\n"
            f"  initial SOC {self.initial_soc:.4f} ({self.initial_soc_source})\n"
            f"  {self.metrics}"
        )


@dataclass(frozen=True)
class ModelVersion:
    """Parameters that were replaced by a recalibration, kept for :meth:`DigitalTwin.rollback`."""

    parameters: CircuitParameters | TemperatureDependentParameters
    calibration_hash: str | None
    calibration_temperature_c: float | None
    fit_result: FitResult | None


@dataclass(frozen=True)
class RecalibrationReport:
    """Outcome of :meth:`DigitalTwin.recalibrate`.

    ``current`` and ``candidate`` are the voltage errors of the previous and refitted
    parameters on the **validation** data. ``adopted`` is True if the candidate's RMSE
    was lower by at least the required fraction.
    """

    adopted: bool
    current: ErrorMetrics
    candidate: ErrorMetrics
    candidate_parameters: CircuitParameters
    fit: FitResult

    @property
    def improvement(self) -> float:
        """Fractional reduction of the validation RMSE (negative if it grew)."""
        return 1.0 - self.candidate.rmse_v / self.current.rmse_v


class DigitalTwin:
    """Calibrate and evaluate an equivalent-circuit model of one lithium-ion cell.

    Parameters
    ----------
    nominal_capacity_ah
        Cell capacity [Ah] used by the model. Ideally a measured capacity at the test
        conditions rather than the datasheet value.
    chemistry
        Descriptive label (e.g. ``"NMC"``, ``"LFP"``). Stored as metadata only; no
        chemistry-specific defaults are applied.
    name
        Optional identifier of the cell.
    limits
        Operating window used in simulations.
    current_interpolation
        ``"zoh"`` (default) or ``"linear"``; see :mod:`celltwin.models.electrical`.
    rest_threshold_a
        Current magnitude [A] regarded as rest when inferring initial SOC from voltage.

    Examples
    --------
    >>> cell = DigitalTwin(nominal_capacity_ah=3.0, chemistry="NMC")  # doctest: +SKIP
    >>> cell.load_data("calibration.csv")  # doctest: +SKIP
    >>> cell.set_ocv_curve(soc=soc, voltage=ocv)  # doctest: +SKIP
    >>> cell.fit(parameters=["R0", "R1", "C1"])  # doctest: +SKIP
    >>> cell.evaluate("validation.csv")  # doctest: +SKIP
    """

    def __init__(
        self,
        nominal_capacity_ah: float,
        chemistry: str | None = None,
        *,
        name: str | None = None,
        limits: OperatingLimits | None = None,
        current_interpolation: CurrentInterpolation = "zoh",
        rest_threshold_a: float = 1e-3,
    ) -> None:
        if not np.isfinite(nominal_capacity_ah) or nominal_capacity_ah <= 0:
            raise ParameterError("nominal_capacity_ah must be positive and finite.")
        if current_interpolation not in ("zoh", "linear"):
            raise ParameterError("current_interpolation must be 'zoh' or 'linear'.")
        if not np.isfinite(rest_threshold_a) or rest_threshold_a < 0:
            raise ParameterError("rest_threshold_a must be non-negative and finite.")
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.chemistry = chemistry
        self.name = name
        self.limits = limits if limits is not None else OperatingLimits()
        self.current_interpolation: CurrentInterpolation = current_interpolation
        self.rest_threshold_a = rest_threshold_a

        self.data: CyclingData | None = None
        self.ocv_curve: OCVCurve | None = None
        self.parameters: CircuitParameters | TemperatureDependentParameters | None = None
        self.fit_result: FitResult | None = None
        self.calibration_history: list[FitResult] = []
        self.evaluations: list[EvaluationResult] = []
        self.state_estimates: list[StateEstimationResult] = []
        self.history = CellHistory()
        self.model_versions: list[ModelVersion] = []
        self._calibration_hash: str | None = None
        self._calibration_temperature_c: float | None = None

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save a versioned JSON model for prediction and creating new estimators.

        Stores OCV, parameters, settings and calibration provenance. Measurements,
        fit diagnostics, result history and live EKF state are not stored. The model
        must have both OCV and parameters set. Existing files are protected unless
        ``overwrite=True``. Parent directories must already exist.
        """
        from celltwin.core.persistence import save_model

        return save_model(self, path, overwrite=overwrite)

    @classmethod
    def load(cls, path: str | Path) -> DigitalTwin:
        """Restore a model saved by :meth:`save`, reapplying physical validation.

        Raises ``ModelFormatError`` for malformed or unsupported documents. Normal
        filesystem exceptions (such as ``FileNotFoundError``) are preserved.
        Returns a base ``DigitalTwin``; subclass-specific state is not serialized.
        """
        from celltwin.core.persistence import load_model

        return load_model(path)

    # ------------------------------------------------------------------ inputs
    def _as_cycling_data(
        self,
        source: DataSource,
        mapping: ColumnMapping | None,
        strict: bool,
        read_csv_kwargs: Mapping[str, Any],
    ) -> CyclingData:
        if isinstance(source, CyclingData):
            return source
        if isinstance(source, pd.DataFrame):
            return from_dataframe(
                source, mapping, nominal_capacity_ah=self.nominal_capacity_ah, strict=strict
            )
        return load_csv(
            source,
            mapping,
            nominal_capacity_ah=self.nominal_capacity_ah,
            strict=strict,
            **read_csv_kwargs,
        )

    def load_data(
        self,
        source: DataSource,
        mapping: ColumnMapping | None = None,
        *,
        strict: bool = True,
        **read_csv_kwargs: Any,
    ) -> CyclingData:
        """Load the calibration dataset (CSV path, DataFrame or :class:`CyclingData`)."""
        self.data = self._as_cycling_data(source, mapping, strict, read_csv_kwargs)
        return self.data

    def set_ocv_curve(
        self,
        soc: ArrayLike | OCVCurve,
        voltage: ArrayLike | None = None,
        *,
        interpolation: OCVInterpolation = "pchip",
        name: str | None = None,
    ) -> OCVCurve:
        """Set the OCV-SOC relation from arrays or an existing :class:`OCVCurve`."""
        if isinstance(soc, OCVCurve):
            self.ocv_curve = soc
        else:
            if voltage is None:
                raise ParameterError("voltage is required when soc is an array.")
            self.ocv_curve = OCVCurve(soc, voltage, interpolation=interpolation, name=name)
        return self.ocv_curve

    def set_parameters(
        self,
        *,
        r0_ohm: float | None = None,
        r1_ohm: float | None = None,
        c1_farad: float | None = None,
        parameters: CircuitParameters | TemperatureDependentParameters | None = None,
    ) -> CircuitParameters | TemperatureDependentParameters:
        """Set known circuit parameters directly (e.g. from a previous study).

        Either give constant values (``r0_ohm``, ``r1_ohm``, ``c1_farad``; the capacity
        is ``nominal_capacity_ah``) or a complete ``parameters`` object: constant,
        SOC-dependent or temperature-dependent. Temperature-dependent parameters make
        :meth:`evaluate` use the dataset's measured temperature.
        """
        scalars = (r0_ohm, r1_ohm, c1_farad)
        if parameters is not None:
            if any(v is not None for v in scalars):
                raise ParameterError("Give either parameters or r0_ohm/r1_ohm/c1_farad, not both.")
            if not isinstance(
                parameters,
                TheveninParameters | SOCDependentParameters | TemperatureDependentParameters,
            ):
                raise ParameterError(
                    "parameters must be TheveninParameters, SOCDependentParameters or "
                    "TemperatureDependentParameters."
                )
            self.parameters = parameters
        else:
            if any(v is None for v in scalars):
                raise ParameterError("r0_ohm, r1_ohm and c1_farad are all required.")
            self.parameters = TheveninParameters(
                r0_ohm=r0_ohm,  # type: ignore[arg-type]
                r1_ohm=r1_ohm,  # type: ignore[arg-type]
                c1_farad=c1_farad,  # type: ignore[arg-type]
                capacity_ah=self.nominal_capacity_ah,
            )
        return self.parameters

    # ------------------------------------------------------------------ helpers
    def _require_ocv(self) -> OCVCurve:
        if self.ocv_curve is None:
            raise ModelNotCalibratedError("Set an OCV curve first (set_ocv_curve).")
        return self.ocv_curve

    def _require_parameters(self) -> CircuitParameters | TemperatureDependentParameters:
        if self.parameters is None:
            raise ModelNotCalibratedError(
                "Model parameters are not set; call fit() or set_parameters() first."
            )
        return self.parameters

    @property
    def model(self) -> TheveninModel:
        """The Thevenin model with the current parameters and OCV curve."""
        return TheveninModel(
            self._require_parameters(),
            self._require_ocv(),
            limits=self.limits,
            current_interpolation=self.current_interpolation,
        )

    def initial_soc_from_rest(self, data: CyclingData) -> float:
        """Infer SOC at the first sample from its voltage, assuming a relaxed cell.

        Raises
        ------
        ParameterError
            If the first sample is not at rest or its voltage is outside the OCV range.
        """
        soc = soc_from_rest_voltage(
            data.voltage_v, data.current_a, self._require_ocv(), self.rest_threshold_a
        )
        if soc is None:
            raise ParameterError(
                "Cannot infer initial SOC: the first sample is not at rest, its voltage is "
                "missing or outside the OCV range, or the OCV curve is not invertible. "
                "Pass initial_soc explicitly or fit 'SOC0'."
            )
        return soc

    # ------------------------------------------------------------------ calibration
    def fit(
        self,
        data: DataSource | None = None,
        *,
        model: str = "thevenin",
        parameters: Sequence[str] = ("R0", "R1", "C1"),
        initial_soc: float | None = None,
        initial_guess: Mapping[str, float] | CircuitParameters | None = None,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        soc_breakpoints: ArrayLike | None = None,
        initial_hysteresis: float = 0.0,
        mapping: ColumnMapping | None = None,
        **fit_options: Any,
    ) -> FitResult:
        """Estimate model parameters from calibration data.

        Parameters
        ----------
        data
            Calibration data; defaults to the data passed to :meth:`load_data`.
        model
            ``"thevenin"``: Thevenin model with constant parameters.
            ``"thevenin_soc"``: the same model with circuit elements tabulated over SOC
            at ``soc_breakpoints`` (see :func:`celltwin.fit_thevenin_soc_dependent`).
            The structure (one or two RC branches, hysteresis) follows from the symbols
            estimated or supplied.
        parameters
            Parameters to estimate. ``"thevenin"``: subset of ``("R0", "R1", "C1",
            "R2", "C2", "M", "GAMMA", "I0", "ILIM", "TAUD", "SOC0")``.
            ``"thevenin_soc"``: circuit elements
            ``("R0", "R1", "C1", "R2", "C2")`` are tabulated, ``"M"``/``"GAMMA"`` are
            scalars, as are ``"I0"``, ``"ILIM"`` and ``"TAUD"``.
        initial_soc
            SOC at the first sample. If omitted and ``"SOC0"`` is not estimated, it is
            inferred from the first sample's voltage via the OCV curve, which assumes the
            record starts from a fully relaxed rest.
        initial_guess
            Starting values. For ``"thevenin"`` a mapping by symbol; parameters that are
            not estimated default to the values already set on this object. For
            ``"thevenin_soc"`` a parameter object; if omitted, the parameters already
            set on this object are used, otherwise a constant-parameter fit on the same
            data.
        bounds
            Parameter bounds overriding the defaults.
        soc_breakpoints
            SOC breakpoints of the parameter tables (required for ``"thevenin_soc"``).
        initial_hysteresis
            Hysteresis state at the first sample in [-1, 1] (only used with hysteresis):
            +1 after a full charge, -1 after a long discharge, 0 if unknown.
        mapping
            Column mapping when ``data`` is a CSV path or DataFrame.
        **fit_options
            Passed to :func:`celltwin.estimation.fit_thevenin` (e.g. ``max_nfev``).

        Returns
        -------
        FitResult
        """
        if model not in ("thevenin", "thevenin_soc"):
            raise NotImplementedError(
                f"Model {model!r} is not available; supported models are 'thevenin' and "
                "'thevenin_soc'."
            )
        if data is None:
            if self.data is None:
                raise ModelNotCalibratedError("No calibration data; call load_data() first.")
            calibration = self.data
        else:
            calibration = self._as_cycling_data(data, mapping, True, {})
        ocv = self._require_ocv()

        soc_source = "user"
        if initial_soc is None and "SOC0" not in parameters:
            initial_soc = self.initial_soc_from_rest(calibration)
            soc_source = "OCV lookup of initial rest voltage"

        if model == "thevenin_soc":
            if soc_breakpoints is None:
                raise ParameterError("soc_breakpoints are required for model='thevenin_soc'.")
            if initial_guess is not None and not isinstance(
                initial_guess, TheveninParameters | SOCDependentParameters
            ):
                raise ParameterError(
                    "For model='thevenin_soc', initial_guess must be a parameter object."
                )
            soc_guess = initial_guess if initial_guess is not None else self.parameters
            if isinstance(soc_guess, TemperatureDependentParameters):
                raise ParameterError(
                    "Select a temperature snapshot with at_temperature() before SOC fitting."
                )
            result = fit_thevenin_soc_dependent(
                calibration.time_s,
                calibration.current_a,
                calibration.voltage_v,
                ocv,
                self.nominal_capacity_ah,
                soc_breakpoints,
                initial_soc=initial_soc,  # type: ignore[arg-type]
                initial_soc_source=soc_source,
                parameters=parameters,
                initial_guess=soc_guess,
                bounds=bounds,
                current_interpolation=self.current_interpolation,
                rest_threshold_a=self.rest_threshold_a,
                initial_hysteresis=initial_hysteresis,
                temperature_c=calibration.temperature_c,
                **fit_options,
            )
        else:
            if isinstance(initial_guess, TheveninParameters | SOCDependentParameters):
                raise ParameterError("For model='thevenin', initial_guess must be a mapping.")
            guess: dict[str, float] = {}
            if isinstance(self.parameters, TheveninParameters):
                for symbol in self.parameters.symbols:
                    if symbol not in parameters:
                        guess[symbol] = self.parameters.get(symbol)
            guess.update(initial_guess or {})
            result = fit_thevenin(
                calibration.time_s,
                calibration.current_a,
                calibration.voltage_v,
                ocv,
                self.nominal_capacity_ah,
                parameters=parameters,
                initial_soc=initial_soc,
                initial_soc_source=soc_source,
                initial_guess=guess,
                bounds=bounds,
                current_interpolation=self.current_interpolation,
                rest_threshold_a=self.rest_threshold_a,
                initial_hysteresis=initial_hysteresis,
                temperature_c=calibration.temperature_c,
                **fit_options,
            )
        self.parameters = result.parameters
        self.fit_result = result
        self.calibration_history.append(result)
        self._calibration_hash = calibration.content_hash()
        temperature = calibration.temperature_c
        self._calibration_temperature_c = (
            float(np.nanmean(temperature))
            if temperature is not None and np.isfinite(temperature).any()
            else None
        )
        return result

    # ------------------------------------------------------------------ prediction
    def simulate(
        self,
        current: ArrayLike,
        time: ArrayLike,
        initial_soc: float,
        *,
        initial_polarization_v: float | ArrayLike = 0.0,
        initial_hysteresis: float = 0.0,
        on_limit: LimitAction = "warn",
        temperature_c: ArrayLike | None = None,
    ) -> SimulationResult:
        """Simulate a current profile [A, positive = discharge] at times ``time`` [s].

        ``initial_polarization_v`` is a pair for two RC branches; ``initial_hysteresis``
        is the hysteresis state in [-1, 1] (ignored without hysteresis);
        ``temperature_c`` [degC] is required for temperature-dependent parameters,
        Butler-Volmer charge transfer, and concentration overpotential.
        """
        return self.model.simulate(
            time,
            current,
            initial_soc,
            initial_polarization_v=initial_polarization_v,
            on_limit=on_limit,
            initial_hysteresis=initial_hysteresis,
            temperature_c=temperature_c,
        )

    def evaluate(
        self,
        data: DataSource,
        *,
        initial_soc: float | None = None,
        initial_hysteresis: float = 0.0,
        mapping: ColumnMapping | None = None,
        strict: bool = True,
        on_limit: LimitAction = "warn",
        **read_csv_kwargs: Any,
    ) -> EvaluationResult:
        """Predict the voltage of a dataset and compare it with the measurement.

        Use data **not** used for calibration to assess predictive accuracy. A warning is
        issued when the evaluation data are identical to the calibration data, or when
        the mean temperature differs from that of the calibration data by more than
        :data:`TEMPERATURE_MISMATCH_WARNING_C`.

        Parameters
        ----------
        data
            Evaluation data (CSV path, DataFrame or :class:`CyclingData`).
        initial_soc
            SOC at the first sample; inferred from a rest voltage if omitted.
        initial_hysteresis
            Hysteresis state at the first sample in [-1, 1] (ignored without hysteresis).
        mapping, strict, **read_csv_kwargs
            Import options when ``data`` is a path or DataFrame.
        on_limit
            Limit handling during simulation.

        Returns
        -------
        EvaluationResult
        """
        evaluation = self._as_cycling_data(data, mapping, strict, read_csv_kwargs)
        model = self.model
        soc_source = "user"
        if initial_soc is None:
            initial_soc = self.initial_soc_from_rest(evaluation)
            soc_source = "OCV lookup of initial rest voltage"

        same_data = self._calibration_hash is not None and (
            evaluation.content_hash() == self._calibration_hash
        )
        if same_data:
            warnings.warn(
                "Evaluation data are identical to the calibration data; the metrics measure "
                "goodness of fit, not predictive accuracy.",
                CellTwinWarning,
                stacklevel=2,
            )
        temperature = evaluation.temperature_c
        if (
            self._calibration_temperature_c is not None
            and temperature is not None
            and np.isfinite(temperature).any()
        ):
            difference = float(np.nanmean(temperature)) - self._calibration_temperature_c
            if abs(difference) > TEMPERATURE_MISMATCH_WARNING_C:
                warnings.warn(
                    f"Evaluation data are {difference:+.1f} degC from the calibration "
                    "temperature; the isothermal model's parameters may not apply.",
                    CellTwinWarning,
                    stacklevel=2,
                )

        temperature_input = None
        if getattr(model.parameters, "needs_temperature", False):
            temperature_input = evaluation.temperature_c
            if temperature_input is None or not np.all(np.isfinite(temperature_input)):
                raise ParameterError(
                    "These parameters (temperature-dependent, Butler-Volmer or concentration) "
                    "need a complete temperature_c column in the evaluation data."
                )
        simulation = model.simulate(
            evaluation.time_s,
            evaluation.current_a,
            initial_soc,
            on_limit=on_limit,
            initial_hysteresis=initial_hysteresis,
            temperature_c=temperature_input,
        )
        measured = evaluation.voltage_v[: len(simulation)]
        result = EvaluationResult(
            metrics=compute_error_metrics(measured, simulation.terminal_voltage_v),
            simulation=simulation,
            measured_voltage_v=measured,
            initial_soc=initial_soc,
            initial_soc_source=soc_source,
            data_source=evaluation.source,
            uses_calibration_data=same_data,
        )
        self.evaluations.append(result)
        return result

    # ------------------------------------------------------------------ state estimation
    @property
    def parameter_hash(self) -> str:
        """Identifier of the present parameter values, used by :attr:`history`."""
        from celltwin.core.persistence import parameter_hash

        return parameter_hash(self._require_parameters())

    def state_estimator(
        self, noise: EKFNoise | None = None, *, current_bias: bool = False
    ) -> ExtendedKalmanFilter:
        """Extended Kalman filter on the calibrated model, for online (sample-by-sample) use.

        Call :meth:`ExtendedKalmanFilter.reset` and then
        :meth:`ExtendedKalmanFilter.step` for each new measurement. With
        ``current_bias=True`` the current-sensor offset is estimated as a state.
        """
        return ExtendedKalmanFilter(
            self._require_parameters(),
            self._require_ocv(),
            noise,
            current_interpolation=self.current_interpolation,
            current_bias=current_bias,
        )

    def parameter_tracker(
        self,
        noise: EKFNoise | None = None,
        *,
        current_bias: bool = False,
        resistance: bool = True,
        capacity: bool = True,
        initial_hysteresis: float = 0.0,
    ) -> ParameterTracker:
        """State filter with online resistance and capacity estimation.

        Uses the default settings of
        :class:`~celltwin.estimation.resistance.ResistanceEstimator` and
        :class:`~celltwin.estimation.capacity.CapacityEstimator`; construct a
        :class:`~celltwin.estimation.parameter_tracking.ParameterTracker` directly to
        change them. ``initial_hysteresis`` is the hysteresis state at the first sample,
        used by the capacity estimator to correct rest voltages.
        """
        estimator = self.state_estimator(noise, current_bias=current_bias)
        return ParameterTracker(
            estimator,
            resistance=ResistanceEstimator() if resistance else None,
            capacity=(
                CapacityEstimator(
                    estimator.parameters,
                    estimator.ocv_curve,
                    initial_hysteresis=initial_hysteresis,
                    current_interpolation=estimator.current_interpolation,
                )
                if capacity
                else None
            ),
        )

    # ------------------------------------------------------------------ twin updates
    def update(
        self,
        data: DataSource,
        *,
        initial_soc: float,
        initial_soc_std: float,
        initial_soc_is_reference: bool = False,
        noise: EKFNoise | None = None,
        initial_hysteresis: float = 0.0,
        label: str | None = None,
        timestamp: str | None = None,
        min_rest_s: float = 600.0,
        capacity_forgetting: float = 1.0,
        mapping: ColumnMapping | None = None,
        strict: bool = True,
    ) -> tuple[HistoryRecord, ParameterTrackingResult]:
        """Ingest one new measurement record and append the estimates to :attr:`history`.

        The filter and the parameter estimators run over the record. The resistance
        estimate starts from the last one in the history made with the present
        parameters, and capacity segments accumulate across records. If the history
        has a baseline resistance factor for the present parameters, the filter is
        corrected by the factor relative to it; a baseline belonging to other
        parameters is ignored with a warning. The calibrated parameters are not
        changed; see :meth:`recalibrate`.

        ``capacity_forgetting`` (in (0, 1]) down-weights each older capacity segment by
        this factor. With the default of 1, segments from the cell's whole recorded
        life count equally, so the estimate lags behind a fading capacity.

        A record whose content is already in the history is refused. Each record starts
        its own time axis; no charge is counted between records.
        """
        record_data = self._as_cycling_data(data, mapping, strict, {})
        data_hash = record_data.content_hash()
        if self.history.contains(data_hash):
            raise ParameterError("This record is already in the history.")
        parameters, ocv = self._require_parameters(), self._require_ocv()
        model_hash = self.parameter_hash
        previous_std = self.history.latest("resistance_factor_std", model_hash=model_hash)
        previous = self.history.latest("resistance_factor", model_hash=model_hash)
        baseline = self.history.baseline_resistance_factor
        if baseline is not None and self.history.baseline_model_hash != model_hash:
            warnings.warn(
                "The resistance baseline belongs to other model parameters and is not applied.",
                CellTwinWarning,
                stacklevel=2,
            )
            baseline = None
        resistance = (
            ResistanceEstimator()
            if previous is None
            else ResistanceEstimator(
                initial_scale=previous,
                # the cell may have changed since the last record
                initial_std=max(previous_std or 0.0, RESISTANCE_STD_FLOOR),
            )
        )
        capacity = CapacityEstimator(
            parameters,
            ocv,
            min_rest_s=min_rest_s,
            initial_hysteresis=initial_hysteresis,
            current_interpolation=self.current_interpolation,
            previous_segments=self.history.capacity_segments,
            forgetting=capacity_forgetting,
        )
        tracker = ParameterTracker(
            self.state_estimator(noise),
            resistance=resistance,
            capacity=capacity,
            resistance_baseline=baseline,
        )
        temperature = record_data.temperature_c
        keywords: dict[str, Any] = {}
        if parameters.has_hysteresis:
            keywords["initial_hysteresis"] = initial_hysteresis
        result = tracker.run(
            record_data.time_s,
            record_data.current_a,
            record_data.voltage_v,
            initial_soc,
            initial_soc_std,
            temperature_c=temperature,
            initial_soc_is_reference=initial_soc_is_reference,
            **keywords,
        )
        time, current = record_data.time_s, record_data.current_a
        discharged = np.sum(np.clip(current[:-1], 0.0, None) * np.diff(time)) / 3600.0
        # an estimate stuck at the edge of the search range is not a measurement
        has_capacity = bool(result.capacity_segments) and not capacity.estimate().at_search_bound
        updates = result.n_resistance_updates
        record = HistoryRecord(
            data_hash=data_hash,
            model_hash=model_hash,
            label=label,
            timestamp=timestamp,
            duration_s=float(time[-1] - time[0]),
            discharge_throughput_ah=float(discharged),
            mean_temperature_c=(
                float(np.nanmean(temperature))
                if temperature is not None and np.isfinite(temperature).any()
                else None
            ),
            final_soc=float(result.soc[-1]),
            final_soc_std=float(result.soc_std[-1]),
            capacity_ah=float(result.capacity_ah[-1]) if has_capacity else None,
            capacity_std_ah=float(result.capacity_std_ah[-1]) if has_capacity else None,
            new_capacity_segments=len(result.capacity_segments)
            - len(self.history.capacity_segments),
            resistance_factor=float(result.resistance_scale[-1]) if updates else None,
            resistance_factor_std=float(result.resistance_scale_std[-1]) if updates else None,
            resistance_updates=updates,
        )
        self.history.records.append(record)
        self.history.capacity_segments = list(result.capacity_segments)
        return record, result

    def recalibrate(
        self,
        data: DataSource,
        validation_data: DataSource,
        *,
        initial_soc: float,
        validation_initial_soc: float,
        parameters: Sequence[str] = ("R0",),
        initial_hysteresis: float = 0.0,
        validation_initial_hysteresis: float | None = None,
        capacity_ah: float | None = None,
        min_improvement: float = 0.05,
        mapping: ColumnMapping | None = None,
    ) -> RecalibrationReport:
        """Refit chosen parameters on new data and adopt them only if they predict better.

        The candidate is fitted on ``data``, starting from the current parameters, and
        both parameter sets are evaluated on ``validation_data``, which must differ.
        The candidate replaces the model only if its validation RMSE is lower by at
        least ``min_improvement`` (a fraction). The previous parameters are kept in
        :attr:`model_versions` and restored by :meth:`rollback`.

        ``capacity_ah`` sets the capacity of the candidate, for example the latest
        estimate in :attr:`history`. SOC-tabulated parameters keep their breakpoints.
        Temperature-dependent parameter sets are not supported.
        """
        current = self._require_parameters()
        if isinstance(current, TemperatureDependentParameters):
            raise ParameterError(
                "Recalibration of temperature-dependent parameters is not supported."
            )
        ocv = self._require_ocv()
        calibration = self._as_cycling_data(data, mapping, True, {})
        validation = self._as_cycling_data(validation_data, mapping, True, {})
        if calibration.content_hash() == validation.content_hash():
            raise ParameterError("validation_data must differ from the calibration data.")
        if not 0.0 <= min_improvement < 1.0:
            raise ParameterError("min_improvement must lie in [0, 1).")
        capacity = float(current.capacity_ah if capacity_ah is None else capacity_ah)

        trial = DigitalTwin(
            capacity,
            self.chemistry,
            limits=self.limits,
            current_interpolation=self.current_interpolation,
            rest_threshold_a=self.rest_threshold_a,
        )
        trial.set_ocv_curve(ocv)
        starting = current.with_values(capacity_ah=capacity)
        trial.set_parameters(parameters=starting)
        keywords: dict[str, Any] = {}
        if isinstance(starting, SOCDependentParameters):
            keywords = {"model": "thevenin_soc", "soc_breakpoints": starting.soc_breakpoints}
        fit = trial.fit(
            calibration,
            parameters=parameters,
            initial_soc=initial_soc,
            initial_hysteresis=initial_hysteresis,
            **keywords,
        )

        def score(model_parameters: CircuitParameters) -> ErrorMetrics:
            trial.set_parameters(parameters=model_parameters)
            return trial.evaluate(
                validation,
                initial_soc=validation_initial_soc,
                initial_hysteresis=(
                    initial_hysteresis
                    if validation_initial_hysteresis is None
                    else validation_initial_hysteresis
                ),
                on_limit="ignore",
            ).metrics

        before, after = score(current), score(fit.parameters)
        adopted = bool(fit.success and after.rmse_v < (1.0 - min_improvement) * before.rmse_v)
        if adopted:
            self.model_versions.append(
                ModelVersion(
                    current,
                    self._calibration_hash,
                    self._calibration_temperature_c,
                    self.fit_result,
                )
            )
            self.parameters = fit.parameters
            self.fit_result = fit
            self.calibration_history.append(fit)
            self._calibration_hash = trial._calibration_hash
            self._calibration_temperature_c = trial._calibration_temperature_c
        return RecalibrationReport(adopted, before, after, fit.parameters, fit)

    def rollback(self) -> None:
        """Restore the parameters in use before the last adopted recalibration."""
        if not self.model_versions:
            raise ParameterError("There is no earlier model version.")
        version = self.model_versions.pop()
        self.parameters = version.parameters
        self.fit_result = version.fit_result
        self._calibration_hash = version.calibration_hash
        self._calibration_temperature_c = version.calibration_temperature_c

    def estimate_states(
        self,
        data: DataSource,
        *,
        initial_soc_std: float,
        initial_soc: float | None = None,
        noise: EKFNoise | None = None,
        mapping: ColumnMapping | None = None,
        strict: bool = True,
        initial_hysteresis: float = 0.0,
        hysteresis_std: float = 0.5,
        current_bias: bool = False,
        current_bias_std_a: float = 0.1,
        **read_csv_kwargs: Any,
    ) -> StateEstimationResult:
        """Estimate SOC and the other model states of a dataset with an extended Kalman filter.

        Parameters
        ----------
        data
            Measurements (CSV path, DataFrame or :class:`CyclingData`). Missing voltages
            are allowed (no update at those samples); time and current must be complete.
        initial_soc_std
            Standard deviation of the initial SOC guess (e.g. 0.2 if essentially unknown).
        initial_soc
            Initial SOC guess; inferred from a rest voltage at the first sample if omitted.
        noise
            Noise model (:class:`EKFNoise`); its ``voltage_std_v`` should reflect the
            model's voltage error on dynamic data.
        initial_hysteresis, hysteresis_std
            Prior of the hysteresis state (ignored without hysteresis).
        current_bias, current_bias_std_a
            Estimate the current-sensor offset as a state, with this prior standard
            deviation [A] around zero.
        mapping, strict, **read_csv_kwargs
            Import options when ``data`` is a path or DataFrame. Strict ingestion
            rejects missing voltage; ``strict=False`` reports it and allows the EKF
            to skip those updates. Missing time/current still prevent estimation.
        """
        dataset = self._as_cycling_data(data, mapping, strict, read_csv_kwargs)
        if initial_soc is None:
            initial_soc = self.initial_soc_from_rest(dataset)
        estimator = self.state_estimator(noise, current_bias=current_bias)
        temperature = dataset.temperature_c if estimator.needs_temperature else None
        result = estimator.run(
            dataset.time_s,
            dataset.current_a,
            dataset.voltage_v,
            initial_soc,
            initial_soc_std,
            temperature_c=temperature,
            initial_hysteresis=initial_hysteresis,
            hysteresis_std=hysteresis_std,
            current_bias_std_a=current_bias_std_a,
        )
        self.state_estimates.append(result)
        return result

    # ------------------------------------------------------------------ reporting
    def plot_results(self) -> list[Figure]:
        """Plot measured vs simulated voltage for the latest fit and evaluation.

        Returns
        -------
        list of matplotlib.figure.Figure
            Calibration figure first (if a fit exists), then the latest evaluation.
        """
        from celltwin.visualization.plots import plot_voltage_comparison

        figures = []
        if self.fit_result is not None:
            fit = self.fit_result
            figures.append(
                plot_voltage_comparison(
                    fit.simulation.time_s,
                    fit.measured_voltage_v,
                    fit.simulation.terminal_voltage_v,
                    title="Calibration: measured vs fitted voltage",
                )
            )
        if self.evaluations:
            evaluation = self.evaluations[-1]
            label = "goodness of fit" if evaluation.uses_calibration_data else "prediction"
            figures.append(
                plot_voltage_comparison(
                    evaluation.simulation.time_s,
                    evaluation.measured_voltage_v,
                    evaluation.simulation.terminal_voltage_v,
                    title=f"Validation ({label}): measured vs simulated voltage",
                )
            )
        if not figures:
            raise ModelNotCalibratedError("Nothing to plot; call fit() and/or evaluate() first.")
        return figures

    def summary(self) -> str:
        """Description of the cell, model state and latest results."""
        lines = [
            f"DigitalTwin {self.name or ''}".rstrip()
            + f" | chemistry: {self.chemistry or 'unspecified'} | "
            f"capacity: {self.nominal_capacity_ah:g} Ah",
            f"  OCV curve: {self.ocv_curve!r}" if self.ocv_curve else "  OCV curve: not set",
        ]
        p = self.parameters
        if isinstance(p, TheveninParameters):
            text = (
                f"  parameters ({p.n_rc}RC): R0 = {p.r0_ohm:.5g} Ohm, R1 = {p.r1_ohm:.5g} Ohm, "
                f"C1 = {p.c1_farad:.5g} F (tau1 = {p.tau1_s:.4g} s)"
            )
            if p.r2_ohm is not None:
                text += (
                    f", R2 = {p.r2_ohm:.5g} Ohm, C2 = {p.c2_farad:.5g} F (tau2 = {p.tau2_s:.4g} s)"
                )
            lines.append(text)
        elif isinstance(p, SOCDependentParameters):
            lines.append(
                f"  parameters: SOC-dependent, {p.soc_breakpoints.size} breakpoints "
                f"(SOC {p.soc_breakpoints[0]:g}-{p.soc_breakpoints[-1]:g}); "
                f"R0 {1e3 * np.min(p.r0_ohm):.4g}-{1e3 * np.max(p.r0_ohm):.4g} mOhm, "
                f"R1 {1e3 * np.min(p.r1_ohm):.4g}-{1e3 * np.max(p.r1_ohm):.4g} mOhm, "
                f"tau1 {np.min(p.tau1_s):.4g}-{np.max(p.tau1_s):.4g} s"
                + (
                    f", tau2 {np.min(p.tau2_s):.4g}-{np.max(p.tau2_s):.4g} s"
                    if p.tau2_s is not None
                    else ""
                )
            )
        elif isinstance(p, TemperatureDependentParameters):
            lines.append(f"  parameters: {p!r}")
        else:
            lines.append("  parameters: not set")
        if isinstance(p, TheveninParameters | SOCDependentParameters) and p.has_hysteresis:
            lines.append(
                f"  hysteresis: M = {1e3 * p.hysteresis_v:.4g} mV, "  # type: ignore[operator]
                f"gamma = {p.hysteresis_rate:.4g}"
            )
        if self.evaluations:
            lines.append("  latest evaluation: " + str(self.evaluations[-1].metrics))
        if len(self.history) or self.model_versions:
            lines.append(
                f"  history: {len(self.history)} records; {len(self.model_versions)} earlier "
                "model versions"
            )
        lines.append(
            "  status: states can be estimated online (EKF); capacity and fast resistance "
            "can be tracked; circuit parameters change only through recalibrate(); thermal "
            "and ageing models are not part of the twin"
        )
        return "\n".join(lines)
