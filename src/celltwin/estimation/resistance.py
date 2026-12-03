r"""Online resistance estimation from voltage changes over short windows.

Method
------
Over a short window, a change of current moves the terminal voltage by the
instantaneous overpotential of the model, :math:`g(I) = R_0 I + \eta_{ct}(I)` (ohmic
drop plus the Butler-Volmer term, SOC and temperature dependence included), while the
open-circuit voltage, polarization and most of the model error barely change. With the
model predicting every other contribution, the unexplained part of the voltage change
between the two ends of the window is

.. math::

    y = \Delta V - \Delta \hat V_{\text{other}} = s\,x + e,
    \qquad x = -\Delta g

where :math:`s` is the factor by which the cell's fast resistance differs from the
model's. :math:`s` is a slow random walk estimated by a scalar Kalman filter
(recursive least squares with drift). Only windows with a current change of at least
``min_current_step_a`` carry information, and only if the current has already held
its new level for ``settle_s`` at the end of the window (within 20 % of the change).
Successive windows do not overlap.

Why a window and why both terms
-------------------------------
Testers and cells do not respond within one sample: in the 0.1 s drive cycles of the
LG HG2 dataset the voltage follows a current step over several samples, so differences
of consecutive samples understate the resistance, and a window ending at the step
itself misses most of it. The defaults are a 1 s window with 0.5 s of settling. At
that time scale the ohmic and charge-transfer drops cannot be separated, so they are scaled
together.

Interpretation
--------------
The estimate is the resistance *seen at the window length*, relative to the model.
Compare estimates only between records sampled alike and processed with the same
window. Data sampled more coarsely than ``max_window_s`` give no information. The
reported standard deviation assumes independent errors :math:`e`; model error is
correlated, so it understates the real uncertainty.
"""

from __future__ import annotations

import math

import numpy as np

from celltwin.exceptions import ParameterError

SCALE_BOUNDS = (0.05, 20.0)
"""The resistance factor is kept within these bounds."""


class ResistanceEstimator:
    """Scalar recursive estimator of the resistance factor.

    Parameters
    ----------
    initial_scale, initial_std
        Prior of the factor (1 = the calibrated resistance).
    scale_rate
        Random-walk intensity [1/sqrt(s)]; larger values follow changes faster and are
        noisier.
    voltage_step_std_v
        Standard deviation of the unexplained voltage change [V].
    min_current_step_a
        Smallest current change across a window that is used.
    window_s, max_window_s
        Shortest and longest time between the two samples of a window [s].
    settle_s
        Time before the end of a window during which the current must be settled [s].
    """

    def __init__(
        self,
        *,
        initial_scale: float = 1.0,
        initial_std: float = 0.3,
        scale_rate: float = 1e-4,
        voltage_step_std_v: float = 0.005,
        min_current_step_a: float = 0.5,
        window_s: float = 1.0,
        max_window_s: float = 1.5,
        settle_s: float = 0.5,
    ) -> None:
        for name, value in (
            ("initial_scale", initial_scale),
            ("voltage_step_std_v", voltage_step_std_v),
            ("max_window_s", max_window_s),
        ):
            if not (np.isfinite(value) and value > 0.0):
                raise ParameterError(f"{name} must be positive and finite.")
        for name, value in (
            ("initial_std", initial_std),
            ("scale_rate", scale_rate),
            ("min_current_step_a", min_current_step_a),
            ("window_s", window_s),
            ("settle_s", settle_s),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ParameterError(f"{name} must be non-negative and finite.")
        if window_s > max_window_s:
            raise ParameterError("window_s must not exceed max_window_s.")
        if settle_s > window_s:
            raise ParameterError("settle_s must not exceed window_s.")
        self.initial_scale = initial_scale
        self.initial_std = initial_std
        self.scale_rate = scale_rate
        self.voltage_step_std_v = voltage_step_std_v
        self.min_current_step_a = min_current_step_a
        self.window_s = window_s
        self.max_window_s = max_window_s
        self.settle_s = settle_s
        self.reset()

    def reset(self) -> None:
        """Return to the prior."""
        self.scale = self.initial_scale
        self.variance = self.initial_std**2
        self.n_updates = 0

    @property
    def std(self) -> float:
        """Standard deviation of the factor (see the module notes)."""
        return math.sqrt(max(self.variance, 0.0))

    def predict(self, elapsed_s: float) -> None:
        """Let the uncertainty grow over ``elapsed_s`` seconds."""
        if not (np.isfinite(elapsed_s) and elapsed_s >= 0.0):
            raise ParameterError("elapsed_s must be non-negative and finite.")
        self.variance += self.scale_rate**2 * elapsed_s

    def update(self, voltage_change_v: float, regressor_v: float) -> None:
        """Use one observation ``voltage_change_v = scale * regressor_v + error``."""
        if not (np.isfinite(voltage_change_v) and np.isfinite(regressor_v)):
            raise ParameterError("The observation must be finite.")
        s = regressor_v**2 * self.variance + self.voltage_step_std_v**2
        gain = self.variance * regressor_v / s
        scale = self.scale + gain * (voltage_change_v - regressor_v * self.scale)
        self.scale = min(max(scale, SCALE_BOUNDS[0]), SCALE_BOUNDS[1])
        self.variance *= 1.0 - gain * regressor_v
        self.n_updates += 1
