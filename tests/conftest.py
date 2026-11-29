"""Shared fixtures. All data used in the test suite are synthetic."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from celltwin.data.synthetic import (
    REFERENCE_PARAMETERS,
    generate_dynamic_dataset,
    generate_hppc_dataset,
    synthetic_ocv_curve,
)
from celltwin.exceptions import CellTwinWarning
from celltwin.models import OCVCurve, TheveninParameters


@pytest.fixture
def linear_ocv() -> OCVCurve:
    """OCV rising linearly from 3.0 V (SOC 0) to 4.2 V (SOC 1)."""
    return OCVCurve([0.0, 1.0], [3.0, 4.2], interpolation="linear")


@pytest.fixture
def flat_ocv() -> OCVCurve:
    """Constant 3.7 V OCV (isolates the RC dynamics from SOC effects)."""
    with pytest.warns(CellTwinWarning, match="not strictly increasing"):
        return OCVCurve([0.0, 1.0], [3.7, 3.7], interpolation="linear")


@pytest.fixture
def params() -> TheveninParameters:
    return TheveninParameters(r0_ohm=0.02, r1_ohm=0.015, c1_farad=1000.0, capacity_ah=2.5)


@pytest.fixture(scope="session")
def reference_ocv() -> OCVCurve:
    return synthetic_ocv_curve()


@pytest.fixture(scope="session")
def hppc_noise_free():
    return generate_hppc_dataset(voltage_noise_std_v=0.0)


@pytest.fixture(scope="session")
def hppc_noisy():
    return generate_hppc_dataset(voltage_noise_std_v=1e-3, seed=0)


@pytest.fixture(scope="session")
def dynamic_noisy():
    return generate_dynamic_dataset(voltage_noise_std_v=1e-3, seed=1)


@pytest.fixture(scope="session")
def true_params() -> TheveninParameters:
    return REFERENCE_PARAMETERS


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
