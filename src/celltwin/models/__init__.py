"""Battery models: open-circuit voltage curves and equivalent-circuit models."""

from celltwin.models.degradation import (
    AgeingParameters,
    AgeingTrajectory,
    UsageProfile,
    aged_parameters,
    simulate_ageing,
)
from celltwin.models.electrical import (
    CHARGE_TRANSFER_SYMBOLS,
    CIRCUIT_SYMBOLS,
    CONCENTRATION_SYMBOLS,
    HYSTERESIS_SYMBOLS,
    CircuitParameters,
    CircuitValues,
    LimitEvent,
    OperatingLimits,
    SimulationResult,
    SOCDependentParameters,
    TheveninModel,
    TheveninParameters,
    charge_transfer_overpotential,
    concentration_overpotential,
    integrate_diffusion_state,
)
from celltwin.models.electrochemical import (
    ElectrochemicalModel,
    ElectrochemicalParameters,
    ElectrochemicalResult,
    StoichiometryWindow,
)
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import (
    GAS_CONSTANT,
    TemperatureDependentParameters,
    TemperatureValues,
)
from celltwin.models.thermal import (
    ElectroThermalModel,
    ElectroThermalResult,
    ThermalParameters,
    heat_generation_w,
    simulate_temperature,
)

__all__ = [
    "CHARGE_TRANSFER_SYMBOLS",
    "CIRCUIT_SYMBOLS",
    "CONCENTRATION_SYMBOLS",
    "GAS_CONSTANT",
    "HYSTERESIS_SYMBOLS",
    "AgeingParameters",
    "AgeingTrajectory",
    "CircuitParameters",
    "CircuitValues",
    "ElectroThermalModel",
    "ElectroThermalResult",
    "ElectrochemicalModel",
    "ElectrochemicalParameters",
    "ElectrochemicalResult",
    "LimitEvent",
    "OCVCurve",
    "OperatingLimits",
    "SOCDependentParameters",
    "SimulationResult",
    "StoichiometryWindow",
    "TemperatureDependentParameters",
    "TemperatureValues",
    "ThermalParameters",
    "TheveninModel",
    "TheveninParameters",
    "UsageProfile",
    "aged_parameters",
    "charge_transfer_overpotential",
    "concentration_overpotential",
    "heat_generation_w",
    "integrate_diffusion_state",
    "simulate_ageing",
    "simulate_temperature",
]
