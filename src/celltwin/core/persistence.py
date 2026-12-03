"""Versioned JSON model snapshots (no executable objects or experimental records).

The schema version is independent of the package version. Version 1 preserves a
model for prediction and creating a new estimator, not an in-progress EKF session.
The same file rules apply to the smaller documents holding thermal, ageing and
electrochemical settings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from celltwin.exceptions import ModelFormatError
from celltwin.models.electrical import OperatingLimits, SOCDependentParameters, TheveninParameters
from celltwin.models.ocv import OCVCurve
from celltwin.models.temperature import TemperatureDependentParameters

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from celltwin.core.twin import DigitalTwin

Parameters = TheveninParameters | SOCDependentParameters | TemperatureDependentParameters
SCHEMA_VERSION = 1
COMPONENT_SCHEMA_VERSION = 1
_T = TypeVar("_T")
_D = TypeVar("_D", bound="DataclassInstance")


def _object(value: Any, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ModelFormatError(f"Expected an object with exactly these fields: {sorted(keys)}.")
    return value


def _finite_numbers(value: Any) -> None:
    """Reject booleans, non-finite numbers and non-JSON values at the boundary."""
    if value is None or isinstance(value, str):
        return
    if isinstance(value, bool):
        raise ModelFormatError("Boolean values are not supported in model documents.")
    if isinstance(value, int | float):
        if not math.isfinite(value):
            raise ModelFormatError("Model numbers must be finite.")
    elif isinstance(value, list):
        for item in value:
            _finite_numbers(item)
    elif isinstance(value, dict):
        for item in value.values():
            _finite_numbers(item)
    else:
        raise ModelFormatError(f"Unsupported value type: {type(value).__name__}.")


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelFormatError("Expected a number, not a string or boolean.")
    return float(value)


def _text(value: Any, *, nullable: bool = True) -> str | None:
    if isinstance(value, str) or (nullable and value is None):
        return value
    raise ModelFormatError("Expected a string" + (" or null." if nullable else "."))


def _parameter_document(parameters: Parameters) -> dict[str, Any]:
    if isinstance(parameters, TemperatureDependentParameters):
        return {
            "kind": "temperature",
            "temperatures_c": parameters.temperatures_c.tolist(),
            "parameter_sets": [_parameter_document(p) for p in parameters.parameter_sets],
        }
    return {
        "kind": "constant" if isinstance(parameters, TheveninParameters) else "soc",
        "values": parameters.to_dict(),
    }


def parameter_hash(parameters: Parameters) -> str:
    """SHA-256 digest identifying a parameter set by its values."""
    payload = json.dumps(_parameter_document(parameters), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _numeric_tree(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            _numeric_tree(item)
    else:
        _number(value)


def _parameters(document: Any, *, allow_temperature: bool = True) -> Parameters:
    if not isinstance(document, dict):
        raise ModelFormatError("Parameters must be an object.")
    kind = document.get("kind")
    if kind == "temperature" and allow_temperature:
        _object(document, {"kind", "temperatures_c", "parameter_sets"})
        _numeric_tree(document["temperatures_c"])
        if not isinstance(document["parameter_sets"], list):
            raise ModelFormatError("parameter_sets must be a list.")
        sets = [_parameters(p, allow_temperature=False) for p in document["parameter_sets"]]
        # Nested temperature models are rejected above; constructors enforce matching structure.
        return TemperatureDependentParameters(document["temperatures_c"], sets)  # type: ignore[arg-type]
    if kind not in ("constant", "soc"):
        raise ModelFormatError(f"Unsupported parameter kind: {kind!r}.")
    _object(document, {"kind", "values"})
    cls = TheveninParameters if kind == "constant" else SOCDependentParameters
    values = _object(document["values"], {f.name for f in fields(cls)})
    for value in values.values():
        if value is not None:
            _numeric_tree(value)
    return cls.from_dict(values)


def _ocv_document(ocv: OCVCurve) -> dict[str, Any]:
    return {
        "soc": ocv.soc.tolist(),
        "voltage_v": ocv.voltage_v.tolist(),
        "interpolation": ocv.interpolation,
        "name": ocv.name,
    }


def _restore_ocv(document: Any) -> OCVCurve:
    ocv = _object(document, {"soc", "voltage_v", "interpolation", "name"})
    _numeric_tree(ocv["soc"])
    _numeric_tree(ocv["voltage_v"])
    return OCVCurve(
        ocv["soc"], ocv["voltage_v"], interpolation=ocv["interpolation"], name=_text(ocv["name"])
    )


def _document(cell: DigitalTwin) -> dict[str, Any]:
    from celltwin import __version__

    ocv = cell._require_ocv()
    return {
        "format": "celltwin.model",
        "schema_version": SCHEMA_VERSION,
        "celltwin_version": __version__,
        "current_sign_convention": "discharge_positive",
        "cell": {
            "name": cell.name,
            "chemistry": cell.chemistry,
            "nominal_capacity_ah": cell.nominal_capacity_ah,
        },
        "settings": {
            "current_interpolation": cell.current_interpolation,
            "rest_threshold_a": cell.rest_threshold_a,
            "limits": asdict(cell.limits),
        },
        "ocv": _ocv_document(ocv),
        "parameters": _parameter_document(cell._require_parameters()),
        "calibration": {
            "data_hash": cell._calibration_hash,
            "temperature_c": cell._calibration_temperature_c,
        },
    }


def _restore(document: Any) -> DigitalTwin:
    from celltwin.core.twin import DigitalTwin

    _finite_numbers(document)
    doc = _object(
        document,
        {
            "format",
            "schema_version",
            "celltwin_version",
            "current_sign_convention",
            "cell",
            "settings",
            "ocv",
            "parameters",
            "calibration",
        },
    )
    if doc["format"] != "celltwin.model":
        raise ModelFormatError("Not a CellTwin model document.")
    if type(doc["schema_version"]) is not int or doc["schema_version"] != SCHEMA_VERSION:
        raise ModelFormatError(f"Unsupported schema_version: {doc['schema_version']!r}.")
    if doc["current_sign_convention"] != "discharge_positive":
        raise ModelFormatError("Saved models must use discharge_positive current.")
    _text(doc["celltwin_version"], nullable=False)
    cell = _object(doc["cell"], {"name", "chemistry", "nominal_capacity_ah"})
    settings = _object(doc["settings"], {"current_interpolation", "rest_threshold_a", "limits"})
    limits = _object(settings["limits"], {f.name for f in fields(OperatingLimits)})
    for value in limits.values():
        if value is not None:
            _number(value)
    restored = DigitalTwin(
        _number(cell["nominal_capacity_ah"]),
        _text(cell["chemistry"]),
        name=_text(cell["name"]),
        limits=OperatingLimits(**limits),
        current_interpolation=settings["current_interpolation"],
        rest_threshold_a=_number(settings["rest_threshold_a"]),
    )
    restored.set_ocv_curve(_restore_ocv(doc["ocv"]))
    restored.set_parameters(parameters=_parameters(doc["parameters"]))
    calibration = _object(doc["calibration"], {"data_hash", "temperature_c"})
    restored._calibration_hash = _text(calibration["data_hash"])
    temperature = calibration["temperature_c"]
    restored._calibration_temperature_c = None if temperature is None else _number(temperature)
    return restored


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ModelFormatError(f"Duplicate JSON field: {key!r}.")
        result[key] = value
    return result


def load_model(path: str | Path) -> DigitalTwin:
    """Load and validate a schema-v1 JSON model; filesystem errors propagate unchanged."""
    try:
        document = _read_json(path)
        return _restore(document)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Invalid CellTwin model: {error}") from error


def save_model(cell: DigitalTwin, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically save a validated model; refuse overwriting unless explicitly requested."""
    path = Path(path)
    document = _document(cell)
    try:
        _restore(document)
        payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Cannot save invalid model: {error}") from error
    return _write_json(payload, path, overwrite=overwrite)


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _write_json(payload: str, path: Path, *, overwrite: bool = False) -> Path:
    # Use a sibling temporary file so publication stays on the same filesystem.
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)  # atomic create; fails if another writer got there first
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


# ------------------------------------------------------------------ smaller documents
def _plain(value: Any) -> Any:
    """NumPy scalars, arrays and tuples as the types JSON holds."""
    if isinstance(value, dict):
        return {name: _plain(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    return value


def _body(document: Any, format_name: str, keys: set[str]) -> dict[str, Any]:
    _finite_numbers(document)
    doc = _object(document, {"format", "schema_version", "celltwin_version"} | keys)
    if doc["format"] != format_name:
        raise ModelFormatError(f"Not a {format_name} document.")
    version = doc["schema_version"]
    if type(version) is not int or version != COMPONENT_SCHEMA_VERSION:
        raise ModelFormatError(f"Unsupported schema_version: {version!r}.")
    _text(doc["celltwin_version"], nullable=False)
    return {name: doc[name] for name in keys}


def save_document(
    format_name: str,
    body: dict[str, Any],
    restore: Callable[[dict[str, Any]], object],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save ``body``, after checking that ``restore`` accepts it."""
    from celltwin import __version__

    document = {
        "format": format_name,
        "schema_version": COMPONENT_SCHEMA_VERSION,
        "celltwin_version": __version__,
        **_plain(body),
    }
    try:
        restore(_body(document, format_name, set(body)))
        payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Cannot save invalid {format_name}: {error}") from error
    return _write_json(payload, Path(path), overwrite=overwrite)


def load_document(
    format_name: str,
    keys: set[str],
    restore: Callable[[dict[str, Any]], _T],
    path: str | Path,
) -> _T:
    """Read a document written by :func:`save_document`."""
    try:
        return restore(_body(_read_json(path), format_name, keys))
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        if isinstance(error, ModelFormatError):
            raise
        raise ModelFormatError(f"Invalid {format_name}: {error}") from error


def _dataclass_restorer(cls: type[_D]) -> Callable[[dict[str, Any]], _D]:
    def restore(body: dict[str, Any]) -> _D:
        values = _object(body["values"], {f.name for f in fields(cls)})
        for value in values.values():
            if value is not None:
                _numeric_tree(value)
        return cls(**values)

    return restore


def save_values(
    parameters: DataclassInstance, format_name: str, path: str | Path, *, overwrite: bool
) -> Path:
    """Save a dataclass of numbers."""
    return save_document(
        format_name,
        {"values": asdict(parameters)},
        _dataclass_restorer(type(parameters)),
        path,
        overwrite=overwrite,
    )


def load_values(cls: type[_D], format_name: str, path: str | Path) -> _D:
    """Read a dataclass saved by :func:`save_values`."""
    return load_document(format_name, {"values"}, _dataclass_restorer(cls), path)
