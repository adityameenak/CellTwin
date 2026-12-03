"""Public API surface and persistence of the thermal and ageing parameters."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

import celltwin
from celltwin import AgeingParameters, ThermalParameters
from celltwin.exceptions import ModelFormatError

THERMAL = ThermalParameters(45.0, 8.0)
TABLED = ThermalParameters(45.0, 8.0, (1e-4, -2e-4, 5e-5), (0.0, 0.5, 1.0))
AGEING = AgeingParameters(
    calendar_rate=1e-3, cycle_rate=2e-4, cycle_exponent=0.7, calendar_soc_coefficient=0.4
)
SAVED = [THERMAL, TABLED, ThermalParameters(np.float64(45.0), 8, np.float32(0.5)), AGEING]


@pytest.mark.parametrize("parameters", SAVED, ids=["thermal", "table", "numpy", "ageing"])
def test_parameters_round_trip(tmp_path, parameters):
    path = parameters.save(tmp_path / "p.json")
    restored = type(parameters).load(path)
    assert restored == parameters
    document = json.loads(path.read_text())
    assert document["schema_version"] == 1
    assert document["celltwin_version"] == celltwin.__version__


def test_saving_does_not_overwrite_unless_asked(tmp_path):
    path = THERMAL.save(tmp_path / "p.json")
    with pytest.raises(FileExistsError):
        TABLED.save(path)
    TABLED.save(path, overwrite=True)
    assert ThermalParameters.load(path) == TABLED


def _change(path: Path, **changes: object) -> None:
    document = json.loads(path.read_text())
    document.update(changes)
    path.write_text(json.dumps(document))


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"format": "celltwin.model"},
        {"extra": 1},
        {"values": {"heat_capacity_j_per_k": 45.0}},
        {"values": None},
    ],
)
def test_damaged_documents_are_rejected(tmp_path, changes):
    path = THERMAL.save(tmp_path / "p.json")
    _change(path, **changes)
    with pytest.raises(ModelFormatError):
        ThermalParameters.load(path)


@pytest.mark.parametrize("value", [-1.0, 0.0, "45", True, None])
def test_invalid_values_are_rejected(tmp_path, value):
    path = THERMAL.save(tmp_path / "p.json")
    values = json.loads(path.read_text())["values"]
    values["heat_capacity_j_per_k"] = value
    _change(path, values=values)
    with pytest.raises(ModelFormatError):
        ThermalParameters.load(path)


def test_one_kind_of_document_does_not_load_as_another(tmp_path):
    with pytest.raises(ModelFormatError):
        AgeingParameters.load(THERMAL.save(tmp_path / "t.json"))


@pytest.mark.parametrize(
    "module",
    [
        "celltwin",
        "celltwin.core",
        "celltwin.data",
        "celltwin.models",
        "celltwin.estimation",
        "celltwin.visualization",
    ],
)
def test_every_exported_name_exists(module):
    imported = importlib.import_module(module)
    assert len(set(imported.__all__)) == len(imported.__all__)
    for name in imported.__all__:
        assert hasattr(imported, name), name


def test_types_returned_by_the_workflow_are_exported():
    from celltwin import core

    for name in ("CellHistory", "HistoryRecord", "ModelVersion", "RecalibrationReport"):
        assert name in core.__all__
        assert name in celltwin.__all__


def test_api_reference_covers_every_public_module():
    root = Path(__file__).resolve().parents[1]
    reference = root / "docs" / "api.md"
    source = root / "src" / "celltwin"
    if not (reference.exists() and source.exists()):
        pytest.skip("needs the source checkout")
    internal = {"core.persistence", "estimation.checkpoint", "utils.arrays"}
    modules = {
        ".".join(path.relative_to(source).with_suffix("").parts)
        for path in source.rglob("*.py")
        if path.name != "__init__.py"
    }
    text = reference.read_text()
    missing = sorted(m for m in modules - internal if f"::: celltwin.{m}\n" not in text + "\n")
    assert not missing
