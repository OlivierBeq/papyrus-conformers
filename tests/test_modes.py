# -*- coding: utf-8 -*-

import numpy as np
import pytest
from rdkit import Chem

from papyrus_conformers import (
    ConformerGenerationError,
    add_hydrogens,
    compilation,
    generate_3d,
    generator,
    kernels,
    minimize,
)
from papyrus_conformers.conversion import convert, get_coordinates
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.perception import Perception

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1CCC[C@H]1c1cccnc1",
    "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)NCC1CCCCCCCCCCC1",
    "CC(C)(C)c1ccccc1-c1ccccc1C(C)(C)C",
]


@pytest.fixture
def not_compiled(monkeypatch):
    monkeypatch.setattr(compilation, "_is_ready", lambda function, signature: False)
    monkeypatch.setattr(compilation, "_interpreted_time", 0.0)


def positions(mol):
    return mol.GetConformer().GetPositions()


def energy(mol):
    graph = convert(mol)
    graph.coords = get_coordinates(mol)
    Perception(graph)
    field, x = ForceField(graph), np.array(graph.coords)
    terms = field.bonds, field.angles, field.torsions, field.radii, field.flags
    return kernels.total_energy(x, field.active, *terms, np.zeros_like(x))


@pytest.mark.parametrize("smiles", SMILES)
def test_fast(smiles):
    mol = Chem.MolFromSmiles(smiles)
    exact, fast = (generate_3d(mol, add_hs=True, fast=value) for value in (False, True))
    assert np.array_equal(positions(fast), positions(generate_3d(mol, add_hs=True, fast=True)))
    Chem.AssignStereochemistryFrom3D(fast)
    assert Chem.FindMolChiralCenters(fast) == Chem.FindMolChiralCenters(exact)
    assert energy(minimize(exact, fast=True)) < min(energy(minimize(exact)) + 2.0, energy(exact))


def test_fast_overlap():
    mol = generate_3d(Chem.MolFromSmiles("CCCCCCCO"), add_hs=True)
    points = positions(mol)
    points[6] = points[0] + 1e-4
    mol.GetConformer().SetPositions(points)
    assert energy(minimize(mol, fast=True)) < 20.0


def test_not_compiled(not_compiled, monkeypatch):
    mol = Chem.MolFromSmiles("CN1CCC1C=O")
    result = generate_3d(mol, add_hs=True, use_hs=True)
    results = result, minimize(result, 20), add_hydrogens(generate_3d(mol))
    assert 0.0 < compilation._interpreted_time < compilation.KERNEL_TIME
    monkeypatch.undo()
    result = generate_3d(mol, add_hs=True, use_hs=True)
    expected = result, minimize(result, 20), add_hydrogens(generate_3d(mol))
    for first, second in zip(results, expected, strict=True):
        assert np.array_equal(positions(first), positions(second))


def test_interpreted_trigonometry(monkeypatch):
    compilation._interpreted_kernels.cache_clear()
    monkeypatch.setattr(compilation.trigonometry, "INTEL", None)
    assert compilation._interpreted_kernels()["sine"](1.0) == pytest.approx(np.sin(1.0), rel=1e-15)
    compilation._interpreted_kernels.cache_clear()


@pytest.mark.parametrize(("size", "is_compiled"), [(3, False), (4, True)])
def test_batch(not_compiled, monkeypatch, size, is_compiled):
    calls = []
    monkeypatch.setattr(compilation, "BATCH", 4)
    compilation.process([Chem.MolFromSmiles("C")] * size, ["read"], lambda mol, compiled: calls.append(compiled))
    assert calls == [is_compiled] * size


def test_small_batch(not_compiled):
    generate_3d([Chem.MolFromSmiles("C")] * compilation.SMALL_BATCH)
    assert compilation._interpreted_time == compilation.KERNEL_TIME


def test_failures():
    mols = [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("[Rf]"), Chem.MolFromSmiles("CC")]
    results = generate_3d(iter(mols), add_hs=True)
    assert [mol is None for mol in results] == [False, True, True, False]
    assert np.array_equal(positions(results[0]), positions(generate_3d(mols[0], add_hs=True)))
    assert [mol is None for mol in minimize(results)] == [False, True, True, False]
    assert add_hydrogens([]) == []


def test_division_by_zero(not_compiled, monkeypatch):
    monkeypatch.setattr(generator, "build_coordinates", lambda graph, random: 1 / 0)
    with pytest.raises(ConformerGenerationError, match="finite"):
        generate_3d(Chem.MolFromSmiles("CC"))


def test_cache_without_index():
    assert not compilation._is_cached(len, ())
