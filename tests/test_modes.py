# -*- coding: utf-8 -*-

from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from papyrus_conformers import (
    ConformerGenerationError,
    add_hydrogens,
    caching,
    compilation,
    generate_3d,
    generator,
    kernels,
    minimize,
    precompile,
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
    monkeypatch.setattr(compilation, "_spent", dict.fromkeys(compilation.KERNELS, 0.0))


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


@pytest.mark.parametrize("is_interpreted", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("smiles", ["CN1CCC1C=O", "C[C@H](F)C#N", "C1=CC2CC1C2"])
def test_not_compiled(not_compiled, monkeypatch, smiles, fast, is_interpreted):
    def run():
        result = generate_3d(mol, add_hs=True, use_hs=True, fast=fast)
        return result, minimize(result, 20, fast=fast), add_hydrogens(generate_3d(mol, fast=fast))

    mol = Chem.MolFromSmiles(smiles)
    monkeypatch.setattr(compilation, "_spent", dict.fromkeys(compilation.KERNELS, -1e9 if is_interpreted else 1e9))
    results = run()
    assert (compilation._spent["settle" if fast else "descend"] not in (-1e9, 1e9)) == is_interpreted
    monkeypatch.undo()
    for first, second in zip(results, run(), strict=True):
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
    generate_3d([Chem.MolFromSmiles("C")] * 8)
    spent = compilation._spent
    assert spent["descend"] == spent["settle"] >= compilation.KERNELS["descend"][1]
    assert spent["settle"] < compilation.KERNELS["settle"][1]


def test_failures():
    mols = [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("[Rf]"), Chem.MolFromSmiles("CC")]
    results = generate_3d(iter(mols), add_hs=True)
    assert [mol is None for mol in results] == [False, True, True, False]
    assert np.array_equal(positions(results[0]), positions(generate_3d(mols[0], add_hs=True)))
    assert [mol is None for mol in minimize(results)] == [False, True, True, False]
    assert add_hydrogens([]) == []


def test_unexpected_errors(caplog):
    mols = [Chem.MolFromSmiles("CCO"), "CCO", 1, Chem.MolFromSmiles("CC")]
    assert [mol is None for mol in generate_3d(mols)] == [False, True, True, False]
    assert [record.message for record in caplog.records] == [f"Could not process molecule {i}" for i in (1, 2)]


@pytest.mark.parametrize("function", [generate_3d, minimize, add_hydrogens])
def test_string(function):
    with pytest.raises(TypeError, match="not a string"):
        function("CCO")


@pytest.mark.parametrize("is_compiled", [True, False])
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e200])
def test_infinite_input(monkeypatch, value, fast, is_compiled):
    if not is_compiled:
        monkeypatch.setattr(compilation, "_is_ready", lambda function, signature: False)
        monkeypatch.setattr(compilation, "_spent", dict.fromkeys(compilation.KERNELS, -1e9))
    mol = generate_3d(Chem.MolFromSmiles("CCO"), add_hs=True)
    mol.GetConformer().SetPositions(positions(mol) * value)
    with pytest.raises(ConformerGenerationError, match="finite"):
        minimize(mol, fast=fast)
    assert minimize([mol], fast=fast) == [None]
    # Coordinates that are discarded do not matter
    assert np.isfinite(positions(generate_3d(mol))).all()
    if not np.isfinite(value):
        for function in (add_hydrogens, lambda mol: generate_3d(mol, use_hs=True)):
            with pytest.raises(ConformerGenerationError, match="finite"):
                function(mol)


def test_precompile(monkeypatch):
    calls = []
    entry = SimpleNamespace(compile=calls.append), ("signature",)
    monkeypatch.setattr(compilation, "ENTRIES", {"first": entry, "second": entry})
    precompile()
    assert calls == [("signature",)] * 2


def test_stamp_of_cache(tmp_path):
    (tmp_path / "first.py").write_text("a = 1")
    stamps = [caching.get_stamp(tmp_path)]
    for name, text in (("first.py", "a = 2"), ("second.py", "")):
        (tmp_path / name).write_text(text)
        stamps.append(caching.get_stamp(tmp_path))
    assert len(set(stamps)) == 3
    functions = [function for function, _ in compilation.ENTRIES.values()]
    functions += [getattr(module, name) for name, (module, _) in compilation.KERNELS.items()]
    assert all(function._cache._cache_file._source_stamp == caching.STAMP for function in functions)
    assert caching.get_key() == caching.get_key() != caching.STAMP


def test_division_by_zero(not_compiled, monkeypatch):
    monkeypatch.setattr(generator, "build_coordinates", lambda *_: 1 / 0)
    with pytest.raises(ConformerGenerationError, match="finite"):
        generate_3d(Chem.MolFromSmiles("CC"))


def test_cache_without_index():
    assert not compilation._is_cached(len, ())
