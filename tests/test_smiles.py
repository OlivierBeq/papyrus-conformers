# -*- coding: utf-8 -*-

"""Tests of the reading of SMILES and of the minimization."""

import numpy as np
import pytest
from rdkit import Chem

from papyrus_conformers import (
    ConformerGenerationError,
    SubtractiveRandom,
    compilation,
    generate_3d,
    minimize,
    read_smiles,
)
from papyrus_conformers import smiles as reading
from papyrus_conformers.builder import Builder
from papyrus_conformers.conversion import convert, remove_hydrogens
from papyrus_conformers.perception import Perception


@pytest.mark.parametrize(
    "smiles",
    [
        "C[C@H](N)C(=O)O",
        "C[C@]1(F)CC[C@@H]2CC[C@H]1O2",
        "CC(C)[C@@]12C[C@@H]1[C@@H](C)C(=O)C2",
        "F/C=C/F",
        "F/C=C1\\CC[C@@H](C)O1",
        "C1C/C=C\\CCCCC/1",
        "c1ccc2[nH]ccc2c1",
        "[Na+].[Cl-]",
        "C%10CC%10",
        "C%(100)CC%(100)",
    ],
)
def test_read_smiles(smiles):
    mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(generate_3d(read_smiles(smiles), add_hs=True)))
    assert Chem.MolToSmiles(mol) == Chem.CanonSmiles(smiles)


@pytest.mark.parametrize(
    "smiles",
    [
        "C[C@]1(F)CC[C@@H]2CC[C@H]1O2",
        "C[S@@+](N1)CCC1",
        "F/C=C1\\CC[C@@H](C)O1",
        "C/C=C/c1ccccc1/C=C\\C",
        "[13CH3][C@TH2](Br)(Cl)[N+](C)(C)C.[Cl-]",
        "C%10CC%10C#N",
        # Too unusual to be reordered by compiled code
        "C%(100)CC%(100)",
        "[CH3:1]C*",
        "C" * 256,
    ],
)
def test_compiled_reading(monkeypatch, smiles):
    def read():
        mol = read_smiles(smiles)
        return mol.ToBinary(), [list(bond.GetStereoAtoms()) for bond in mol.GetBonds()]

    monkeypatch.setattr(reading, "_spent", [reading.COMPILE_TIME])
    result = read()
    monkeypatch.setattr(reading, "_spent", [0.0])
    monkeypatch.setattr(compilation, "_is_ready", lambda function, signature: False)
    assert read() == result
    assert reading._spent[0] > 0.0


def test_bond_order_of_smiles():
    mol = read_smiles("C1C2C(C1)CC2")
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    assert bonds == [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5), (5, 1)]


def test_configuration_with_identical_substituents():
    mol = read_smiles("C\\N=C(/N)\\N")
    assert mol.GetBondWithIdx(1).GetStereo() == Chem.BondStereo.STEREOCIS


@pytest.mark.parametrize("smiles", ["C1CC", "CX", "c1cccc1"])
def test_invalid_smiles(smiles):
    with pytest.raises(ConformerGenerationError):
        read_smiles(smiles)


@pytest.mark.parametrize(("smiles", "is_flat"), [("C=C[C+](C=C)C=C", False), ("C=CC(C=C)=C", True)])
def test_carbocation(smiles, is_flat):
    mol = read_smiles(smiles)
    points = generate_3d(mol).GetConformer().GetPositions()
    first, second, third = (points[nbr.GetIdx()] - points[2] for nbr in mol.GetAtomWithIdx(2).GetNeighbors())
    volume = abs(np.dot(first, np.cross(second, third)))
    assert (volume < 0.1) == is_flat


@pytest.mark.parametrize(
    ("smiles", "expected"), [("CNC(C)=O", True), ("CNC(=O)OC", True), ("CNC(=O)O", False), ("CNCC=O", False)],
)
def test_amide_nitrogen(smiles, expected):
    assert convert(read_smiles(smiles)).is_amide_nitrogen(1) == expected


def test_aromatic_sulfur_cation():
    graph = convert(read_smiles("C1=CC=CC=[S+]1"))
    Perception(graph)
    assert all(graph.aromatic[:6])


def test_charges_of_fragments():
    builder = Builder(remove_hydrogens(convert(read_smiles("C[N+](C)(C)C1=CC=CC=C1"))), SubtractiveRandom())
    assert not any(builder.build_chain([0, 1, 4]).charge)


@pytest.mark.parametrize(
    ("smiles", "atom", "expected"),
    [
        ("CCC1(OC(CC2C1)(N(C)C)CC3C2)C3", 23, (0.061, -2.5029, 1.1448)),
        ("O=C(C1(OC2C3)OC(CC3O1)C2)N4CCOCC4", 31, (6.4537, -0.3984, 2.3868)),
    ],
)
def test_mirror_image_of_cages(smiles, atom, expected):
    points = generate_3d(read_smiles(smiles), add_hs=True).GetConformer().GetPositions()
    assert points[atom] == pytest.approx(np.array(expected), abs=2.5e-4)

def test_sulfonium_closing_ring():
    first, second = (Chem.MolToSmiles(read_smiles(smiles)) for smiles in ("C[S@+]1NCCC1", "C[S@@+](N1)CCC1"))
    assert first == second


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        # Sulfonium, radical, valence of a metal, cage with superposed neighbors, and aligned atoms
        ("C[S@+]1N[C@@H](C(O)=O)CC1", (1.6213, -1.9363, -1.2987)),
        ("CCC[S@+](CC1C=CC=CC=1)C", (7.9437, -1.2363, -0.1644)),
        ("C[C]1SC(C(NC=N)=O)=C(C)N1", (1.1535, -1.9061, -1.2667)),
        ("C[SnH2+](C)C", (-0.4719, -0.3388, -0.1358)),
        ("NC[C@@]1(C[C@@H]2C3)C[C@@H]([C@@H](O)[C@H]3C1)C2", (2.6392, -1.1927, 2.0663)),
        ("CC(CCN(CC1CC1)CCN2CCOCC2)(C#N)C", (1.8731, -5.7555, -0.5225)),
    ],
)
def test_positions(smiles, expected):
    points = generate_3d(read_smiles(smiles), add_hs=True, random=SubtractiveRandom()).GetConformer().GetPositions()
    assert points[0] == pytest.approx(np.array(expected), abs=2.5e-4)

def test_minimize():
    mol = generate_3d(read_smiles("OCC1CCCCC1"), add_hs=True)
    points = mol.GetConformer().GetPositions()
    moved = minimize(mol, 0).GetConformer().GetPositions()
    heavy = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    assert 0 < np.abs(moved - points)[heavy].max() <= 0.0005
    assert np.abs(minimize(mol).GetConformer().GetPositions() - points)[heavy].max() > 0.0005
    assert np.array_equal(mol.GetConformer().GetPositions(), points)


def test_minimize_without_coordinates():
    with pytest.raises(ValueError, match="without 3D coordinates"):
        minimize(read_smiles("CCO"))
