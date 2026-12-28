# -*- coding: utf-8 -*-

"""Tests of the reading of SMILES and of the minimization."""

import numpy as np
import pytest
from rdkit import Chem

from papyrus_conformers import ConformerGenerationError, generate_3d, minimize, read_smiles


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


def test_minimize_without_coordinates():
    with pytest.raises(ValueError, match="without 3D coordinates"):
        minimize(read_smiles("CCO"))
