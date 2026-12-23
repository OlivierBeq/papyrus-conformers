# -*- coding: utf-8 -*-

import numpy as np
import pytest
from rdkit import Chem

from papyrus_conformers.assembly import _rotation_between, assemble, count_stretched_bonds
from papyrus_conformers.fragments import embed_fragment, split_molecule


def split(smiles):
    """Get the heavy atoms of the ring systems and chains of a molecule."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rings, chains = [], []
    for fragment in split_molecule(mol)[0]:
        heavy = [idx for idx in fragment.atoms if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1]
        (rings if fragment.is_ring else chains).append(heavy)
    return rings, chains


@pytest.mark.parametrize(
    ("smiles", "rings", "chains"),
    [
        ("CCCC", [], [[0, 1, 2, 3]]),
        ("Cc1ccccc1", [[0, 1, 2, 3, 4, 5, 6]], []),
        ("CCc1ccccc1", [[2, 3, 4, 5, 6, 7]], [[0, 1]]),
        ("c1ccccc1-c1ccccc1", [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]], []),
        ("C1CC12CC2", [[0, 1, 2, 3, 4]], []),
        ("CCC=C1CC1", [[2, 3, 4, 5]], [[0, 1]]),
        ("C1CC1CC1CC1", [[0, 1, 2], [4, 5, 6]], [[3]]),
    ],
)
def test_split_molecule(smiles, rings, chains):
    assert split(smiles) == (rings, chains)


def test_fragments_cover_the_molecule():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O.[Na+]"))
    fragments, cuts = split_molecule(mol)
    assert sorted(idx for fragment in fragments for idx in fragment.atoms) == list(range(mol.GetNumAtoms()))
    assert len(cuts) == 2


def test_assemble_keeps_fragment_geometry():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCc1ccc(CC(=O)NC2CCCCC2)cc1"))
    fragments, cuts = split_molecule(mol)
    for fragment in fragments:
        embed_fragment(fragment, seed=42)
    coords = assemble(mol, fragments, cuts)
    assert count_stretched_bonds(mol, coords) == 0
    for fragment in fragments:
        before = fragment.coords[[fragment.index[idx] for idx in fragment.atoms]]
        after = coords[fragment.atoms]
        for points in (before, after):
            points -= points.mean(axis=0)
        assert np.allclose(before @ before.T, after @ after.T, atol=1e-6)


def test_count_stretched_bonds():
    mol = Chem.MolFromSmiles("CCC")
    assert count_stretched_bonds(mol, np.array([[0.0, 0, 0], [1.5, 0, 0], [5, 0, 0]])) == 1


@pytest.mark.parametrize("target", [[0, 0, 1], [0, 0, -1], [1, 2, 3]])
def test_rotation_between(target):
    source, target = np.array([0.0, 0, 1]), np.array(target, dtype=float)
    rotation = _rotation_between(source, target)
    assert np.allclose(rotation @ source, target / np.linalg.norm(target))
    assert np.isclose(np.linalg.det(rotation), 1)
