# -*- coding: utf-8 -*-

import logging

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from papyrus_conformers import ConformerGenerationError, generate_3d, generator

SMILES = [
    "C",
    "O",
    "[Na+]",
    "CCO",
    "CC=C=CC",
    "c1ccccc1C#CC#Cc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)(C)C(C)(C)C(C)(C)C",
    "C1CCC2(CC1)CCCCC2",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "c1ccccc1C(c1ccccc1)(c1ccccc1)c1ccccc1",
    "OB(O)c1ccccc1",
    "C[N+](=O)[O-]",
    "C1(C(=O)N2CCCCC2)CN(CCN1S(=O)(=O)C3=CC=CC=C3)S(=O)(=O)C4=CC=CC=C4",
    "C12C(CCC(=CON3)C1=3)=C(SC=2SC)C(=O)NC(=O)NC(=CC4)C=CC=4Cl",
]

STEREO_SMILES = [
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "C[S@](=O)c1ccccc1",
    "C/C=C/C",
    "C/C=C\\C",
    "c1ccccc1/C=C\\c1ccccc1",
    "C/C(=N\\O)c1ccccc1",
    "C/C(Cl)=C1/CCC[C@H](C)C1",
    "C[C@H]1CC[C@@H](C)CC1",
    "C[C@H]1CC[C@H](C)CC1",
    "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O",
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
]


def min_distance(mol, separation=3):
    """Shortest distance between atoms separated by at least the given number of bonds."""
    distances = Chem.Get3DDistanceMatrix(mol)
    return distances[Chem.GetDistanceMatrix(mol) >= separation].min()


@pytest.mark.parametrize("smiles", SMILES)
def test_generate_3d(smiles):
    mol = Chem.MolFromSmiles(smiles)
    result = generate_3d(mol)
    assert mol.GetNumConformers() == 0
    assert result.GetNumConformers() == 1
    assert result.GetConformer().Is3D()
    assert Chem.MolToSmiles(result) == Chem.MolToSmiles(mol)
    assert [a.GetAtomicNum() for a in result.GetAtoms()] == [a.GetAtomicNum() for a in mol.GetAtoms()]
    for bond in result.GetBonds():
        length = rdMolTransforms.GetBondLength(result.GetConformer(), bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        assert 1.1 < length < 2.0


@pytest.mark.parametrize("smiles", STEREO_SMILES)
def test_stereochemistry(smiles):
    mol = Chem.MolFromSmiles(smiles)
    result = generate_3d(mol, add_hs=True)
    Chem.AssignStereochemistryFrom3D(result)
    assert Chem.MolToSmiles(Chem.RemoveHs(result)) == Chem.MolToSmiles(mol)


def test_add_hs():
    result = generate_3d(Chem.MolFromSmiles("CCO"), add_hs=True)
    assert result.GetNumAtoms() == result.GetConformer().GetNumAtoms() == 9


def test_discards_coordinates():
    mol = Chem.MolFromSmiles("CC(C)c1ccccc1")
    expected = generate_3d(mol).GetConformer().GetPositions()
    AllChem.Compute2DCoords(mol)
    original = mol.GetConformer().GetPositions()
    result = generate_3d(mol)
    assert result.GetNumConformers() == 1
    assert np.allclose(result.GetConformer().GetPositions(), expected)
    assert np.array_equal(mol.GetConformer().GetPositions(), original)
    assert np.allclose(generate_3d(result).GetConformer().GetPositions(), expected)


def test_seed():
    mol = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
    first, same, other = (generate_3d(mol, seed=seed).GetConformer().GetPositions() for seed in (1, 1, 2))
    assert np.array_equal(first, same)
    assert not np.allclose(first, other)


def test_keeps_properties():
    mol = Chem.MolFromSmiles("CCO")
    mol.SetProp("_Name", "ethanol")
    assert generate_3d(mol).GetProp("_Name") == "ethanol"


def test_no_bumps():
    mol = Chem.MolFromSmiles("c1ccccc1-c1c(-c2ccccc2)c(-c2ccccc2)c(-c2ccccc2)c(-c2ccccc2)c1-c1ccccc1")
    assert min_distance(generate_3d(mol, add_hs=True)) > 2.0


def test_components_are_apart():
    result = generate_3d(Chem.MolFromSmiles("CC(=O)[O-].[Na+].O"))
    distances = Chem.Get3DDistanceMatrix(result)
    components = Chem.GetMolFrags(result)
    assert len(components) == 3
    for i, first in enumerate(components):
        for second in components[i + 1 :]:
            assert distances[np.ix_(first, second)].min() > 2.9


def test_chain_is_extended():
    coords = generate_3d(Chem.MolFromSmiles("C" * 12)).GetConformer().GetPositions()
    assert np.linalg.norm(coords[0] - coords[-1]) > 13


def test_conjugated_joint_is_planar():
    mol = Chem.MolFromSmiles("COc1ccccc1")
    angle = rdMolTransforms.GetDihedralDeg(generate_3d(mol).GetConformer(), 0, 1, 2, 3)
    assert min(abs(angle), 180 - abs(angle)) < 10


def test_unsanitized_molecule():
    mol = Chem.MolFromSmiles("C1=CC=CC=C1O", sanitize=False)
    result = generate_3d(mol)
    assert result.GetConformer().Is3D()
    assert not any(bond.GetIsAromatic() for bond in result.GetBonds())


def test_without_minimization():
    mol = Chem.MolFromSmiles("CCc1ccccc1")
    raw = generate_3d(mol, max_iterations=0).GetConformer().GetPositions()
    assert not np.allclose(raw, generate_3d(mol).GetConformer().GetPositions())


def test_unsupported_by_force_fields(caplog):
    with caplog.at_level(logging.WARNING):
        result = generate_3d(Chem.MolFromSmiles("*c1ccccc1"))
    assert "skipping minimization" in caplog.text
    assert result.GetConformer().Is3D()


@pytest.mark.parametrize("mol", [None, Chem.Mol()])
def test_empty_molecule(mol):
    with pytest.raises(ValueError, match="empty"):
        generate_3d(mol)


@pytest.mark.parametrize("kwargs", [{"max_iterations": -1}, {"seed": -1}, {"max_attempts": 0}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError, match="must be"):
        generate_3d(Chem.MolFromSmiles("C"), **kwargs)


def test_invalid_valence():
    with pytest.raises(ConformerGenerationError, match="sanitize"):
        generate_3d(Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False))


def test_impossible_stereochemistry():
    # trans-bridged norbornane
    with pytest.raises(ConformerGenerationError, match="after 2 attempts"):
        generate_3d(Chem.MolFromSmiles("C1C[C@H]2C[C@H]1CC2"), max_attempts=2)


def test_retries_until_no_stretched_bond(monkeypatch):
    counts = iter([2, 1, 0])
    monkeypatch.setattr(generator, "count_stretched_bonds", lambda *_: next(counts))
    generate_3d(Chem.MolFromSmiles("CCO"))
    assert next(counts, None) is None


@pytest.mark.parametrize("smiles", ["C[C@H](N)C(=O)O", "C/C=C/C"])
def test_wrong_stereo_is_detected(smiles):
    mol = generator._prepare(Chem.MolFromSmiles(smiles))
    wrong = Chem.MolFromSmiles(smiles.replace("@", "@@").replace("C/C=C/C", "C/C=C\\C"))
    assert not generator._has_same_stereo(mol, generate_3d(wrong, add_hs=True))
