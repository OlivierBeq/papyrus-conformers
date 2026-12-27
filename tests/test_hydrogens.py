# -*- coding: utf-8 -*-

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from papyrus_conformers import ConformerGenerationError, add_hydrogens, generate_3d
from papyrus_conformers.geometry import superpose


def with_coordinates(smiles, coords, is_3d=False):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(is_3d)
    conformer.SetPositions(np.array([(*point, 0.0)[:3] for point in coords], dtype=float))
    mol.AddConformer(conformer)
    return mol


def directions(mol, atom):
    """Get the vectors to the last hydrogens of an atom."""
    points = add_hydrogens(mol).GetConformer().GetPositions()
    return points[mol.GetNumAtoms() :] - points[atom]


@pytest.mark.parametrize(
    ("smiles", "coords", "expected"),
    [
        ("O", [(0, 0)], [(1, 0), (-0.5, 0.87)]),
        ("C#N", [(0, 0), (0, 1.2)], [(0, -1)]),
        ("C(=O)(F)", [(0, 0), (1, 0), (-0.5, 0.87)], [(-0.5, -0.87)]),
        ("N(C)(C)C", [(0, 0), (1, 0), (-0.5, 0.87), (-0.5, -0.87)], None),
        ("C(F)(Cl)Br", [(0, 0), (1, 0), (-0.5, 0.87), (-0.5, -0.87)], [(0.5, 0.87)]),
    ],
)
def test_directions(smiles, coords, expected):
    mol = with_coordinates(smiles, coords)
    if expected is None:
        assert len(directions(mol, 0)) == 9
        return
    assert directions(mol, 0)[:, :2] == pytest.approx(np.array(expected), abs=0.01)


def test_single_neighbor():
    # Vertical bond, the first hydrogen being trans to the last atom
    mol = with_coordinates("OCF", [(0, 0), (0, 1.5), (1.3, 2.25)])
    hydrogen = directions(mol, 0)[0]
    assert np.linalg.norm(hydrogen) == pytest.approx(1)
    assert hydrogen[:2] == pytest.approx((-0.87, -0.5), abs=0.02)


def test_superpose_vertical_bond():
    points, _ = superpose([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [(2.0, 0.0, 0.0)])
    assert points[0] == pytest.approx((0, 2, 0), abs=1e-6)


@pytest.mark.parametrize("smiles", ["C1CCCCC1", "C1CCC2CCCCC2C1", "CC(C)(C)C", "[NH4+]", "FS(F)(F)F", "CC#CC=C=C"])
def test_drawn_molecules(smiles):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    result = add_hydrogens(mol)
    points = result.GetConformer().GetPositions()
    assert result.GetNumAtoms() == Chem.AddHs(mol).GetNumAtoms()
    assert not result.GetConformer().Is3D()
    assert np.allclose(points[: mol.GetNumAtoms()], mol.GetConformer().GetPositions(), atol=1e-9)
    for atom in list(result.GetAtoms())[mol.GetNumAtoms() :]:
        nbr = atom.GetNeighbors()[0].GetIdx()
        assert np.linalg.norm(points[atom.GetIdx()] - points[nbr]) == pytest.approx(1)


def test_explicit_hydrogens():
    # That of oxygen stays where it was drawn, that of carbon is placed again with the others
    mol = with_coordinates("[H]OC[H]", [(-1, 3), (0, 0), (1.5, 0), (1.5, 5)])
    points = add_hydrogens(mol).GetConformer().GetPositions()
    assert points[0].tolist() == [-1, 3, 0]
    assert np.linalg.norm(points[3] - points[2]) == pytest.approx(1)


def test_3d_input():
    mol = generate_3d(Chem.MolFromSmiles("CC(N)C=O"))
    result = add_hydrogens(mol)
    distances = Chem.Get3DDistanceMatrix(result) + 9 * np.eye(result.GetNumAtoms())
    assert result.GetConformer().Is3D()
    assert distances.min() > 0.85
    assert distances[mol.GetNumAtoms() :].min(axis=1).max() < 1.2


def test_missing_coordinates():
    mol = Chem.MolFromSmiles("CO")
    assert add_hydrogens(mol).GetNumConformers() == 0
    assert np.array_equal(*(generate_3d(mol, use_hs=use).GetConformer().GetPositions() for use in (True, False)))
    # Hydrogens stay at the origin with the other atoms
    assert not add_hydrogens(with_coordinates("CO", [(0, 0), (0, 0)])).GetConformer().GetPositions().any()


def test_invalid_molecule():
    with pytest.raises(ValueError, match="empty"):
        add_hydrogens(None)
    with pytest.raises(ConformerGenerationError, match="sanitize"):
        add_hydrogens(Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False))


@pytest.mark.parametrize("smiles", ["CNC(=O)c1ccccc1", "CN(C)CCO", "C[C@H](N)C(=O)O"])
def test_generate_3d_from_hydrogens(smiles):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    result = generate_3d(mol, add_hs=True, use_hs=True)
    # Placing hydrogens beforehand is the same
    before = generate_3d(add_hydrogens(mol), use_hs=True)
    assert np.allclose(result.GetConformer().GetPositions(), before.GetConformer().GetPositions(), atol=1e-6)
    Chem.AssignStereochemistryFrom3D(result)
    assert Chem.MolToSmiles(Chem.RemoveHs(result)) == Chem.MolToSmiles(mol)
