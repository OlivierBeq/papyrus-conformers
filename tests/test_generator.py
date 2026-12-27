# -*- coding: utf-8 -*-

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from papyrus_conformers import ConformerGenerationError, generate_3d
from papyrus_conformers.conversion import convert
from papyrus_conformers.geometry import double_bond_code
from papyrus_conformers.graph import EITHER, SECOND

SMILES = [
    "C",
    "O",
    "[Na+]",
    "CCO",
    "[H][H]",
    "[H+].[Cl-]",
    "[2H]OC",
    "C[CH2]",
    "*c1ccccc1",
    "CC=C=CC",
    "c1ccccc1C#CC#Cc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)(C)C(C)(C)C(C)(C)C",
    "C1CCC2(CC1)CCCCC2",
    "C1C2CC3CC1CC(C2)C3",
    "OB(O)c1ccccc1",
    "C[N+](=O)[O-]",
    "O=c1cccc[nH]1",
    "Cc1c[nH]c2ccccc12",
    "C[N+](C)(C)CCO",
    "O=P(O)(O)OCC1CCCCCCC1",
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


def positions(mol):
    return generate_3d(mol).GetConformer().GetPositions()


@pytest.mark.parametrize("smiles", SMILES)
def test_generate_3d(smiles):
    mol = Chem.MolFromSmiles(smiles)
    result = generate_3d(mol)
    assert mol.GetNumConformers() == 0
    assert result.GetNumConformers() == 1
    assert result.GetConformer().Is3D()
    assert Chem.MolToSmiles(result) == Chem.MolToSmiles(mol)
    with_hs = generate_3d(mol, add_hs=True)
    assert np.array_equal(with_hs.GetConformer().GetPositions()[: mol.GetNumAtoms()], positions(mol))
    distances = Chem.Get3DDistanceMatrix(with_hs)
    for bond in with_hs.GetBonds():
        assert 0.6 < distances[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] < 2.0


@pytest.mark.parametrize("smiles", STEREO_SMILES)
def test_stereochemistry(smiles):
    mol = Chem.MolFromSmiles(smiles)
    result = generate_3d(mol, add_hs=True)
    Chem.AssignStereochemistryFrom3D(result)
    assert Chem.MolToSmiles(Chem.RemoveHs(result)) == Chem.MolToSmiles(mol)


def test_explicit_hydrogens_do_not_change_coordinates():
    mol = Chem.MolFromSmiles("C[C@H](N)C(=O)NC1CCCCCCC1")
    assert np.array_equal(positions(Chem.AddHs(mol))[: mol.GetNumAtoms()], positions(mol))


def test_discards_coordinates():
    mol = Chem.MolFromSmiles("CC(C)c1ccccc1")
    expected = positions(mol)
    AllChem.Compute2DCoords(mol)
    original = mol.GetConformer().GetPositions()
    assert np.array_equal(positions(mol), expected)
    assert np.array_equal(mol.GetConformer().GetPositions(), original)


@pytest.mark.parametrize("sign", [1, -1])
def test_keeps_drawn_double_bonds(sign):
    mol = Chem.MolFromSmiles("CNN=C1CCCCCCC1")
    AllChem.Compute2DCoords(mol)
    points = mol.GetConformer().GetPositions()
    if sign < 0:
        # Mirror the ring along the double bond, which exchanges both of its sides
        axis = (points[3] - points[2]) / np.linalg.norm(points[3] - points[2])
        moved = points[3:] - points[2]
        points[3:] = points[2] + 2 * np.outer(moved @ axis, axis) - moved
        mol.GetConformer().SetPositions(points)
    result = generate_3d(mol).GetConformer().GetPositions()
    codes = [double_bond_code(*(tuple(coords[atom]) for atom in (1, 2, 3, 4))) for coords in (points, result)]
    assert codes[0] == codes[1]


def test_2d_mol_block():
    # Both substituents of an end on the same side of the double bond, where RDKit reads another configuration
    mol = Chem.MolFromSmiles("CC=C(F)Cl")
    AllChem.Compute2DCoords(mol)
    points = [(-0.5, 1, 0), (0, 0, 0), (1, 0, 0), (1.5, 1, 0), (0.7, 1, 0)]
    mol.GetConformer().SetPositions(np.array(points, dtype=float))
    crossed = Chem.MolToMolBlock(mol)
    assert convert(Chem.MolFromMolBlock(crossed)).bond_stereo[1] == EITHER
    block = crossed.replace("  2  3  2  3", "  2  3  2  0")
    assert convert(Chem.MolFromMolBlock(block)).bond_stereo[1] == SECOND


@pytest.mark.parametrize(
    "smiles",
    [
        "C12C3C4C1C5C2C3C45",
        "C1CC2CCC1C2",
        "C1#CCCCCCC1",
        "C=C=C=CC",
        "O=P1(O)OCC2OC(n3cnc4c(N)ncnc43)CC2O1",
        "CC(C)(C)c1cc(C(C)(C)C)c(C(C)(C)C)c(C(C)(C)C)c1",
        "CC(C)CC1NC(=O)C(Cc2ccccc2)NC(=O)C(C(C)C)NC(=O)CNC1=O",
        "C[C@@H]1C[C@H](O)[C@@H](O)/C=C\\C(=O)O[C@H](C)C/C=C/c2cc(O)cc(O)c2C1=O",
        "F[Pt](F)(N)N",
        "FS(F)(F)(F)F",
        "O=C1C=CC(=O)C=C1",
        "c1cc[n+]([O-])cc1",
        "C1=CC2=CC=CC2=CC=C1",
        "[O-][n+]1onc2ccccc21",
        "C1=C[CH+]C=CC=C1",
        "[CH-]1C=CC=C1",
        "O=S1(=O)N=C(N)c2ccccc21",
        "CC(C)(C)N(C(C)(C)C)C(C)(C)C",
        "CC[N+](CC)(CC)CC",
        "C#C",
        "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
        "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O",
        "CC(C)[C@]12C=C[C@](C)(CC1)COOC2",
        "C/C=C1/CN2CCc3c([nH]c4ccccc34)[C@@](CO)(C(=O)OC)[C@@H]1CC2",
        "CCO[Si]12OCCN(CCO1)CCO2",
        "C1#Cc2ccccc2C#CCNCC1",
        "[O-][S+]1c2ccccc2SCSc2ccccc21",
        "C/C1=C/C=C/C(=O)O[C@H](C=O)C/C(C)=C/COCC/C=C/C(=O)C1",
        "CC(C)C[C@@H]1NC(=O)[C@H](CCCC(=O)O)NC(=O)C[S@@+]([O-])C[C@@H](C(N)=O)NC(=O)CCCCNC(=O)[C@H](CC(N)=O)NC(=O)"
        "[C@](C)(CCC(=O)O)NC(=O)[C@H](Cc2ccc(O)cc2)NC1=O",
        ".".join(["C1CC1"] * 101),
    ],
)
def test_unusual_molecules(smiles):
    mol = Chem.MolFromSmiles(smiles)
    points = positions(mol)
    assert np.isfinite(points).all()
    assert (Chem.Get3DDistanceMatrix(generate_3d(mol)) + np.eye(len(points))).min() > 0.5


def test_keeps_properties():
    mol = Chem.MolFromSmiles("CCO")
    mol.SetProp("_Name", "ethanol")
    assert generate_3d(mol).GetProp("_Name") == "ethanol"


def test_components_are_apart():
    result = generate_3d(Chem.MolFromSmiles("CC(=O)[O-].[Na+].O"))
    distances = Chem.Get3DDistanceMatrix(result)
    components = Chem.GetMolFrags(result)
    assert len(components) == 3
    for i, first in enumerate(components):
        for second in components[i + 1 :]:
            assert distances[np.ix_(first, second)].min() > 2


def test_unsanitized_molecule():
    mol = Chem.MolFromSmiles("CCN(=O)=O", sanitize=False)
    result = generate_3d(mol, add_hs=True)
    assert result.GetConformer().Is3D()
    assert [bond.GetBondTypeAsDouble() for bond in result.GetBonds()][:4] == [1, 1, 2, 2]


@pytest.mark.parametrize("mol", [None, Chem.Mol()])
def test_empty_molecule(mol):
    with pytest.raises(ValueError, match="empty"):
        generate_3d(mol)


@pytest.mark.parametrize(("smiles", "message"), [("C(C)(C)(C)(C)C", "sanitize"), ("[Rf]", "not supported")])
def test_invalid_molecule(smiles, message):
    with pytest.raises(ConformerGenerationError, match=message):
        generate_3d(Chem.MolFromSmiles(smiles, sanitize=False))


def test_infinite_coordinates(monkeypatch):
    def fail(graph, random):
        graph.coords[0] = (float("nan"), 0.0, 0.0)

    monkeypatch.setattr("papyrus_conformers.generator.build_coordinates", fail)
    with pytest.raises(ConformerGenerationError, match="finite"):
        generate_3d(Chem.MolFromSmiles("CC"))
