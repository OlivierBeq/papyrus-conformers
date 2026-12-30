# -*- coding: utf-8 -*-

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from papyrus_conformers import SubtractiveRandom, add_hydrogens, generate_3d, generator, minimize, read_smiles, reader
from papyrus_conformers import smiles as reading
from papyrus_conformers.conversion import convert, get_coordinates
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.generator import build_coordinates
from papyrus_conformers.hydrogens import orient_hydrogens
from papyrus_conformers.perception import Perception

SMILES = [
    "[H][H]",
    "C",
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)(C)C(C(C)(C)C)(C(C)(C)C)C(C)(C)C",
    "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
    "N[C@@H](C)C(=O)N[C@@H](CO)C(=O)N[C@@H](Cc1ccccc1)C(=O)O",
    "C/C=C/C(/F)=C(\\Cl)Br",
    "C=C=C",
    "CC#CC#N",
    "C12C3C4C1C5C2C3C45",
    "C1C2CC3CC1CC(C2)C3",
    "C1CC2(CCCCCCCCCCC2)CC2CCCCC12",
    "C[S@](=O)c1ccccc1",
    "C[S@@+](CC)c1ccccc1",
    "F[P-](F)(F)(F)(F)F.C[n+]1ccccc1",
    "[Na+].[O-]C(=O)c1ccc2[nH]ccc2c1",
    "[2H]C([2H])([2H])O",
    "C[O]",
    "C[Zn]C",
    "C1CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC1",
    "[NH4+]",
    "C1CC1C1CCC1",
    "C1=CC2=CC=CC2=C1",
    "[CH-]1C=CC=C1",
    "C1=CC=C[CH+]C=C1",
    "Cc1cc[o+]cc1",
    "c1ccsc1-c1cc[se]c1",
    "O=c1cc[nH]c(=O)[nH]1",
    "CS1(=O)=NC=CC=C1",
    "CB1C=CC=CC=C1",
    "C1=CP(C)C=C1",
    "O=C1C=CC(=O)C=C1",
    "C/C=C\\C",
    "C/C(CC)=C/C=C\\C(C)(C)C",
    "C1CCCCC/C=C\\CCCCC1",
    "C1CCCCC/C=C/CCCCC1",
    "[2H]/C(C)=C(/[2H])C",
    "[H][C@](F)(Cl)Br",
    "C[C@@H]([2H])O",
    "CC(C)(C)c1ccccc1-c1ccccc1C(C)(C)C",
    "CC(C)(C)c1cc(C(C)(C)C)c(C(c2ccccc2)(c2ccccc2)c2ccccc2)c(C(C)(C)C)c1",
    "O=P(O)(O)OC[C@H]1OC(n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O",
    "C1CC2CCC1CC2",
    "C12C3C1C1C2C31",
    "C1CC23CCC1(CC2)CC3",
    "c1cc2ccc3cccc4ccc(c1)c2c34",
    "C[Si](C)(C)C#C",
    "C[As](C)C",
    "FC(F)=C=C(F)F",
    "O=S(=O)=O",
    "*c1ccccc1",
    "[He]",
    "O1C=CC=C1",
    "C1=CC2=CC=CC=CC2=C1",
    "CCC1=C(C)C1",
    "CP1(=O)C=CC=C1",
    "C[Si]1(C)C=CC=C1",
    "C[Zn]1C=CC=C1",
    "C[P-]1(C)C(=O)C=CC=C1",
    "C[P-]1(C)C=CC=CC1=O",
    "C1C23C4C2C143",
    "[H]/C(C)=C(/[H])C",
    "O=[Se]=O",
    # Two sizes of rings beyond the usual ones
    f"C1{'C' * 33}C1.C1{'C' * 38}C1",
]


def positions(mol):
    return mol.GetConformer().GetPositions()


@pytest.mark.parametrize("read", [Chem.MolFromSmiles, read_smiles])
@pytest.mark.parametrize("smiles", SMILES)
def test_generation(smiles, read):
    mol = read(smiles)
    graph = convert(mol)
    build_coordinates(graph)
    assert np.array_equal(positions(generate_3d(mol, add_hs=True)), graph.coords)


@pytest.mark.parametrize("smiles", SMILES)
def test_minimization(smiles):
    mol = generate_3d(Chem.MolFromSmiles(smiles), add_hs=True)
    graph = convert(mol)
    graph.coords = get_coordinates(mol)
    Perception(graph)
    ForceField(graph).minimize(100)
    assert np.array_equal(positions(minimize(mol, 100)), graph.coords)


@pytest.mark.parametrize("is_3d", [False, True])
@pytest.mark.parametrize("smiles", SMILES[1:])
def test_hydrogens(smiles, is_3d):
    mol = Chem.MolFromSmiles(smiles)
    if is_3d:
        mol = generate_3d(mol)
    else:
        AllChem.Compute2DCoords(mol)
    graph, known = convert(mol), mol.GetNumAtoms()
    graph.coords[:known] = get_coordinates(mol)
    if any(map(any, graph.coords)) or known == 1:
        changed = [atom for atom in range(known) if max(graph.neighbors(atom), default=0) >= known]
        orient_hydrogens(graph, changed, is_3d)
    assert np.array_equal(positions(add_hydrogens(mol)), graph.coords)


@pytest.mark.parametrize("read", [Chem.MolFromSmiles, read_smiles])
@pytest.mark.parametrize("smiles", SMILES)
def test_reading(smiles, read):
    mol = read(smiles)
    result, expected = reader.read_graph(mol), reader.pack_graph(convert(mol))
    # Hybridizations and implicit hydrogens are perceived later
    columns = [0, 1, 2, 3, 4, 5, 8]
    assert np.array_equal(result[1][:, columns], expected[1][:, columns])
    assert np.array_equal(result[3], expected[3])


@pytest.mark.parametrize("read", [Chem.MolFromSmiles, read_smiles])
@pytest.mark.parametrize(
    "smiles", ["CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "C/C=C\\C", "C[N+](C)(C)CC([O-])=O", "[2H]C#N", "C" * 256],
)
def test_binary_form_is_read(monkeypatch, smiles, read):
    """Fails if another version of RDKit makes all molecules go through the slow conversion."""

    def fail(mol):
        raise AssertionError("The binary form was not read")

    monkeypatch.setattr(reader, "convert", fail)
    mol = read(smiles)
    for has_configurations in (True, False):
        assert reader.read_graph(mol, has_configurations)[0][0] == Chem.AddHs(mol).GetNumAtoms()


@pytest.mark.parametrize("smiles", ["CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "C/C=C\\C"])
def test_binary_form_is_reordered(smiles):
    assert reading._reorder(smiles, Chem.MolFromSmiles(smiles, reading.PARAMETERS)) is not None


def test_radical_of_mol_block():
    mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(Chem.MolFromSmiles("[N]1C=CC=C1")))
    graph = convert(mol)
    build_coordinates(graph)
    assert np.array_equal(positions(generate_3d(mol, add_hs=True)), graph.coords)


def test_shared_random():
    mol, first, second = Chem.MolFromSmiles("FS(F)(F)(F)(F)F"), SubtractiveRandom(), SubtractiveRandom()
    for _ in range(2):
        graph = convert(mol)
        build_coordinates(graph, first)
        assert np.array_equal(positions(generate_3d(mol, random=second)), graph.coords)
    assert first.uniform(0, 1) == second.uniform(0, 1)


def test_full_memory(monkeypatch):
    slots, words = np.zeros(9, np.int64), np.zeros(3000, np.int64)
    slots[-1] = 1
    expected = [positions(generate_3d(Chem.MolFromSmiles(smiles))) for smiles in SMILES]
    monkeypatch.setattr(generator, "get_memory", lambda is_fast: (slots, words))
    for _ in range(2):
        for smiles, coords in zip(SMILES, expected, strict=True):
            assert np.array_equal(positions(generate_3d(Chem.MolFromSmiles(smiles))), coords)
