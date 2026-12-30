# -*- coding: utf-8 -*-

import ctypes
import ctypes.util
import math
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from papyrus_conformers import generate_3d, kernels, trigonometry
from papyrus_conformers.builder import Builder, check_bond_stereo
from papyrus_conformers.chains import find_chain_assemblies
from papyrus_conformers.conversion import convert, remove_hydrogens
from papyrus_conformers.elements import TEMPLATE
from papyrus_conformers.finishing import can_have_stereo
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.generator import build_coordinates
from papyrus_conformers.geometry import (
    _sort_by_equatorial,
    can_have_configuration,
    double_bond_code,
    drawn_bond_code,
    linear_bond_code,
    superpose,
    tetrahedral_code,
    valence_vectors,
)
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, SP, SP2, SP3
from papyrus_conformers.hydrogens import orient_hydrogens
from papyrus_conformers.perception import Perception, is_unsaturated, is_valid_aromatic_atom
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.symmetry import initial_values


def heavy_graph(smiles):
    return remove_hydrogens(convert(Chem.MolFromSmiles(smiles)))


@pytest.mark.parametrize(
    ("smiles", "sizes"),
    [
        ("CCCC", []),
        ("Cc1ccccc1", [6]),
        ("c1ccc2ccccc2c1", [6, 6]),
        ("C1CCCCCCC1", [8]),
        # The outer ring of both 6-membered rings is not larger than the macrocycle
        ("C1CCCCCCCCCCC1C1CCC2CCCCC2C1", [6, 6, 12]),
        ("C1CC2(CCCCCCCCCCC2)CC2CCCCC12", [6, 6, 10, 12]),
        ("C12C3C4C1C5C2C3C45", [4] * 6),
        ("C1C2CC3CC1CC(C2)C3", [6] * 4),
    ],
)
def test_rings(smiles, sizes):
    assert sorted(map(len, Perception(heavy_graph(smiles)).rings)) == sizes


def test_too_many_rings():
    # Outer rings are not looked for in huge molecules
    assert len(Perception(heavy_graph(".".join(["C1CC2CC12"] * 100))).rings) == 200
    perception = Perception(heavy_graph("C1CC1"))
    rings = list(perception.rings)
    perception._complete_rings(rings, 2)
    assert rings == perception.rings


@pytest.mark.parametrize(
    ("smiles", "chains"),
    [
        ("CCCC", [[[0, 1, 2, 3]]]),
        ("CC(C)CC", [[[0, 1, 3, 4], [1, 2]]]),
        ("[Na+]", [[[0]]]),
        # Chains between rings come before longer ones
        ("C1CC1C(CCCC)C1CC1", [[[2, 3, 8], [3, 4, 5, 6, 7]]]),
    ],
)
def test_chains(smiles, chains):
    graph = heavy_graph(smiles)
    assert find_chain_assemblies(graph, Perception(graph)) == chains


@pytest.mark.parametrize(
    ("smiles", "aromatic"),
    [
        ("c1ccccc1", True),
        ("C1=CC=CC=CC=C1", False),
        ("O=c1cccc[nH]1", False),
        ("[CH+]1C=CC=CC=C1", True),
        ("OB1OC=CC=C1", False),
    ],
)
def test_aromaticity(smiles, aromatic):
    graph = heavy_graph(smiles)
    ring_bonds = Perception(graph).ring_bonds
    assert all(graph.aromatic[bond] == aromatic for bond in ring_bonds)


@pytest.mark.parametrize(
    ("smiles", "unsaturated"), [("C1CP(=O)(C)C(=O)C1", False), ("C1CC(=O)[P-]1(C)C", True), ("C1CC(=O)NC1", False)],
)
def test_conjugated_bonds(smiles, unsaturated):
    graph = heavy_graph(smiles)
    ring_bonds = Perception(graph).ring_bonds
    assert any(is_unsaturated(graph, bond, ring_bonds) for bond in ring_bonds) == unsaturated


@pytest.mark.parametrize(("orders", "expected"), [((1, 1), True), ((1, 2), False), ((2, 2), True)])
def test_aromatic_nitrogen(orders, expected):
    graph = heavy_graph("ON1CC=CC1")
    graph.order[:2] = orders
    assert is_valid_aromatic_atom(graph, 1) == expected


def test_valence_of_nitrogen():
    graph = heavy_graph("CN(C)C")
    graph.charge[1], graph.order[:] = -3, [2, 2, 1]
    assert initial_values(graph)[1] >> 24 & 0xF == 5


def test_stereo_codes():
    first, second = (heavy_graph(smiles).stereo[1] for smiles in ("C[C@H](N)O", "C[C@@H](N)O"))
    assert {first, second} == {FIRST, SECOND}
    assert heavy_graph("CC(N)O").stereo[1] == NO_STEREO
    assert heavy_graph("C/C=C\\C").bond_stereo[1] == FIRST
    assert heavy_graph("C/C=C/C").bond_stereo[1] == SECOND


def test_codes_of_flat_atoms():
    origin, x, y = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    assert tetrahedral_code([x, y], origin) == NO_STEREO
    assert tetrahedral_code([x, y, (-1.0, -1.0, 0.0)], origin) == EITHER
    assert double_bond_code(y, origin, origin, x) == EITHER
    assert double_bond_code((-1.0, 0.0, 0.0), origin, x, (2.0, 0.0, 0.0)) == EITHER


@pytest.mark.parametrize(
    ("smiles", "coords", "code"),
    [
        ("CC=CC", [(-1, 0), (0, 0), (1, 0), (2, 0)], SECOND),
        ("CC=CC", [(-1, 0), (0, 0), (1, 0), (1.5, 1)], SECOND),
        ("CC=CC", [(-1, 0), (0, 0), (1, 0), (0.5, 1)], FIRST),
        ("CC=CC", [(-0.5, 1), (0, 0), (1, 0), (1.5, 1)], EITHER),
        ("CC=C(C)C", [(-1, 0), (0, 0), (1, 0), (1.5, 1), (1, -1)], SECOND),
        ("CC=C(C)C", [(-1, 0), (0, 0), (1, 0), (1, 1), (1.5, -1)], FIRST),
    ],
)
def test_codes_of_linear_bonds(smiles, coords, code):
    points = [(float(x), float(y), 0.0) for x, y in coords]
    assert linear_bond_code(points, (1, 2), [[0], list(range(3, len(points)))]) == code


@pytest.mark.parametrize(
    ("first", "second", "code"),
    [
        ([(-1, 1)], [(2, 1)], FIRST),
        ([(-1, 1)], [(2, -1)], SECOND),
        # Both substituents of an end on the same side, then the first aligned with the bond
        ([(-1, 1), (0, 1)], [(2, 1)], SECOND),
        ([(0, 1), (-1, 1)], [(2, 1)], FIRST),
        ([(-1, 0), (0, 1)], [(2, 1)], SECOND),
        ([(-1, 1)], [(2, 0), (1, 1)], SECOND),
        ([(-1, 0)], [(2, 1)], SECOND),
        ([(0, 0)], [(2, 1)], EITHER),
    ],
)
def test_codes_of_drawn_bonds(first, second, code):
    points = [(float(x), float(y), 0.0) for x, y in [(0, 0), (1, 0), *first, *second]]
    split = 2 + len(first)
    assert drawn_bond_code(points, (0, 1), [list(range(2, split)), list(range(split, len(points)))]) == code


@pytest.mark.parametrize(("smiles", "bond", "drawn"), [("CC(C)=NC", 2, True), ("CS(N)(=O)=NC", 3, False)])
def test_drawn_double_bonds(smiles, bond, drawn):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    assert convert(mol).order[bond] == 2
    assert (convert(mol).bond_stereo[bond] in (FIRST, SECOND)) == drawn


@pytest.mark.parametrize(
    ("smiles", "bond", "expected"), [("CC=NC", 1, True), ("CC=C=C", 1, False), ("CS(C)(=O)=NC", 4, False)],
)
def test_can_have_configuration(smiles, bond, expected):
    graph = heavy_graph(smiles)
    first, second = graph.ends[bond]
    neighbors = [[n for n in graph.neighbors(a) if n != b] for a, b in ((first, second), (second, first))]
    assert can_have_configuration(graph, bond, neighbors) == expected


def built(smiles):
    graph = heavy_graph(smiles)
    Builder(graph).build()
    return graph


def test_order_of_substituents():
    graph = built("C/C(N)=C/C")
    check_bond_stereo(graph, graph, [0] * 4)
    part = graph.copy()
    part.bonds[1].reverse()
    check_bond_stereo(part, graph, [0] * 4)
    assert part.coords == graph.coords


def test_double_bond_without_substituents():
    graph = built("C/C=C/C")
    part = graph.subgraph([1, 2], [1])
    check_bond_stereo(part, graph, [0])
    assert part.coords == graph.coords[1:3]


def test_double_bond_without_configuration():
    graph = built("CS(C)(=O)=NC")
    graph.bond_stereo[3], before = FIRST, list(graph.coords)
    check_bond_stereo(graph, graph, [0] * 5)
    assert graph.coords != before


def test_linear_double_bond():
    graph = heavy_graph("C/C=C/C")
    graph.coords = before = [(float(x), 0.0, 0.0) for x in range(4)]
    check_bond_stereo(graph, graph, [0] * 3)
    assert graph.coords == before


def test_superposition_of_single_points():
    assert superpose([(1.0, 2.0, 3.0)], [(0.0, 1.0, 0.0)], [(1.0, 1.0, 1.0)]) == ([(2.0, 2.0, 4.0)], 0.0)


@pytest.mark.parametrize(
    ("smiles", "atom", "hybrid", "count"), [("B", 0, SP2, 3), ("CB(C)C", 1, SP2, 0), ("[Be]", 0, SP, 1)],
)
def test_directions_of_flat_atoms(smiles, atom, hybrid, count):
    graph = heavy_graph(smiles)
    graph.hybrid[atom] = hybrid
    vectors = valence_vectors(graph, atom)
    assert [math.dist(vector, graph.coords[atom]) for vector in vectors] == pytest.approx([1.5] * count, abs=0.501)


def test_atoms_that_are_not_bonded():
    assert heavy_graph("CCC").bond_between(0, 2) == -1


def test_atom_without_hydrogens():
    graph = heavy_graph("CC")
    before = list(graph.coords)
    orient_hydrogens(graph, [0], True)
    assert graph.coords == before


@pytest.mark.parametrize("x", [0.01, 0.5, 1.0, 2.0, 3.0, 3.1])
def test_trigonometry(monkeypatch, x):
    sine, arccosine = pytest.approx(math.sin(x), rel=1e-15), pytest.approx(math.acos(x / 4), rel=1e-15)
    assert trigonometry.cos_sin(x) == (pytest.approx(math.cos(x), rel=1e-15), sine)
    assert (trigonometry.sine(x), trigonometry.arccosine(x / 4)) == (sine, arccosine)
    for compiled in (True, False):
        functions = trigonometry.rounded_sine, trigonometry.rounded_arccosine
        first, second = functions if compiled else (function.py_func for function in functions)
        assert (first(x), second(x / 4)) == (sine, arccosine)
    assert trigonometry.rounded_arccosine.py_func(math.cos(0.01)) == pytest.approx(0.01, rel=1e-12)
    monkeypatch.setattr(trigonometry, "_sine", trigonometry.rounded_sine)
    monkeypatch.setattr(trigonometry, "_arccosine", trigonometry.rounded_arccosine)
    assert (trigonometry.sine.py_func(x), trigonometry.arccosine.py_func(x / 4)) == (sine, arccosine)


def test_missing_intel_library(monkeypatch):
    def files(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(trigonometry, "files", files)
    assert trigonometry.load_intel() is None
    monkeypatch.setattr(trigonometry, "INTEL", None)
    name = "papyrus_conformers_test"
    assert trigonometry._register(name, "sine", trigonometry.rounded_sine).symbol == name
    assert trigonometry.cos_sin(1.0) == (math.cos(1.0), math.sin(1.0))


class Library(ctypes.CDLL):
    """Maths library of the system, with a function that only that of Intel has everywhere."""

    def sincos(self, angle, sine, cosine):
        sine._obj.value, cosine._obj.value = math.sin(angle.value), math.cos(angle.value)


def test_intel_library(monkeypatch):
    monkeypatch.setattr(trigonometry, "INTEL", Library(ctypes.util.find_library("m") or "ucrtbase"))
    assert trigonometry.cos_sin(1.0) == (math.cos(1.0), math.sin(1.0))
    assert trigonometry.get_intel("arccosine")(0.5) == pytest.approx(math.acos(0.5))
    assert trigonometry._register("papyrus_conformers_intel", "sine", None).symbol == "papyrus_conformers_intel"


def test_unreadable_intel_library(monkeypatch, tmp_path):
    path = SimpleNamespace(name=trigonometry.INTEL_LIBRARIES[0], locate=lambda: tmp_path / "missing")
    monkeypatch.setattr(trigonometry, "files", lambda name: [path])
    assert trigonometry.load_intel() is None


def test_random_numbers():
    random = SubtractiveRandom(13579)
    values = [random.uniform(-1, 1) for _ in range(1000)]
    assert all(-1 <= value < 1 for value in values)
    assert abs(sum(values)) < 100
    again = SubtractiveRandom(13579)
    assert [again.uniform(-1, 1) for _ in range(1000)] == values
    assert random.uniform(1, 1) == 1


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("smiles", ["CC(=O)Nc1ccccc1C#N", "C[C@H](N)C(=O)O", "OC1CCCCCCC1"])
def test_forces(smiles, compiled):
    graph = convert(Chem.MolFromSmiles(smiles))
    build_coordinates(graph)
    field = ForceField(graph)
    x = np.array(graph.coords) + np.random.default_rng(0).normal(0, 0.05, (len(graph), 3))
    for name, terms in (
        ("bond_energy", field.bonds),
        ("angle_energy", field.angles),
        ("torsion_energy", field.torsions),
        ("nonbonded_energy", (field.active, field.radii, field.flags)),
    ):
        function = getattr(kernels, name)
        function = function if compiled else function.py_func
        forces = np.zeros_like(x)
        function(x, *terms, forces)
        for atom in range(0, len(graph), 4):
            for axis in range(3):
                energies = []
                for shift in (-1e-5, 1e-5):
                    moved = x.copy()
                    moved[atom, axis] += shift
                    energies.append(function(moved, *terms, np.zeros_like(x)))
                assert forces[atom, axis] == pytest.approx((energies[0] - energies[1]) / 2e-5, abs=1e-2, rel=1e-3)


@pytest.mark.parametrize("compiled", [True, False])
def test_forces_of_superposed_atoms(compiled):
    angle_energy, nonbonded_energy = (
        function if compiled else function.py_func for function in (kernels.angle_energy, kernels.nonbonded_energy)
    )
    x, forces, one = np.zeros((3, 3)), np.zeros((3, 3)), np.ones(1)
    assert angle_energy(x, np.array([[0, 1, 2]]), one, one, forces) == 0.0
    x[2] = 8.0, 0.0, 0.0
    assert nonbonded_energy(x, np.arange(3), np.ones(3), np.zeros((3, 3), np.uint8), forces) == 0.0
    assert not forces.any()


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize(("angle", "expected"), [(0.5, 0.125), (0.0, 0.0), (math.pi - 2e-6, 4.9348)])
def test_out_of_plane_energy(angle, expected, compiled):
    function = kernels.torsion_energy if compiled else kernels.torsion_energy.py_func
    x = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1], [math.cos(angle), math.sin(angle), 1]], dtype=float)
    energy = function(x, np.array([[0, 1, 2, 3]]), np.zeros(1, np.int64), np.ones(1), np.zeros_like(x))
    assert energy == pytest.approx(expected, abs=1e-4)


def test_descend():
    graph = heavy_graph("CC(C)C(=O)Nc1ccccc1")
    field = ForceField(graph)
    start = np.random.default_rng(0).normal(0, 1.5, (len(graph), 3))
    terms = field.active, field.bonds, field.angles, field.torsions, field.radii, field.flags
    results = []
    for descend in (kernels.descend, kernels.descend.py_func):
        x = start.copy()
        assert descend(x, *terms, 0, 1e-4) == 0
        assert np.array_equal(x, start)
        assert descend(x, *terms, 30, 1e-4) == 30
        results.append(x)
    assert np.allclose(*results, atol=1e-6)
    before, after = (kernels.total_energy.py_func(x, *terms, np.zeros_like(x)) for x in (start, results[0]))
    assert after < before


@pytest.mark.parametrize("compiled", [True, False])
def test_descend_from_minimum(compiled):
    descend = kernels.descend if compiled else kernels.descend.py_func
    field = ForceField(heavy_graph("C"))
    terms = field.active, field.bonds, field.angles, field.torsions, field.radii, field.flags
    x = np.zeros((1, 3))
    assert descend(x, *terms, 100, 1e-4) == 2
    assert not x.any()


def test_undefined_parity():
    mol = Chem.MolFromSmiles("CC(F)O")
    mol.GetAtomWithIdx(0).SetIntProp("molParity", 3)
    assert convert(mol).stereo[0] == EITHER


def test_placeholders_are_new_atoms():
    builder = Builder(heavy_graph("[13CH3]C1CCCCC1"))
    ring = builder.build_ring(builder.perception.rings[0])
    builder.add_templates(ring, skip_ring_bonds=True)
    assert ring.number[-1] == TEMPLATE
    assert ring.isotope[-1] == 0
    size = len(ring)
    builder.add_templates(ring, skip_ring_bonds=True)
    assert len(ring) == size


def test_placeholder_replaced_by_its_atom():
    builder = Builder(heavy_graph("CCO"))
    whole = builder.build_chain([0, 1])
    builder.add_templates(whole, skip_ring_bonds=False)
    assert whole.number == [6, 6, TEMPLATE]
    assert builder.fuse(whole, builder.build_chain([1, 2])) is whole
    assert whole.number == [6, 6, 8]


def test_fifth_neighbor():
    mol = Chem.MolFromSmiles("C[PH](C)(C)C")
    first, second = (generate_3d(mol, add_hs=True).GetConformer().GetPositions() for _ in range(2))
    assert np.array_equal(first, second)
    random = SubtractiveRandom()
    first, second = (generate_3d(mol, add_hs=True, random=random).GetConformer().GetPositions() for _ in range(2))
    assert not np.allclose(first, second)


def test_directions_of_fifth_neighbor():
    graph = convert(Chem.MolFromSmiles("C[PH](C)(C)C"))
    graph.hybrid[1] = SP3
    assert valence_vectors(graph, 1) == []
    (vector,) = valence_vectors(graph, 1, random=SubtractiveRandom())
    assert math.dist(vector, graph.coords[1]) == pytest.approx(1.0)


@pytest.mark.parametrize("is_reversed", [True, False])
def test_equatorial_position_without_dihedral(is_reversed):
    graph = heavy_graph("CC1CCC1")
    graph.number[0] = TEMPLATE
    graph.coords[1], graph.coords[4] = (1.0, 1.0, -2.0), (0.0, 0.0, 0.0)
    vectors = [(0.0, -1.0, 1.0), (0.0, 1.0, -1.0)][::-1 if is_reversed else 1]
    expected = list(vectors)
    _sort_by_equatorial(graph, 4, vectors)
    assert vectors == expected


@pytest.mark.parametrize(
    ("smiles", "atom", "expected"),
    [
        ("CC(N)O", 1, True),
        ("COP(=O)(O)OCC", 2, False),
        ("COP(=O)(C)OCC", 2, True),
        ("CP(CC)CCC", 1, True),
        ("CS(=O)CC", 1, True),
        ("C[S+]([O-])CC", 1, True),
        ("C[S+](CC)CCC", 1, False),
        ("CO[S+](=O)(C)CC", 2, True),
        ("O[S+](=O)(C)CC", 1, False),
        ("C[P+](CC)(CCC)CCCC", 1, True),
        ("CSC", 1, False),
        ("CN(CC)CCC", 1, True),
        ("CB(CC)CCC", 1, False),
    ],
)
def test_can_have_stereo(smiles, atom, expected):
    assert can_have_stereo(convert(Chem.MolFromSmiles(smiles)), atom) == expected

@pytest.mark.parametrize(("smiles", "code"), [("C/C=C/C", SECOND), ("C/C=C\\C", FIRST)])
def test_mol_block_without_coordinates(smiles, code):
    mol = Chem.MolFromSmiles(smiles)
    empty = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol))
    empty.GetConformer().SetPositions(np.zeros((4, 3)))
    empty.GetBondWithIdx(1).SetStereoAtoms(0, 3)
    empty.GetBondWithIdx(1).SetStereo(mol.GetBondWithIdx(1).GetStereo())
    assert convert(empty).bond_stereo[1] == code


def test_hydrogen_of_phosphorus():
    mol = generate_3d(Chem.MolFromSmiles("CO[PH](=O)O"), add_hs=True)
    distances = Chem.Get3DDistanceMatrix(mol)
    hydrogen = next(a for a in mol.GetAtomWithIdx(2).GetNeighbors() if a.GetAtomicNum() == 1)
    assert distances[2, hydrogen.GetIdx()] < 1.6


def test_local_minimization():
    graph = convert(Chem.MolFromSmiles("CCCCCCCCCCCC[C@H](F)Cl"))
    build_coordinates(graph)
    before = list(graph.coords)
    field = ForceField(graph)
    field.restrict({12, 13, 14}, set(range(12)))
    field.minimize(50)
    assert graph.coords[0] == before[0]
    assert graph.coords[12] != before[12]
