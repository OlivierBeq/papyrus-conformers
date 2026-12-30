# -*- coding: utf-8 -*-

"""Placement of hydrogens around the atoms of molecules that already have 2D or 3D coordinates."""

from collections.abc import Callable, Iterable

import numpy as np
from rdkit import Chem

from papyrus_conformers import engine
from papyrus_conformers.compilation import process
from papyrus_conformers.conversion import check_coordinates, check_molecule, convert, get_positions, set_coordinates
from papyrus_conformers.elements import covalent_radius
from papyrus_conformers.geometry import (
    Point,
    add,
    distance,
    scale,
    second_shell,
    set_length,
    subtract,
    superpose,
    valence_vectors,
)
from papyrus_conformers.graph import SP, Graph
from papyrus_conformers.perception import Perception
from papyrus_conformers.reader import read_graph
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.tables import pack_random

FITTED_LENGTH = 1.5

# Directions around atoms in 2D: outside of rings, in rings and without neighbors
CHAIN_DIRECTIONS = ((-0.5, 0.87, 0.0), (-0.5, -0.87, 0.0), (-1.0, 0.0, 0.0))
RING_DIRECTIONS = ((-0.5, 0.87, 0.0), (-0.5, -0.87, 0.0), (0.5, 0.87, 0.0))
LONE_DIRECTIONS = ((1.0, 0.0, 0.0), (-0.5, 0.87, 0.0), (-0.5, -0.87, 0.0))


def add_hydrogens(mol: Chem.Mol | Iterable[Chem.Mol]) -> Chem.Mol | list[Chem.Mol | None]:
    """Add the implicit hydrogens of a molecule, placed around its 2D or 3D coordinates.

    Hydrogens that are already explicit are only moved if others are added to the same atom.

    :param mol: molecule to add hydrogens to, left untouched, or several ones
    :return: a copy of the molecule with explicit hydrogens, or a list of them with None for those that are not valid
    :raises ConformerGenerationError: if the only molecule is not valid
    """
    return process(mol, ["read", "locate"], _add_hydrogens)


def _add_hydrogens(mol: Chem.Mol, is_compiled: bool) -> Chem.Mol:
    check_molecule(mol)
    graph = read_graph(mol, has_configurations=False) if is_compiled else convert(mol)
    result = Chem.Mol(mol)
    result.UpdatePropertyCache(strict=False)
    result = Chem.AddHs(result)
    if mol.GetNumConformers():
        locate_hydrogens(graph, mol)
        coords = graph[4] if isinstance(graph, tuple) else np.array(graph.coords)
        set_coordinates(result, coords, mol.GetConformer().Is3D())
    return result


def locate_hydrogens(graph: Graph | tuple, mol: Chem.Mol) -> None:
    """Set the coordinates of a graph, compiled or not, from its molecule, around which added hydrogens are placed."""
    points = get_positions(mol)
    check_coordinates(points)
    if isinstance(graph, tuple):
        graph[4][: len(points)] = points
    else:
        graph.coords[: len(points)] = map(tuple, points.tolist())
    if len(points) != 1 and not points.any():
        return
    is_3d = mol.GetConformer().Is3D()
    if isinstance(graph, tuple):
        engine.locate_hydrogens(graph, len(points), is_3d, pack_random())
    else:
        orient_hydrogens(graph, sorted({graph.neighbors(atom)[0] for atom in range(len(points), len(graph))}), is_3d)


def orient_hydrogens(graph: Graph, atoms: list[int], is_3d: bool) -> None:
    """Place all the hydrogens of some atoms of a molecule, as `engine.locate_hydrogens` does on compiled graphs.

    :param graph: molecule with explicit hydrogens, whose other atoms have coordinates
    :param atoms: atoms to place the hydrogens of
    :param is_3d: are the coordinates in 3D rather than 2D
    """
    perception = Perception(graph)
    random = SubtractiveRandom()

    def bulk(atom: int) -> int:
        return 10 * graph.degree(atom) + sum(bond in perception.ring_bonds for bond in graph.bonds[atom])

    for atom in atoms:
        hydrogens = [nbr for nbr in graph.neighbors(atom) if graph.is_hydrogen(nbr)]
        if not hydrogens or graph.is_hydrogen(atom):
            continue
        if is_3d:
            vectors = valence_vectors(graph, atom, FITTED_LENGTH, bulk=bulk, random=random)
        else:
            vectors = _drawn_vectors(graph, atom, perception, bulk, random)
        center = graph.coords[atom]
        for i, hydrogen in enumerate(hydrogens if vectors else []):
            point = vectors[i] if i < len(vectors) else add(vectors[-1], (0.5, 0.5, 0.5 * is_3d))
            length = 1.0
            if is_3d:
                length = covalent_radius(graph.number[atom]) + covalent_radius(graph.number[hydrogen])
            graph.coords[hydrogen] = add(center, set_length(subtract(point, center), length))


def _drawn_vectors(
    graph: Graph, atom: int, perception: Perception, bulk: Callable[[int], int], random: SubtractiveRandom,
) -> list[Point]:
    """Get positions in 2D for the hydrogens of an atom."""
    center, degree = graph.coords[atom], graph.degree(atom)
    placed = [nbr for nbr in graph.neighbors(atom) if not graph.is_hydrogen(nbr)]
    in_ring = sum(bond in perception.ring_bonds for bond in graph.bonds[atom])
    if not placed:
        vectors = [add(center, direction) for direction in LONE_DIRECTIONS]
    elif len(placed) == 1:
        if graph.hybrid[atom] == SP:
            return [add(center, _direction(graph, placed[0], atom))]
        vectors = _around_one(graph, atom, placed[0], CHAIN_DIRECTIONS if in_ring < 2 else RING_DIRECTIONS)
    elif len(placed) == 2:
        # Hydrogens are opposite to both neighbors in rings
        first, second = sorted(placed, key=bulk)
        away = [_direction(graph, nbr, atom) for nbr in (first, second)]
        if in_ring < 2 or degree < 4:
            middle = set_length(add(*away))
            away = [middle, set_length(add(_direction(graph, atom, first), middle))]
        vectors = [add(center, direction) for direction in away[: degree - 2]]
    else:
        outer = _outer_neighbors(graph, atom, placed, perception) if len(placed) == in_ring == 3 else []
        first, second = outer or sorted(placed[:3], key=bulk)[:2]
        vectors = [add(center, set_length(add(_direction(graph, atom, first), _direction(graph, atom, second))))]
    for _ in range(degree - len(placed) - len(vectors)):
        x, y, _ = (random.uniform(-0.5, 0.5) for _ in range(3))
        vectors.append(add(center, set_length((x, y, 0.0))))
    return vectors


def _direction(graph: Graph, start: int, end: int) -> Point:
    return set_length(subtract(graph.coords[end], graph.coords[start]))


def _around_one(graph: Graph, atom: int, neighbor: int, directions: tuple[Point, ...]) -> list[Point]:
    """Get positions around an atom with a single neighbor, the first being trans to the next atom."""
    coords, center = graph.coords, graph.coords[atom]
    first = distance(center, coords[neighbor])
    targets, template = [center, coords[neighbor]], [(0.0, 0.0, 0.0), (first, 0.0, 0.0)]
    other = second_shell(graph, atom, neighbor) if 2 <= graph.degree(neighbor) <= 3 else None
    if other is not None:
        second = distance(coords[neighbor], coords[other])
        targets.append(coords[other])
        template.append((first + 0.5 * second, -0.87 * second, 0.0))
    points = [scale(direction, FITTED_LENGTH) for direction in directions]
    return superpose(targets, template, points)[0][: graph.degree(atom) - 1]


def _outer_neighbors(graph: Graph, atom: int, placed: list[int], perception: Perception) -> list[int]:
    """Get the neighbors of an atom shared by two rings that are not along the bond between these rings."""
    counts = [sum(graph.bond_between(atom, nbr) in ring for ring in perception.rings) for nbr in placed]
    return [nbr for nbr, count in zip(placed, counts, strict=True) if count == 1] if sorted(counts) == [1, 1, 2] else []
