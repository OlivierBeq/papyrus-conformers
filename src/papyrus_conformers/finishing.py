# -*- coding: utf-8 -*-

"""Placement of hydrogens, relief of bumps and correction of stereochemistry of built molecules."""

from papyrus_conformers.builder import atom_code, check_bond_stereo, ideal_length
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.geometry import add, norm, normalize, scale, subtract, valence_vectors
from papyrus_conformers.graph import FIRST, SECOND, Graph
from papyrus_conformers.rng import SubtractiveRandom

BUMP_ENERGY = 100.0
BUMP_ITERATIONS = 200
ITERATIONS = 1000
LOCAL_RADIUS = 7


def finish(graph: Graph, ring_sizes: list[int], random: SubtractiveRandom | None = None) -> None:
    """Place the hydrogens of a molecule and clean it up.

    :param graph: molecule, whose heavy atoms have been placed
    :param ring_sizes: size of the smallest ring of each bond, 0 if it is acyclic
    :param random: generator of the directions of the fifth and next neighbors of atoms
    """
    place_hydrogens(graph, ring_sizes, random)
    iterations = BUMP_ITERATIONS if relieve_bumps(graph) else ITERATIONS
    check_bond_stereo(graph, graph, ring_sizes)
    if not check_atom_stereo(graph, iterations):
        check_bond_stereo(graph, graph, ring_sizes)
    # Atoms are always slightly moved at the end
    ForceField(graph).minimize(0)


def place_hydrogens(graph: Graph, ring_sizes: list[int], random: SubtractiveRandom | None = None) -> None:
    """Place hydrogens along the free directions around their neighbors."""

    def bulk(atom: int) -> int:
        return 10 * graph.degree(atom) + sum(ring_sizes[bond] > 0 for bond in graph.bonds[atom])

    for atom in range(len(graph)):
        hydrogens = [nbr for nbr in graph.neighbors(atom) if graph.is_hydrogen(nbr)]
        if not hydrogens or graph.is_hydrogen(atom):
            continue
        vectors = valence_vectors(graph, atom, bulk=bulk, random=random)
        center = graph.coords[atom]
        for i, hydrogen in enumerate(hydrogens if vectors else []):
            direction = subtract(vectors[min(i, len(vectors) - 1)], center)
            factor = ideal_length(graph, atom, hydrogen) / norm(direction)
            graph.coords[hydrogen] = add(center, scale(direction, factor))


def relieve_bumps(graph: Graph) -> bool:
    """Minimize the energy of a molecule if atoms are too close and tell if there were any."""
    field = ForceField(graph)
    if field.nonbonded_energy() <= BUMP_ENERGY:
        return False
    field.minimize(BUMP_ITERATIONS)
    return True


def check_atom_stereo(graph: Graph, iterations: int) -> bool:
    """Invert the stereocenters whose configuration is wrong and tell if there were none."""
    wrong = []
    for atom in range(len(graph)):
        # Inverting a stereocenter may change the configuration of the next ones
        if _is_wrong(graph, atom):
            invert_center(graph, atom)
            wrong.append(atom)
    for atom in wrong:
        if _is_wrong(graph, atom):
            minimize_around(graph, atom, iterations)
    return not wrong


def _is_wrong(graph: Graph, atom: int) -> bool:
    # Acids are inverted in all cases
    return graph.stereo[atom] in (FIRST, SECOND) and (
        is_acid(graph, atom) or atom_code(graph, atom) != graph.stereo[atom]
    )


def is_acid(graph: Graph, atom: int) -> bool:
    """Tell if an atom is the phosphorus or sulfur of an acid, whose oxygens are equivalent."""
    if graph.number[atom] not in (15, 16):
        return False
    oxygens = [nbr for nbr in graph.neighbors(atom) if graph.number[nbr] == 8]
    return sum(all(n == atom or graph.is_hydrogen(n) for n in graph.neighbors(nbr)) for nbr in oxygens) > 1


def invert_center(graph: Graph, atom: int) -> None:
    """Invert a stereocenter by moving it across the plane of three of its neighbors."""
    coords, nbrs = graph.coords, graph.neighbors(atom)
    if len(nbrs) == 3:
        total = (0.0, 0.0, 0.0)
        for nbr in nbrs:
            total = add(total, subtract(coords[atom], coords[nbr]))
        coords[atom] = subtract(coords[atom], normalize(total))
    elif len(nbrs) == 4:
        moved = min(nbrs, key=graph.degree)
        shift = subtract(coords[moved], coords[atom])
        coords[atom] = subtract(coords[atom], shift)
        coords[moved] = subtract(coords[atom], shift)


def minimize_around(graph: Graph, atom: int, iterations: int) -> None:
    """Minimize the energy of the surroundings of an atom."""
    seen, near, level, distance = {atom}, {atom}, [atom], 0
    while level:
        level = [nbr for center in level for nbr in graph.neighbors(center) if nbr not in seen and not seen.add(nbr)]
        distance += 1
        if distance <= LOCAL_RADIUS:
            near.update(level)
    field = ForceField(graph)
    field.restrict(near, seen - near)
    field.minimize(iterations)
