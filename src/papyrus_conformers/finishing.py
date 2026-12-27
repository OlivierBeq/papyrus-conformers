# -*- coding: utf-8 -*-

"""Placement of hydrogens, relief of bumps and correction of stereochemistry of built molecules."""

from papyrus_conformers.builder import atom_code, check_bond_stereo, ideal_length
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.geometry import add, norm, normalize, scale, subtract, valence_vectors
from papyrus_conformers.graph import FIRST, NO_STEREO, SECOND, Graph

BUMP_ENERGY = 100.0
BUMP_ITERATIONS = 200
ITERATIONS = 1000
LOCAL_RADIUS = 7
CARBON_HYDROGEN_LENGTH = 1.07


def finish(graph: Graph, ring_sizes: list[int]) -> None:
    """Place the hydrogens of a molecule and clean it up.

    :param graph: molecule, whose heavy atoms have been placed
    :param ring_sizes: size of the smallest ring of each bond, 0 if it is acyclic
    """
    place_hydrogens(graph, ring_sizes)
    iterations = BUMP_ITERATIONS if relieve_bumps(graph) else ITERATIONS
    check_bond_stereo(graph, graph, ring_sizes)
    if not check_atom_stereo(graph, iterations):
        check_bond_stereo(graph, graph, ring_sizes)
    # Atoms are always slightly moved at the end
    ForceField(graph).minimize(0)
    update_carbon_hydrogens(graph)


def place_hydrogens(graph: Graph, ring_sizes: list[int]) -> None:
    """Place hydrogens along the free directions around their neighbors."""

    def bulk(atom: int) -> int:
        return 10 * graph.degree(atom) + sum(ring_sizes[bond] > 0 for bond in graph.bonds[atom])

    for atom in range(len(graph)):
        hydrogens = [nbr for nbr in graph.neighbors(atom) if graph.is_hydrogen(nbr)]
        if not hydrogens or graph.is_hydrogen(atom):
            continue
        vectors = valence_vectors(graph, atom, bulk=bulk)
        center = graph.coords[atom]
        for i, hydrogen in enumerate(hydrogens if vectors else []):
            direction = subtract(vectors[min(i, len(vectors) - 1)], center)
            factor = ideal_length(graph, atom, hydrogen) / norm(direction)
            graph.coords[hydrogen] = add(center, scale(direction, factor))


def update_carbon_hydrogens(graph: Graph) -> None:
    """Place again the hydrogens left out of the force field."""
    for atom in range(len(graph)):
        if graph.number[atom] != 6 or graph.stereo[atom] != NO_STEREO:
            continue
        hydrogens = [nbr for nbr in graph.neighbors(atom) if graph.is_hydrogen(nbr)]
        if hydrogens:
            vectors = valence_vectors(graph, atom, CARBON_HYDROGEN_LENGTH)
            for hydrogen, vector in zip(hydrogens, vectors, strict=False):
                graph.coords[hydrogen] = vector


def relieve_bumps(graph: Graph) -> bool:
    """Minimize the energy of a molecule if atoms are too close and tell if there were any."""
    field = ForceField(graph)
    if field.nonbonded_energy() <= BUMP_ENERGY:
        return False
    field.minimize(BUMP_ITERATIONS)
    update_carbon_hydrogens(graph)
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
    return graph.stereo[atom] in (FIRST, SECOND) and atom_code(graph, atom) != graph.stereo[atom]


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
    near, level = {atom}, [atom]
    for _ in range(LOCAL_RADIUS):
        level = [nbr for center in level for nbr in graph.neighbors(center) if nbr not in near and not near.add(nbr)]
    field = ForceField(graph)
    field.restrict(near)
    field.minimize(iterations)
    update_carbon_hydrogens(graph)
