# -*- coding: utf-8 -*-

"""Placement of hydrogens, relief of bumps and correction of stereochemistry of built molecules."""

from papyrus_conformers.builder import atom_code, check_bond_stereo, ideal_length
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.geometry import add, norm, normalize, scale, subtract, valence_vectors
from papyrus_conformers.graph import FIRST, SECOND, Graph, valence_type
from papyrus_conformers.rng import SubtractiveRandom

BUMP_ENERGY = 100.0
BUMP_ITERATIONS = 200
ITERATIONS = 1000
LOCAL_RADIUS = 7
PNICTOGENS = (15, 33, 83)
CHALCOGENS = (16, 34, 52)


def finish(
    graph: Graph, ring_sizes: list[int], random: SubtractiveRandom | None = None, fast: bool = False,
) -> None:
    """Place the hydrogens of a molecule and clean it up.

    :param graph: molecule, whose heavy atoms have been placed
    :param ring_sizes: size of the smallest ring of each bond, 0 if it is acyclic
    :param random: generator of the directions of the fifth and next neighbors of atoms
    :param fast: should energies be minimized in fewer steps
    """
    place_hydrogens(graph, ring_sizes, random)
    iterations = BUMP_ITERATIONS if relieve_bumps(graph, fast) else ITERATIONS
    check_bond_stereo(graph, graph, ring_sizes)
    if not check_atom_stereo(graph, iterations, fast):
        check_bond_stereo(graph, graph, ring_sizes)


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


def relieve_bumps(graph: Graph, fast: bool = False) -> bool:
    """Minimize the energy of a molecule if atoms are too close and tell if there were any."""
    field = ForceField(graph)
    if field.nonbonded_energy() <= BUMP_ENERGY:
        return False
    field.minimize(BUMP_ITERATIONS, fast=fast)
    return True


def check_atom_stereo(graph: Graph, iterations: int, fast: bool = False) -> bool:
    """Invert the stereocenters whose configuration is wrong and tell if there were none."""
    wrong = []
    for atom in range(len(graph)):
        # Inverting a stereocenter may change the configuration of the next ones
        if _is_wrong(graph, atom):
            invert_center(graph, atom)
            wrong.append(atom)
    for atom in wrong:
        if _is_wrong(graph, atom):
            minimize_around(graph, atom, iterations, fast)
    return not wrong


def _is_wrong(graph: Graph, atom: int) -> bool:
    # Acids and sulfoniums are inverted in all cases
    return graph.stereo[atom] in (FIRST, SECOND) and (
        not can_have_stereo(graph, atom) or atom_code(graph, atom) != graph.stereo[atom]
    )


def can_have_stereo(graph: Graph, atom: int) -> bool:
    """Tell if an atom can be a stereocenter, which some phosphorus and sulfur atoms cannot, e.g. those of acids."""
    # Charged atoms follow the rules of the neutral element with as many electrons
    kind, nbrs = valence_type(graph.number[atom], graph.charge[atom]), graph.neighbors(atom)
    if kind == 7:
        return True
    if len(nbrs) - graph.explicit_hydrogens(atom) < 3:
        return False
    orders = [graph.order[bond] for bond in graph.bonds[atom]]
    single, double = orders.count(1), orders.count(2)
    if kind in (6, 14) or graph.number[atom] == kind == 15 and len(nbrs) == 3:
        if single == len(nbrs):
            return True
    if kind in CHALCOGENS:
        is_bonded = single == 2 and double in (1, 2)
    elif kind in PNICTOGENS:
        is_oxide = graph.charge[atom] == 1 and any(graph.charge[nbr] == -1 for nbr in nbrs)
        is_bonded = single in (2, 3) and double == 1 or single == 3 and is_oxide
    else:
        return False
    oxygens = [nbr for nbr in nbrs if graph.number[nbr] == 8]
    terminal = sum(all(n == atom or graph.is_hydrogen(n) for n in graph.neighbors(nbr)) for nbr in oxygens)
    return is_bonded and terminal < 2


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


def minimize_around(graph: Graph, atom: int, iterations: int, fast: bool = False) -> None:
    """Minimize the energy of the surroundings of an atom."""
    seen, near, level, distance = {atom}, {atom}, [atom], 0
    while level:
        level = [nbr for center in level for nbr in graph.neighbors(center) if nbr not in seen and not seen.add(nbr)]
        distance += 1
        if distance <= LOCAL_RADIUS:
            near.update(level)
    field = ForceField(graph)
    field.restrict(near, seen - near)
    field.minimize(iterations, fast=fast)
