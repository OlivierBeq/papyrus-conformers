# -*- coding: utf-8 -*-

"""Perception of rings, aromaticity, hybridization and chains."""

from collections import deque
from itertools import combinations

from papyrus_conformers.graph import SP, SP2, SP3, Graph, valence_type

PNICTOGENS_WITH_VALENCE = (15, 83)
CHALCOGENS = (16, 34, 52)


class Perception:
    """Rings, chains and assemblies of a graph, whose aromatic flags and hybridizations are set.

    Rings, chains and assemblies are sets of bonds.
    """

    def __init__(self, graph: Graph) -> None:
        """Perceive a graph."""
        self.graph = graph
        self.fragments = find_fragments(graph)
        self.ring_bonds = find_ring_bonds(graph)
        self.ring_assemblies = connected_bonds(graph, self.ring_bonds)
        self.smallest_rings = self._find_smallest_rings()
        self.rings = self.smallest_rings + self._find_additional_rings()
        self._find_aromatic_rings()
        for atom in range(len(graph)):
            graph.hybrid[atom] = hybridization(graph, atom)

    def _find_smallest_rings(self) -> list[frozenset[int]]:
        """Find a smallest set of smallest rings."""
        graph = self.graph
        count = len(graph.ends) - len(graph) + len(self.fragments)
        uncovered, rings = set(self.ring_bonds), []
        while len(rings) < count and uncovered:
            ring = smallest_ring(graph, min(uncovered), self.ring_bonds)
            rings.append(ring)
            uncovered -= ring
        if len(rings) < count:
            self._complete_rings(rings, count)
        return rings

    def _complete_rings(self, rings: list[frozenset[int]], count: int) -> None:
        """Add the smallest rings independent from those found, for systems such as cages."""
        basis: dict[int, int] = {}

        def is_independent(ring: frozenset[int]) -> bool:
            vector = sum(1 << bond for bond in ring)
            while vector:
                top = vector.bit_length() - 1
                if top not in basis:
                    basis[top] = vector
                    return True
                vector ^= basis[top]
            return False

        for ring in rings:
            is_independent(ring)
        for ring in candidate_rings(self.graph, self.ring_bonds):
            if len(rings) == count:
                break
            if ring not in rings and is_independent(ring):
                rings.append(ring)

    def _find_additional_rings(self) -> list[frozenset[int]]:
        """Find the outer rings of fused systems that are not larger than the largest ring of their assembly."""
        if len(self.ring_assemblies) >= 100:
            return []
        extra: list[frozenset[int]] = []
        for assembly in self.ring_assemblies:
            rings = [ring for ring in self.smallest_rings if ring <= assembly]
            limit = max(len(ring) for ring in rings)
            unshared = {bond for bond in assembly if sum(bond in ring for ring in rings) == 1}
            uncovered = set(unshared)
            for bond in sorted(unshared):
                if bond not in uncovered:
                    continue
                try:
                    outer = smallest_ring(self.graph, bond, unshared)
                except ValueError:
                    continue
                uncovered -= outer
                if len(outer) <= limit and outer not in rings:
                    extra.append(outer)
        return extra

    def _find_aromatic_rings(self) -> None:
        """Set the aromatic flags of the bonds."""
        graph = self.graph
        for bond in range(len(graph.ends)):
            graph.aromatic[bond] = False
        marked: set[int] = set()
        excluded: set[int] = set()

        def mark(index: int) -> None:
            marked.add(index)
            for bond in self.rings[index]:
                graph.aromatic[bond] = True

        while True:
            changed = True
            while changed:
                changed = False
                for i, ring in enumerate(self.rings):
                    if i in marked or i in excluded:
                        continue
                    verdict = is_aromatic_ring(graph, ring, self.ring_bonds)
                    if verdict is None:
                        excluded.add(i)
                    elif verdict:
                        mark(i)
                        changed = True
            queue = set()
            candidates = [i for i in range(len(self.smallest_rings)) if i not in marked and i not in excluded]
            for i, j in combinations(candidates, 2):
                if self.rings[i] & self.rings[j]:
                    if is_aromatic_ring(graph, self.rings[i] ^ self.rings[j], self.ring_bonds):
                        queue.update((i, j))
            if not queue:
                break
            for i in sorted(queue):
                mark(i)


def smallest_ring_sizes(graph: Graph, rings: list[frozenset[int]]) -> list[int]:
    """Get the size of the smallest ring of each bond, 0 if it is acyclic."""
    return [min((len(ring) for ring in rings if bond in ring), default=0) for bond in range(len(graph.ends))]


def find_fragments(graph: Graph) -> list[list[int]]:
    """Get the atoms of each connected component."""
    seen: set[int] = set()
    fragments = []
    for start in range(len(graph)):
        if start in seen:
            continue
        seen.add(start)
        fragment = [start]
        for atom in fragment:
            for nbr in graph.neighbors(atom):
                if nbr not in seen:
                    seen.add(nbr)
                    fragment.append(nbr)
        fragments.append(sorted(fragment))
    return fragments


def find_ring_bonds(graph: Graph) -> set[int]:
    """Get the bonds that are not bridges of the graph."""
    depth = [-1] * len(graph)
    low = [0] * len(graph)
    result = set(range(len(graph.ends)))
    for root in range(len(graph)):
        if depth[root] >= 0:
            continue
        depth[root] = low[root] = 0
        stack = [(root, -1, iter(graph.bonds[root]))]
        while stack:
            atom, via, bonds = stack[-1]
            for bond in bonds:
                if bond == via:
                    continue
                nbr = graph.other(bond, atom)
                if depth[nbr] >= 0:
                    low[atom] = min(low[atom], depth[nbr])
                else:
                    depth[nbr] = low[nbr] = depth[atom] + 1
                    stack.append((nbr, bond, iter(graph.bonds[nbr])))
                    break
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[atom])
                    if low[atom] > depth[parent]:
                        result.discard(via)
    return result


def connected_bonds(graph: Graph, bonds: set[int]) -> list[frozenset[int]]:
    """Group bonds sharing atoms."""
    remaining = set(bonds)
    groups = []
    for start in sorted(bonds):
        if start not in remaining:
            continue
        remaining.discard(start)
        group = [start]
        for bond in group:
            for atom in graph.ends[bond]:
                for other in graph.bonds[atom]:
                    if other in remaining:
                        remaining.discard(other)
                        group.append(other)
        groups.append(frozenset(group))
    return groups


def smallest_ring(graph: Graph, bond: int, ring_bonds: set[int]) -> frozenset[int]:
    """Find the first of the smallest rings containing a bond, searching breadth first from both of its ends."""
    depth = dict.fromkeys(graph.ends[bond], 0)
    side = {atom: atom for atom in depth}
    queue = deque(depth)
    closures: list[tuple[int, int, int]] = []

    def trace(atom: int) -> set[int]:
        # Among equivalent paths, follow the last bond of each atom
        path = set()
        while depth[atom]:
            for other in reversed(graph.bonds[atom]):
                nbr = graph.other(other, atom)
                if other in ring_bonds and depth.get(nbr) == depth[atom] - 1 and side[nbr] == side[atom]:
                    path.add(other)
                    atom = nbr
                    break
        return path

    while queue:
        atom = queue.popleft()
        if closures and depth[atom] > depth[closures[0][0]]:
            break
        for other in graph.bonds[atom]:
            nbr = graph.other(other, atom)
            if other == bond or other not in ring_bonds:
                continue
            if nbr not in depth:
                depth[nbr] = depth[atom] + 1
                side[nbr] = side[atom]
                queue.append(nbr)
            elif side[nbr] != side[atom]:
                closures.append((atom, nbr, other))
    if not closures:
        raise ValueError("The bond is not in a ring")
    first, second, closure = min(closures, key=lambda ends: depth[ends[0]] + depth[ends[1]])
    return frozenset(trace(first) | trace(second) | {bond, closure})


def candidate_rings(graph: Graph, ring_bonds: set[int]) -> list[frozenset[int]]:
    """Get rings made of a bond and the shortest paths from its ends to an atom, by increasing size."""
    rings = {}
    atoms = sorted({atom for bond in ring_bonds for atom in graph.ends[bond]})
    for root in atoms:
        via = {root: -1}
        queue = deque([root])
        while queue:
            atom = queue.popleft()
            for bond in graph.bonds[atom]:
                nbr = graph.other(bond, atom)
                if bond in ring_bonds and nbr not in via:
                    via[nbr] = bond
                    queue.append(nbr)
        paths = {}
        for atom in via:
            path, current = set(), atom
            while current != root:
                path.add(via[current])
                current = graph.other(via[current], current)
            paths[atom] = path
        for bond in sorted(ring_bonds):
            first, second = graph.ends[bond]
            if first in paths and second in paths and bond not in paths[first] and bond not in paths[second]:
                if not paths[first] & paths[second]:
                    rings.setdefault(frozenset(paths[first] | paths[second] | {bond}))
    return sorted((ring for ring in rings if is_ring(graph, ring)), key=len)


def is_ring(graph: Graph, bonds: frozenset[int]) -> bool:
    """Tell if bonds form a single cycle."""
    count: dict[int, int] = {}
    for bond in bonds:
        for atom in graph.ends[bond]:
            count[atom] = count.get(atom, 0) + 1
    return all(value == 2 for value in count.values()) and len(connected_bonds(graph, set(bonds))) == 1


def lone_pairs(graph: Graph, atom: int) -> int:
    """Get the number of lone pairs of an atom."""
    kind = valence_type(graph.number[atom], graph.charge[atom])
    electrons = {5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 14: 4, 15: 5, 16: 6, 33: 5, 34: 6, 52: 6, 83: 5}.get(kind, 0)
    used = graph.sum_bond_order(atom) + graph.implicit[atom] + (graph.radical[atom] == 2)
    return max((electrons - used) // 2, 0)


def pi_electrons(graph: Graph, atom: int, ring_bonds: set[int]) -> int:
    """Get the number of electrons an atom gives to the pi system of a ring."""
    if graph.is_aromatic(atom):
        return 1
    doubles = [bond for bond in graph.bonds[atom] if graph.order[bond] == 2]
    if doubles:
        partner = graph.other(doubles[0], atom)
        # Electronegative atoms outside of the ring keep the electrons of the double bond
        is_withdrawing = doubles[0] not in ring_bonds and graph.number[partner] in (7, 8, 16)
        return 0 if is_withdrawing and graph.number[atom] == 6 else 1
    if any(graph.order[bond] == 3 for bond in graph.bonds[atom]):
        return 1
    return 2 if lone_pairs(graph, atom) else 0


def is_valid_aromatic_atom(graph: Graph, atom: int) -> bool:
    """Tell if an atom can be part of an aromatic ring."""
    kind = valence_type(graph.number[atom], graph.charge[atom])
    degree = graph.degree(atom) + graph.implicit[atom]
    total = graph.sum_bond_order(atom) + graph.implicit[atom]
    double = sum(graph.order[bond] == 2 for bond in graph.bonds[atom])
    if kind in (5, 13, 31):
        return degree <= 3 and total <= 3
    if kind == 6:
        return degree <= 3 and graph.hydrogens(atom) <= 1 and double <= 1 and total <= 4
    if kind == 7:
        if graph.degree(atom) < 3:
            return total <= 4
        if double == 1:
            return False
        if double == 2:
            return any(
                graph.order[bond] == 2 and graph.number[graph.other(bond, atom)] == 8 for bond in graph.bonds[atom]
            )
        return total <= 4
    if kind == 8:
        return graph.degree(atom) == 2 and double == 0
    if kind in PNICTOGENS_WITH_VALENCE:
        if double == 1:
            return graph.degree(atom) == 4
        return total <= 4
    if kind in CHALCOGENS:
        return not (graph.degree(atom) == 2 and double in (1, 2))
    if kind in (0, 1, 9, 17, 35, 53, 85) or graph.number[atom] in range(21, 31):
        return False
    return total <= 4


def is_unsaturated(graph: Graph, bond: int) -> bool:
    """Tell if a bond is aromatic, double or triple."""
    return graph.aromatic[bond] or graph.order[bond] in (2, 3)


def is_aromatic_ring(graph: Graph, ring: frozenset[int], ring_bonds: set[int]) -> bool | None:
    """Tell if a ring is aromatic, None if it can never be."""
    seen: set[int] = set()
    electrons = unsaturated = pairs = radicals = acceptors = 0
    for bond in sorted(ring):
        unsat = is_unsaturated(graph, bond)
        unsaturated += unsat
        for position, atom in enumerate(graph.ends[bond]):
            if atom in seen:
                continue
            seen.add(atom)
            if not is_valid_aromatic_atom(graph, atom):
                return None
            if unsat:
                count = 1
            elif graph.radical[graph.ends[bond][0]] == 2:
                count = 1
                radicals += 1
            else:
                count = pi_electrons(graph, atom, ring_bonds)
            if count == 0:
                if graph.number[atom] > 9 and position == 0:
                    others = [other for other in graph.bonds[atom] if other != bond and other in ring]
                    if others and is_unsaturated(graph, others[0]):
                        count = 1
                if count == 0:
                    # Carbocations accept electrons, boron does not
                    is_acceptor = valence_type(graph.number[atom], graph.charge[atom]) in (5, 13, 31)
                    if not is_acceptor or graph.number[atom] == 5:
                        return None
                    acceptors += 1
            pairs += count > 1
            electrons += count
    if electrons % 4 != 2:
        return False
    return unsaturated + pairs // 2 >= (len(ring) - radicals - acceptors) // 2


def hybridization(graph: Graph, atom: int) -> int:
    """Get the hybridization of an atom, once aromaticity is known."""
    degree, number, charge = graph.degree(atom), graph.number[atom], graph.charge[atom]
    bonds = graph.bonds[atom]
    if degree >= 4:
        return SP3
    if number == 16:
        return SP2 if degree == 1 and graph.order[bonds[0]] == 2 else SP3

    def is_next_to(orders: tuple[int, ...]) -> bool:
        for bond in bonds:
            nbr = graph.other(bond, atom)
            if any(other != bond and graph.order[other] in orders for other in graph.bonds[nbr]):
                return True
        return False

    if charge != 0:
        if all(graph.order[bond] == 1 for bond in bonds) and is_next_to((2, 3)):
            return SP2
    elif number == 7 and is_next_to((2,)):
        return SP2
    if degree == 2 and number in (6, 7) and all(graph.order[bond] == 2 for bond in bonds):
        return SP
    result = SP3
    for bond in bonds:
        if graph.order[bond] == 3:
            result = SP if degree <= 2 else result
        elif graph.order[bond] == 2:
            result = SP2
    if result != SP2 and graph.is_aromatic(atom):
        result = SP2
    return result
