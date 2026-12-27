# -*- coding: utf-8 -*-

"""Construction of the 3D structure of a molecule from its rings and chains."""

import math

from papyrus_conformers.chains import find_chain_assemblies
from papyrus_conformers.elements import TEMPLATE, covalent_radius
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.geometry import (
    add,
    angle,
    double_bond_code,
    normalize,
    subtract,
    superpose,
    tetrahedral_code,
    valence_vectors,
)
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, SP, Graph, estimate_implicit_hydrogens
from papyrus_conformers.perception import Perception, smallest_ring_sizes
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.trigonometry import cos_sin

RING_LENGTH = 1.5
RING_TURN = 6.28318


class Builder:
    """Builds the coordinates of the heavy atoms of a molecule."""

    def __init__(self, graph: Graph, random: SubtractiveRandom | None = None) -> None:
        """Perceive the molecule.

        :param graph: molecule without hydrogens
        :param random: generator of the directions of the fifth and next neighbors of atoms
        """
        self.graph = graph
        self.random = random
        self.perception = Perception(graph)
        self.ring_bonds = self.perception.ring_bonds
        self.ring_sizes = smallest_ring_sizes(graph, self.perception.smallest_rings)

    def build(self) -> None:
        """Set the coordinates of the molecule."""
        whole: Graph | None = None
        assemblies = self.perception.ring_assemblies
        chains = find_chain_assemblies(self.graph, self.perception)
        # Isolated atoms come last, in reverse order
        fragments = sorted(self.perception.fragments, key=lambda atoms: -min(atoms) if len(atoms) == 1 else -math.inf)
        for atoms in fragments:
            members = set(atoms)
            components = [
                self.build_ring_assembly(bonds) for bonds in assemblies if self.graph.ends[min(bonds)][0] in members
            ]
            has_rings = bool(components)
            biggest = _biggest(components) if has_rings else 0
            components += [self.build_chain_assembly(paths) for paths in chains if paths[0][0] in members]
            if not has_rings:
                biggest = _biggest(components)
            part = self.fuse_all(components, biggest)
            if whole is not None:
                _offset(whole, part)
            whole = part if whole is None else _merge(whole, part)
        for atom in range(len(whole)):
            if whole.number[atom] != TEMPLATE:
                self.graph.coords[whole.origin[atom]] = whole.coords[atom]

    def build_ring_assembly(self, bonds: frozenset[int]) -> Graph:
        """Build fused, bridged and spiro rings."""
        component = self.fuse_all([self.build_ring(ring) for ring in self.perception.rings if ring <= bonds])
        self.check_fragment(component, skip_ring_bonds=True)
        return component

    def build_ring(self, bonds: frozenset[int]) -> Graph:
        """Build a ring from a regular polygon."""
        graph = self.graph
        members = {atom for bond in bonds for atom in graph.ends[bond]}
        stored = self._walk(members)
        ring = graph.subgraph(stored, [])
        turn = RING_TURN / len(stored)
        radius = RING_LENGTH / math.sqrt((1.0 - cos_sin(turn)[0]) * 2.0)
        angle = turn + turn
        for i in range(len(stored)):
            cosine, sine = cos_sin(angle)
            ring.coords[i] = (sine * radius, cosine * radius, 0.0)
            angle += turn
        sizes = []
        for i in range(len(stored)):
            following = (i + 1) % len(stored)
            # The walk jumps between atoms that are not bonded when a bond crosses the ring
            if stored[following] in graph.neighbors(stored[i]):
                self._copy_bond(ring, i, following)
                sizes.append(self.ring_sizes[graph.bond_between(stored[i], stored[following])])
        check_bond_stereo(ring, graph, sizes)
        _minimize(ring)
        return ring

    def _walk(self, members: set[int]) -> list[int]:
        """Order atoms depth first from the first one, following the last bonds first."""
        first = min(members)
        order, stack, seen = [], [first], {first}
        while stack:
            atom = stack.pop()
            order.append(atom)
            for nbr in self.graph.neighbors(atom):
                if nbr in members and nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        return order

    def build_chain_assembly(self, paths: list[list[int]]) -> Graph:
        """Build connected chains."""
        component = self.fuse_all([self.build_chain(path) for path in paths])
        self.check_fragment(component, skip_ring_bonds=False)
        return component

    def build_chain(self, path: list[int]) -> Graph:
        """Build a chain as a planar zigzag."""
        chain = self.graph.subgraph(path, [])
        x, y, step = 0.0, 0.0, RING_LENGTH * 0.5
        for i in range(len(path)):
            if i > 0:
                x += RING_LENGTH * 0.86666
                y += step
                if self.graph.hybrid[path[i]] != SP:
                    step = -step
                self._copy_bond(chain, i - 1, i)
            chain.coords[i] = (x, y, 0.0)
        return chain

    def _copy_bond(self, part: Graph, first: int, second: int) -> None:
        """Add to a part of the molecule the bond between two of its atoms."""
        graph = self.graph
        bond = graph.bond_between(part.origin[first], part.origin[second])
        part.add_bond(first, second, graph.order[bond], graph.bond_stereo[bond], graph.aromatic[bond])

    def check_fragment(self, part: Graph, skip_ring_bonds: bool) -> None:
        """Add placeholders for the missing neighbors of a part of the molecule and minimize it."""
        self.add_templates(part, skip_ring_bonds)
        templates = [atom for atom in range(len(part)) if part.number[atom] == TEMPLATE]
        for atom in templates:
            part.number[atom] = self.graph.number[part.origin[atom]]
        _minimize(part)
        for atom in templates:
            part.number[atom] = TEMPLATE

    def add_templates(
        self, part: Graph, skip_ring_bonds: bool, only: int | None = None, allowed: set[int] | None = None,
    ) -> None:
        """Add placeholders for the neighbors of atoms that are outside of a part of the molecule."""
        graph = self.graph
        present = set(part.origin)
        for atom in range(len(part)) if only is None else [only]:
            if part.number[atom] == TEMPLATE:
                continue
            origin = part.origin[atom]
            added = False
            for bond in graph.bonds[origin]:
                nbr = graph.other(bond, origin)
                if nbr in present or (skip_ring_bonds and bond in self.ring_bonds):
                    continue
                if allowed is not None and nbr not in allowed:
                    continue
                present.add(nbr)
                new = part.add_atom(TEMPLATE, origin=nbr, hybrid=part.hybrid[atom])
                part.add_bond(atom, new, graph.order[bond], graph.bond_stereo[bond], graph.aromatic[bond])
                added = True
            if added:
                self.position_templates(part, atom)

    def position_templates(self, part: Graph, atom: int) -> None:
        """Place the placeholders around an atom."""
        self._order_bonds(part, atom)
        part.implicit[atom] = estimate_implicit_hydrogens(part, atom)
        vectors = valence_vectors(part, atom, bulk=lambda nbr: self._bulk(part.origin[nbr]), random=self.random)
        templates = [nbr for nbr in part.neighbors(atom) if part.number[nbr] == TEMPLATE]
        for nbr, vector in zip(templates, vectors, strict=False):
            part.coords[nbr] = vector

    def _bulk(self, atom: int) -> int:
        """Rank the bulk of an atom of the molecule."""
        return 10 * self.graph.degree(atom) + sum(bond in self.ring_bonds for bond in self.graph.bonds[atom])

    def _order_bonds(self, part: Graph, atom: int) -> None:
        """Sort the bonds of a stereocenter as in the molecule."""
        origin = part.origin[atom]
        if part.stereo[atom] in (FIRST, SECOND) and part.degree(atom) == self.graph.degree(origin):
            rank = {nbr: i for i, nbr in enumerate(self.graph.neighbors(origin))}
            part.bonds[atom].sort(key=lambda bond: rank[part.origin[part.other(bond, atom)]])

    def fuse_all(self, parts: list[Graph], biggest: int | None = None) -> Graph:
        """Assemble parts of the molecule around the biggest one."""
        parts = list(parts)
        result = parts.pop(_biggest(parts) if biggest is None else biggest)
        changed = True
        while changed and parts:
            changed = False
            index = 0
            while index < len(parts):
                fused = self.fuse(result, parts[index])
                if fused is not None:
                    result = fused
                    del parts[index]
                    changed = True
                # The part following a fused one waits for the next pass
                index += 1
        return result

    def fuse(self, out: Graph, part: Graph) -> Graph | None:
        """Superpose a part of the molecule onto those already assembled and merge their common atoms."""
        pairs = _common_atoms(out, part)
        real = [(i, j) for i, j in pairs if out.number[i] != TEMPLATE and part.number[j] != TEMPLATE]
        if not real:
            return None
        known = sum(out.number[i] != TEMPLATE or part.number[j] != TEMPLATE for i, j in pairs)
        if known == len(part) == 2:
            for i, j in pairs:
                if out.number[i] == TEMPLATE:
                    out.number[i] = part.number[j]
            return out
        if known < 3:
            for i, j in real:
                # The part grows, unless the atom still lacks two neighbors in the assembled ones
                if self.graph.degree(out.origin[i]) - out.degree(i) < 2 and len(part) != 2:
                    self.add_templates(part, False, j, set(out.origin))
                else:
                    self.add_templates(out, False, i, set(part.origin))
            pairs = _common_atoms(out, part)
        self._position(out, part, pairs)
        return _fuse_atoms(out, part, pairs)

    def _position(self, out: Graph, part: Graph, pairs: list[tuple[int, int]]) -> None:
        """Superpose a part of the molecule onto those already assembled."""
        weights = []
        for i, j in pairs:
            weights.append(100.0 if out.number[i] == TEMPLATE else 1.0 if part.number[j] == TEMPLATE else 10000.0)
        reference = [out.coords[i] for i, _ in pairs]
        moving = [part.coords[j] for _, j in pairs]
        coords, deviation = superpose(reference, moving, part.coords, weights)
        has_center = any(part.stereo[a] in (FIRST, SECOND) and part.degree(a) > 2 for a in range(len(part)))
        if len(pairs) > 3 and not has_center:
            mirrored = [(x, -y, z) for x, y, z in part.coords]
            other, other_deviation = superpose(reference, [mirrored[j] for _, j in pairs], mirrored, weights)
            if other_deviation < deviation:
                coords = other
        part.coords = coords


def _minimize(part: Graph) -> None:
    """Minimize a part of the molecule, whose hydrogens are counted as if it were a whole and neutral one."""
    part.charge, part.radical = [0] * len(part), [0] * len(part)
    for atom in range(len(part)):
        part.implicit[atom] = estimate_implicit_hydrogens(part, atom)
    ForceField(part).minimize(1000)


def _common_atoms(out: Graph, part: Graph) -> list[tuple[int, int]]:
    """Get the pairs of atoms standing for the same one, real ones first and pairs of placeholders last."""
    index = {origin: atom for atom, origin in enumerate(part.origin)}
    pairs = [(atom, index[origin]) for atom, origin in enumerate(out.origin) if origin in index]
    pairs.sort(key=lambda p: out.origin[p[0]])
    pairs.sort(key=lambda p: (out.number[p[0]] == TEMPLATE) + 2 * (part.number[p[1]] == TEMPLATE))
    return pairs


def _fuse_atoms(out: Graph, part: Graph, pairs: list[tuple[int, int]]) -> Graph:
    """Merge two parts of the molecule, keeping real atoms rather than placeholders."""
    size = len(out)
    joined = _merge(out, part)
    merged = []
    for i, j in pairs:
        replaced = out.number[i] == TEMPLATE
        merged.append((i, size + j) if replaced else (size + j, i))
        if replaced:
            # The configuration of atoms first added as placeholders is not known
            joined.stereo[size + j] = NO_STEREO
    ends, bonds = [list(pair) for pair in joined.ends], joined.bonds
    deleted = set()
    for k, (dropped, kept) in enumerate(merged):
        later = {atom for pair in merged[k + 1:] for atom in pair}
        # The order in which bonds are moved sets their order around the atom kept
        for bond in reversed(bonds[dropped].copy()):
            far = sum(ends[bond]) - dropped
            bonds[dropped].remove(bond)
            if far == kept or far in later or any(far in ends[other] for other in bonds[kept]):
                bonds[far].remove(bond)
                deleted.add(bond)
            else:
                ends[bond][ends[bond].index(dropped)] = kept
                bonds[kept].append(bond)
    removed = {dropped for dropped, _ in merged}
    result = Graph()
    atom_index = {atom: result.copy_atom(joined, atom) for atom in range(len(joined)) if atom not in removed}
    bond_index = {}
    for bond, (first, second) in enumerate(ends):
        if bond not in deleted:
            bond_index[bond] = len(result.ends)
            result.add_bond(
                atom_index[first], atom_index[second], joined.order[bond], joined.bond_stereo[bond],
                joined.aromatic[bond],
            )
    for atom, new in atom_index.items():
        result.bonds[new] = [bond_index[bond] for bond in bonds[atom]]
    return result


def _biggest(parts: list[Graph]) -> int:
    """Get the index of the first of the parts with most atoms."""
    return max(range(len(parts)), key=lambda i: (len(parts[i]), -i))


def _offset(whole: Graph, part: Graph) -> None:
    """Move a part of the molecule to the right of the others."""
    low, high = ([op(c[k] for c in whole.coords) for k in range(3)] for op in (min, max))
    low_part, high_part = ([op(c[k] for c in part.coords) for k in range(3)] for op in (min, max))
    shift = (high[0] + 2.5 - low_part[0], ((low[1] + high[1]) - (low_part[1] + high_part[1])) / 2.0, 0.0)
    part.coords = [add(point, shift) for point in part.coords]


def _merge(whole: Graph, part: Graph) -> Graph:
    """Append the atoms and bonds of a part of the molecule."""
    result = whole.copy()
    offset = len(whole.ends)
    index = [result.copy_atom(part, atom) for atom in range(len(part))]
    for bond, (first, second) in enumerate(part.ends):
        result.add_bond(index[first], index[second], part.order[bond], part.bond_stereo[bond], part.aromatic[bond])
    for atom, new in enumerate(index):
        result.bonds[new] = [offset + bond for bond in part.bonds[atom]]
    return result


def check_bond_stereo(part: Graph, graph: Graph, ring_sizes: list[int]) -> None:
    """Rotate double bonds whose configuration is not that of the molecule, except in small rings.

    :param part: part of the molecule, or the molecule itself
    :param graph: molecule
    :param ring_sizes: size of the smallest ring of each bond of the part, 0 if it is acyclic
    """
    index = {origin: atom for atom, origin in enumerate(part.origin)}
    for bond, (first, second) in enumerate(part.ends):
        code = part.bond_stereo[bond]
        if part.order[bond] != 2 or part.aromatic[bond] or code not in (FIRST, SECOND) or 0 < ring_sizes[bond] < 8:
            continue
        ends, is_flipped = [], False
        for atom, other in ((first, second), (second, first)):
            nbrs = [nbr for nbr in part.neighbors(atom) if nbr != other]
            if not nbrs:
                break
            primary = next(n for n in graph.neighbors(part.origin[atom]) if n != part.origin[other])
            if index.get(primary) != nbrs[0]:
                is_flipped = not is_flipped
            ends.append(nbrs[0])
        if len(ends) < 2:
            continue
        found = double_bond_code(*(part.coords[a] for a in (ends[0], first, second, ends[1])))
        if found == EITHER:
            found = linear_bond_code(part, bond, *ends)
        if is_flipped:
            found = SECOND if found == FIRST else FIRST
        if found != code:
            rotate_around_bond(part, bond, ring_sizes[bond] > 0)


def linear_bond_code(part: Graph, bond: int, *references: int) -> int:
    """Get the stereo code of a double bond aligned with some of its neighbors.

    :param part: part of the molecule
    :param bond: double bond
    :param references: neighbor of each end that the code is relative to
    """
    coords, ends = part.coords, part.ends[bond]
    angles = []
    for atom, other in (ends, ends[::-1]):
        nbrs = [nbr for nbr in part.neighbors(atom) if nbr != other]
        angles.append({nbr: abs(angle(coords[nbr], coords[atom], coords[other])) for nbr in nbrs})
    is_linear = [any(abs(value - 180.0) < 0.01 for value in values.values()) for values in angles]
    is_widest = [reference == max(values, key=values.get) for reference, values in zip(references, angles, strict=True)]
    if not any(is_linear):
        return EITHER
    if all(is_linear):
        return FIRST if is_widest[0] != is_widest[1] else SECOND
    # The end that is not linear tells the configuration
    bent = is_linear.index(False)
    if len(angles[bent]) == 1:
        return FIRST if angles[bent][references[bent]] < 90.0 else SECOND
    return SECOND if is_widest[bent] else FIRST


def rotate_around_bond(part: Graph, bond: int, in_ring: bool) -> None:
    """Rotate the atoms at the second end of a bond by half a turn, or only its neighbors in a ring."""
    first, second = part.ends[bond]
    origin = part.coords[second]
    axis = normalize(subtract(origin, part.coords[first]))
    seen, level = {first, second}, [second]
    while level:
        level = [nbr for atom in level for nbr in part.neighbors(atom) if nbr not in seen and not seen.add(nbr)]
        for atom in level:
            v = subtract(part.coords[atom], origin)
            x, y, z = axis
            xy, xz, yz = y * (x * 2.0), (x * 2.0) * z, (y * 2.0) * z
            rows = (x * (x * 2.0) - 1.0, xy, xz), (xy, y * y * 2.0 - 1.0, yz), (xz, yz, z * 2.0 * z - 1.0)
            part.coords[atom] = add(tuple(r[0] * v[0] + r[1] * v[1] + r[2] * v[2] for r in rows), origin)
        if in_ring:
            break


def ideal_length(graph: Graph, first: int, second: int) -> float:
    """Get the length of a bond as the sum of covalent radii."""
    return covalent_radius(graph.number[first]) + covalent_radius(graph.number[second])


def atom_code(graph: Graph, atom: int) -> int:
    """Get the stereo code of an atom from its coordinates."""
    return tetrahedral_code([graph.coords[nbr] for nbr in graph.neighbors(atom)], graph.coords[atom])
