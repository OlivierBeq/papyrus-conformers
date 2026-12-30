# -*- coding: utf-8 -*-

"""Compiled perception of rings, aromaticity, hybridization and chains, see `perception` and `chains`."""

import numpy as np

from papyrus_conformers.graph import SP, SP2, SP3
from papyrus_conformers.space import (
    AROMATIC,
    CHARGE,
    DEGREE,
    END,
    HYBRID,
    IMPLICIT,
    ISOTOPE,
    NUMBER,
    ORDER,
    RADICAL,
    START,
    atom_valence,
    compiled,
    count_orders,
    explicit_hydrogens,
    hydrogens,
    leaf,
    other,
    sum_orders,
    valence_type,
)


@compiled
def find_fragments(graph):
    """Get the connected component of each atom and their number."""
    size, atoms, links, bonds, _ = graph
    label, queue, count = np.full(size[0], -1), np.empty(size[0], np.int64), 0
    for start in range(size[0]):
        if label[start] >= 0:
            continue
        label[start], queue[0], first, last = count, start, 0, 1
        while first < last:
            atom = queue[first]
            first += 1
            for i in range(atoms[atom, DEGREE]):
                nbr = other(bonds, links[atom, i], atom)
                if label[nbr] < 0:
                    label[nbr] = count
                    queue[last] = nbr
                    last += 1
        count += 1
    return label, count


@compiled
def find_ring_bonds(graph):
    """Tell which bonds are not bridges of the graph."""
    size, atoms, links, bonds, _ = graph
    n = size[0]
    result, depth, low = np.ones(size[1], np.bool_), np.full(n, -1), np.zeros(n, np.int64)
    stack, via, position = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    for root in range(n):
        if depth[root] >= 0:
            continue
        depth[root] = low[root] = 0
        stack[0], via[0], position[0], top = root, -1, 0, 0
        while top >= 0:
            atom = stack[top]
            if position[top] < atoms[atom, DEGREE]:
                bond = links[atom, position[top]]
                position[top] += 1
                if bond == via[top]:
                    continue
                nbr = other(bonds, bond, atom)
                if depth[nbr] >= 0:
                    low[atom] = min(low[atom], depth[nbr])
                else:
                    depth[nbr] = low[nbr] = depth[atom] + 1
                    top += 1
                    stack[top], via[top], position[top] = nbr, bond, 0
            else:
                top -= 1
                if top >= 0:
                    parent = stack[top]
                    low[parent] = min(low[parent], low[atom])
                    if low[atom] > depth[parent]:
                        result[via[top + 1]] = False
    return result


@compiled
def connect_bonds(graph, chosen):
    """Get the group of each chosen bond, those sharing atoms being together, and the number of groups."""
    size, atoms, links, bonds, _ = graph
    label, queue, count = np.full(size[1], -1), np.empty(size[1], np.int64), 0
    for start in range(size[1]):
        if not chosen[start] or label[start] >= 0:
            continue
        label[start], queue[0], first, last = count, start, 0, 1
        while first < last:
            bond = queue[first]
            first += 1
            for end in (START, END):
                atom = bonds[bond, end]
                for i in range(atoms[atom, DEGREE]):
                    new = links[atom, i]
                    if chosen[new] and label[new] < 0:
                        label[new] = count
                        queue[last] = new
                        last += 1
        count += 1
    return label, count


@leaf
def trace(graph, atom, allowed, depth, side, ring):
    """Add to a ring the path from an atom to the bond it was searched from."""
    _, atoms, links, bonds, _ = graph
    while depth[atom]:
        for i in range(atoms[atom, DEGREE] - 1, -1, -1):
            bond = links[atom, i]
            nbr = other(bonds, bond, atom)
            if allowed[bond] and depth[nbr] == depth[atom] - 1 and side[nbr] == side[atom]:
                ring[bond] = True
                atom = nbr
                break


@compiled
def smallest_ring(graph, bond, allowed, ring):
    """Set the bonds of the first of the smallest rings containing a bond, and get their number, 0 without ring."""
    size, atoms, links, bonds, _ = graph
    depth, side, queue = np.full(size[0], -1), np.empty(size[0], np.int64), np.empty(size[0], np.int64)
    for i in range(2):
        atom = bonds[bond, i]
        depth[atom], side[atom], queue[i] = 0, atom, atom
    first, last, limit, best = 0, 2, -1, 1 << 60
    start = end = closure = -1
    while first < last:
        atom = queue[first]
        first += 1
        if limit >= 0 and depth[atom] > limit:
            break
        for i in range(atoms[atom, DEGREE]):
            new = links[atom, i]
            if new == bond or not allowed[new]:
                continue
            nbr = other(bonds, new, atom)
            if depth[nbr] < 0:
                depth[nbr], side[nbr] = depth[atom] + 1, side[atom]
                queue[last] = nbr
                last += 1
            elif side[nbr] != side[atom]:
                if limit < 0:
                    limit = depth[atom]
                if depth[atom] + depth[nbr] < best:
                    best, start, end, closure = depth[atom] + depth[nbr], atom, nbr, new
    ring[:] = False
    if closure < 0:
        return 0
    trace(graph, start, allowed, depth, side, ring)
    trace(graph, end, allowed, depth, side, ring)
    ring[bond] = ring[closure] = True
    return ring.sum()


@compiled
def is_known(rings, count, ring):
    """Tell if a ring is among the first ones."""
    for i in range(count):
        if (rings[i] == ring).all():
            return True
    return False


@compiled
def find_rings(graph, ring_bonds, assembly, assemblies, fragments):
    """Get the rings, one by row, the number of the smallest ones, which come first, and the total number."""
    size = graph[0]
    m = size[1]
    count, total = m - size[0] + fragments, ring_bonds.sum()
    rings = np.zeros((count + total + 1, m), np.bool_)
    found = 0
    if count == 0:
        return rings, 0, 0
    uncovered = ring_bonds.copy()
    for bond in range(m):
        if found == count:
            break
        if uncovered[bond]:
            smallest_ring(graph, bond, ring_bonds, rings[found])
            uncovered &= ~rings[found]
            found += 1
    ring, best = np.empty(m, np.bool_), np.empty(m, np.bool_)
    while found < count:
        shortest = 0
        for bond in range(m):
            if not ring_bonds[bond]:
                continue
            length = smallest_ring(graph, bond, ring_bonds, ring)
            if is_known(rings, found, ring):
                allowed = ring_bonds & ~ring
                allowed[bond] = True
                length = smallest_ring(graph, bond, allowed, ring)
                if length == 0 or is_known(rings, found, ring):
                    continue
            if shortest == 0 or length < shortest:
                shortest = length
                best[:] = ring
        if shortest == 0:
            break
        rings[found] = best
        found += 1
    smallest = found
    if assemblies >= 100:
        return rings, smallest, found
    uses = np.zeros(m, np.int64)
    for i in range(smallest):
        uses += rings[i]
    for group in range(assemblies):
        limit = members = 0
        for i in range(smallest):
            length = 0
            for bond in range(m):
                if rings[i, bond]:
                    if assembly[bond] != group:
                        break
                    length += 1
            members += length > 0
            limit = max(limit, length)
        unshared = (assembly == group) & (uses == 1)
        if members == 1:
            # The outer ring is the ring itself
            continue
        uncovered = unshared.copy()
        for bond in range(m):
            if not uncovered[bond]:
                continue
            length = smallest_ring(graph, bond, unshared, ring)
            if length == 0:
                continue
            uncovered &= ~ring
            if length <= limit and not is_known(rings, smallest, ring):
                rings[found] = ring
                found += 1
    return rings, smallest, found


@leaf
def pi_electrons(graph, atom, ring_bonds):
    """Get the number of electrons an atom gives to the pi system of a ring."""
    _, atoms, links, bonds, _ = graph
    if atoms[atom, DEGREE] >= 4 and atoms[atom, NUMBER] != 15:
        return 0
    for i in range(atoms[atom, DEGREE]):
        bond = links[atom, i]
        if bonds[bond, AROMATIC] or (bonds[bond, ORDER] > 1 and ring_bonds[bond]):
            return 1
    kind = valence_type(atoms[atom, NUMBER], atoms[atom, CHARGE])
    has_pair = kind in (7, 8, 15, 16, 33, 34, 52, 83)
    return 2 if has_pair and sum_orders(graph, atom) + atoms[atom, IMPLICIT] < 4 else 0


@leaf
def is_valid_aromatic_atom(graph, atom):
    """Tell if an atom can be part of an aromatic ring."""
    _, atoms, links, bonds, _ = graph
    number, degree = atoms[atom, NUMBER], atoms[atom, DEGREE]
    kind = valence_type(number, atoms[atom, CHARGE])
    substituents, total = degree + atoms[atom, IMPLICIT], sum_orders(graph, atom) + atoms[atom, IMPLICIT]
    double = count_orders(graph, atom, 2)
    if kind in (5, 13, 31):
        return substituents <= 3 and total <= 3
    if kind == 6:
        return substituents <= 3 and hydrogens(graph, atom) <= 1 and double <= 1 and total <= 4
    if kind == 7:
        if degree < 3:
            return total <= 4
        if double == 1:
            return False
        if double == 2:
            for i in range(degree):
                bond = links[atom, i]
                if bonds[bond, ORDER] == 2 and atoms[other(bonds, bond, atom), NUMBER] == 8:
                    return True
            return False
        return total <= 4
    if kind == 8:
        return degree == 2 and double == 0
    if kind in (15, 83):
        if degree == 2:
            return double != hydrogens(graph, atom) and total <= 4
        if double == 1:
            return degree == 4
        return total <= 4
    if kind in (16, 34, 52):
        return not (degree == 2 and double in (1, 2))
    if kind in (0, 1, 9, 17, 35, 53, 85) or 21 <= number < 31:
        return False
    return total <= 4


@leaf
def is_heteroatom(number):
    """Tell if an element is nitrogen, oxygen, phosphorus or sulfur."""
    return number in (7, 8, 15, 16)


@leaf
def is_unsaturated(graph, bond, ring_bonds):
    """Tell if a bond is aromatic, double, triple, or conjugated like that of an amide."""
    _, atoms, links, bonds, _ = graph
    if bonds[bond, AROMATIC] or bonds[bond, ORDER] > 1:
        return True
    first, second = bonds[bond, START], bonds[bond, END]
    if not is_heteroatom(atoms[first, NUMBER]):
        first, second = second, first
        if not is_heteroatom(atoms[first, NUMBER]):
            return False
    if sum_orders(graph, first) + atoms[first, IMPLICIT] + atoms[first, CHARGE] >= 4:
        return False
    if pi_electrons(graph, first, ring_bonds):
        return False
    for i in range(atoms[second, DEGREE]):
        new = links[second, i]
        nbr = other(bonds, new, second)
        if bonds[new, ORDER] == 2 and is_heteroatom(atoms[nbr, NUMBER]):
            in_ring = False
            for j in range(atoms[nbr, DEGREE]):
                in_ring |= ring_bonds[links[nbr, j]]
            if not in_ring:
                return True
    return False


@compiled
def is_aromatic_ring(graph, ring, ring_bonds):
    """Tell if a ring is aromatic, -1 if it can never be."""
    size, atoms, links, bonds, _ = graph
    seen = np.zeros(size[0], np.bool_)
    electrons = unsaturated = pairs = radicals = acceptors = length = 0
    for bond in range(size[1]):
        if not ring[bond]:
            continue
        length += 1
        unsat = is_unsaturated(graph, bond, ring_bonds)
        unsaturated += unsat
        for position in range(2):
            atom = bonds[bond, position]
            if seen[atom]:
                continue
            seen[atom] = True
            if not is_valid_aromatic_atom(graph, atom):
                return -1
            if unsat:
                count = 1
            elif atoms[bonds[bond, START], RADICAL] == 2:
                count = 1
                radicals += 1
            else:
                count = pi_electrons(graph, atom, ring_bonds)
            if count == 0:
                if atoms[atom, NUMBER] > 9 and position == 0:
                    for i in range(atoms[atom, DEGREE]):
                        new = links[atom, i]
                        if new != bond and ring[new]:
                            count = int(is_unsaturated(graph, new, ring_bonds))
                            break
                if count == 0:
                    charge = atoms[atom, CHARGE]
                    if charge <= 0 or valence_type(atoms[atom, NUMBER], charge) not in (5, 13, 31):
                        return -1
                    acceptors += 1
            pairs += count > 1
            electrons += count
    if electrons % 4 != 2:
        return 0
    return int(unsaturated + pairs // 2 >= (length - radicals - acceptors) // 2)


@compiled
def find_aromatic_rings(graph, rings, smallest, total, ring_bonds):
    """Set the aromatic flags of the bonds."""
    size, _, _, bonds, _ = graph
    m = size[1]
    bonds[:m, AROMATIC] = 0
    # 0 to test, 1 marked, 2 excluded
    status = np.zeros(total, np.int64)
    while total:
        changed = True
        while changed:
            changed = False
            for i in range(total):
                if status[i]:
                    continue
                verdict = is_aromatic_ring(graph, rings[i], ring_bonds)
                if verdict < 0:
                    status[i] = 2
                elif verdict:
                    status[i], changed = 1, True
                    for bond in range(m):
                        if rings[i, bond]:
                            bonds[bond, AROMATIC] = 1
        queue = np.zeros(smallest, np.bool_)
        for i in range(smallest):
            for j in range(i + 1, smallest):
                if status[i] == status[j] == 0 and (rings[i] & rings[j]).any():
                    if is_aromatic_ring(graph, rings[i] ^ rings[j], ring_bonds) == 1:
                        queue[i] = queue[j] = True
        if not queue.any():
            break
        for i in range(smallest):
            if queue[i]:
                status[i] = 1
                for bond in range(m):
                    if rings[i, bond]:
                        bonds[bond, AROMATIC] = 1


@leaf
def is_next_to(graph, atom, triple):
    """Tell if a neighbor of an atom has another double, or triple, bond."""
    _, atoms, links, bonds, _ = graph
    for i in range(atoms[atom, DEGREE]):
        bond = links[atom, i]
        nbr = other(bonds, bond, atom)
        for j in range(atoms[nbr, DEGREE]):
            new = links[nbr, j]
            if new != bond and (bonds[new, ORDER] == 2 or (triple and bonds[new, ORDER] == 3)):
                return True
    return False


@leaf
def hybridization(graph, atom):
    """Get the hybridization of an atom, once aromaticity is known."""
    _, atoms, links, bonds, _ = graph
    degree, number, charge = atoms[atom, DEGREE], atoms[atom, NUMBER], atoms[atom, CHARGE]
    if degree >= 4:
        return SP3
    if number == 16:
        return SP2 if degree == 1 and bonds[links[atom, 0], ORDER] == 2 else SP3
    if charge != 0:
        is_single = count_orders(graph, atom, 1) == degree
        if degree < 3 and not (number == 7 and charge > 0) and is_single and is_next_to(graph, atom, True):
            return SP2
    elif number == 7 and is_next_to(graph, atom, False):
        return SP2
    if degree == 2 and number in (6, 7) and count_orders(graph, atom, 2) == 2:
        return SP
    result, is_aromatic = SP3, False
    for i in range(degree):
        bond = links[atom, i]
        if bonds[bond, ORDER] == 3:
            result = SP if degree <= 2 else result
        elif bonds[bond, ORDER] == 2:
            result = SP2
        is_aromatic |= bonds[bond, AROMATIC] != 0
    return SP2 if is_aromatic else result


@compiled
def perceive(graph):
    """Set the aromatic flags and hybridizations, and get ring bonds, rings and connected components."""
    size, atoms, _, _, _ = graph
    label, fragments = find_fragments(graph)
    if size[1] - size[0] + fragments:
        ring_bonds = find_ring_bonds(graph)
        assembly, assemblies = connect_bonds(graph, ring_bonds)
    else:
        ring_bonds, assembly, assemblies = np.zeros(size[1], np.bool_), np.full(size[1], -1), 0
    rings, smallest, total = find_rings(graph, ring_bonds, assembly, assemblies, fragments)
    find_aromatic_rings(graph, rings, smallest, total, ring_bonds)
    for atom in range(size[0]):
        atoms[atom, HYBRID] = hybridization(graph, atom)
    return label, fragments, ring_bonds, assembly, assemblies, rings, smallest, total


@compiled
def smallest_ring_sizes(rings, count):
    """Get the size of the smallest ring of each bond, 0 if it is acyclic."""
    sizes = np.zeros(rings.shape[1], np.int64)
    for i in range(count):
        length = rings[i].sum()
        for bond in range(rings.shape[1]):
            if rings[i, bond] and (sizes[bond] == 0 or length < sizes[bond]):
                sizes[bond] = length
    return sizes


@compiled
def initial_values(graph):
    """Get the initial extended-connectivity values of atoms, see `symmetry`."""
    size, atoms, links, bonds, _ = graph
    values = np.empty(size[0], np.int64)
    for atom in range(size[0]):
        hydrogen, orders, degree = hydrogens(graph, atom), sum_orders(graph, atom), atoms[atom, DEGREE]
        total, number, charge = orders + atoms[atom, IMPLICIT], atoms[atom, NUMBER], atoms[atom, CHARGE]
        valence = atom_valence(number, charge, total)
        if valence == -1 and number == 7 and total == 5 and degree < 5:
            valence = 5
        free = valence - hydrogen
        if number == 7 and orders == degree:
            for i in range(degree):
                if bonds[links[atom, i], AROMATIC]:
                    free += 2
                    break
        value = ((int(charge < 0) << 3 | abs(charge)) << 3 | hydrogen) << 1
        value |= (atoms[atom, ISOTOPE] or 0xFF) << 8
        value |= number << 16
        value |= ((degree - explicit_hydrogens(graph, atom)) << 4 | free & 0xF) << 24
        values[atom] = value
    return values


@compiled
def farthest_path(graph, start, reached, in_ring, used, values, path):
    """Set the path from an atom to the farthest end, those in rings coming first, and get its length."""
    size, atoms, links, bonds, _ = graph
    previous, length, queue = np.full(size[0], -1), np.zeros(size[0], np.int64), np.empty(size[0], np.int64)
    queue[0], length[start], first, last, best = start, 1, 0, 1, -1
    while first < last:
        atom = queue[first]
        first += 1
        if atom != start:
            count = 0
            for i in range(atoms[atom, DEGREE]):
                count += reached[links[atom, i]]
            if in_ring[atom] or used[atom] or count == 1:
                rank = in_ring[atom], length[atom], values[atom]
                if best < 0 or rank > (in_ring[best], length[best], values[best]):
                    best = atom
                continue
        for i in range(atoms[atom, DEGREE]):
            bond = links[atom, i]
            nbr = other(bonds, bond, atom)
            if reached[bond] and length[nbr] == 0:
                previous[nbr], length[nbr] = atom, length[atom] + 1
                queue[last] = nbr
                last += 1
    count = length[best]
    for i in range(count - 1, -1, -1):
        path[i] = best
        best = previous[best]
    return count


@compiled
def find_chains(graph, ring_bonds):
    """Get the atoms of all chains, where each chain starts, and its group of connected acyclic bonds."""
    size, atoms, links, bonds, _ = graph
    n, m = size[0], size[1]
    in_ring, used = np.zeros(n, np.int64), np.zeros(n, np.bool_)
    for bond in range(m):
        if ring_bonds[bond]:
            in_ring[bonds[bond, START]] = in_ring[bonds[bond, END]] = 1
    label, groups = connect_bonds(graph, ~ring_bonds)
    values = initial_values(graph)
    chains, starts, group_of = np.empty(2 * m + n, np.int64), np.zeros(m + n + 1, np.int64), np.empty(m + n, np.int64)
    path, queue, count = np.empty(n, np.int64), np.empty(m, np.int64), 0
    for group in range(groups):
        used[:] = False
        remaining = label == group
        left = remaining.sum()
        while left:
            reached = np.zeros(m, np.bool_)
            first = 0
            while not remaining[first]:
                first += 1
            reached[first], queue[0], top, number = True, first, 1, 1
            while top:
                top -= 1
                bond = queue[top]
                for end in (START, END):
                    atom = bonds[bond, end]
                    if in_ring[atom] or used[atom]:
                        continue
                    for i in range(atoms[atom, DEGREE]):
                        new = links[atom, i]
                        if remaining[new] and not reached[new]:
                            reached[new] = True
                            queue[top] = new
                            top += 1
                            number += 1
            path[0], path[1], length = bonds[first, START], bonds[first, END], 2
            if number > 1:
                for _ in range(2):
                    length = farthest_path(graph, path[length - 1], reached, in_ring, used, values, path)
            is_reversed, start = path[0] > path[length - 1], starts[count]
            for i in range(length):
                chains[start + i] = path[length - 1 - i if is_reversed else i]
                used[path[i]] = True
            for i in range(length - 1):
                for j in range(atoms[path[i], DEGREE]):
                    bond = links[path[i], j]
                    if other(bonds, bond, path[i]) == path[i + 1]:
                        remaining[bond] = False
                        left -= 1
                        break
            group_of[count] = group
            count += 1
            starts[count] = start + length
    for atom in range(n):
        if atoms[atom, DEGREE] == 0:
            chains[starts[count]], group_of[count] = atom, groups
            starts[count + 1] = starts[count] + 1
            groups += 1
            count += 1
    return chains, starts, group_of, count, groups
