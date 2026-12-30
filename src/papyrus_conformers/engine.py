# -*- coding: utf-8 -*-

"""Compiled construction of molecules, see `builder`, `finishing` and `hydrogens`."""

import math

import numpy as np

from papyrus_conformers import quick
from papyrus_conformers.elements import TEMPLATE
from papyrus_conformers.field import (
    add_radii,
    add_terms,
    descend,
    is_skipped,
    list_active,
    make_field,
    new_terms,
    nonbonded_energy,
    shake,
)
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, SP
from papyrus_conformers.rings import find_chains, find_ring_bonds, perceive, smallest_ring_sizes
from papyrus_conformers.space import (
    AROMATIC,
    CHARGE,
    CONFIGURATION,
    COVALENT,
    DEGREE,
    END,
    HYBRID,
    IMPLICIT,
    ISOTOPE,
    NUMBER,
    ORDER,
    ORIGIN,
    RADICAL,
    START,
    STEREO,
    add,
    add_bond,
    angle,
    bond_between,
    compiled,
    count_orders,
    distance,
    double_bond_code,
    draw,
    estimate_implicit,
    explicit_hydrogens,
    get,
    is_hydrogen,
    leaf,
    neighbor,
    new_graph,
    norm,
    normalize,
    other,
    put,
    scale,
    second_shell,
    set_length,
    subtract,
    superpose,
    tetrahedral_code,
    valence_type,
    valence_vectors,
)

TOLERANCE = 1e-4
CARBON_HYDROGEN_LENGTH = 1.07
BUMP_ENERGY = 100.0
BUMP_ITERATIONS = 200
ITERATIONS = 1000
LOCAL_RADIUS = 7


@compiled
def describe(part):
    """Get all that the minimized coordinates of a part of a molecule depend on."""
    size, atoms, links, bonds, x = part
    key = np.empty(2 + 4 * size[0] + links.shape[1] * size[0] + size[1], np.int64)
    key[0], key[1], at = size[0], size[1], 2
    bits = x.view(np.int64)
    for atom in range(size[0]):
        value = atoms[atom, NUMBER] << 32 | atoms[atom, HYBRID] << 24 | atoms[atom, IMPLICIT] << 16
        key[at] = value | atoms[atom, DEGREE] << 4 | int(atoms[atom, STEREO] != 0) << 1 | int(atoms[atom, ISOTOPE] != 0)
        for axis in range(3):
            key[at + 1 + axis] = bits[atom, axis]
        at += 4
        for i in range(atoms[atom, DEGREE]):
            key[at] = links[atom, i]
            at += 1
    for bond in range(size[1]):
        value = bonds[bond, START] << 32 | bonds[bond, END] << 8
        key[at] = value | bonds[bond, ORDER] << 1 | bonds[bond, AROMATIC]
        at += 1
    return key[:at]


@compiled
def recall(memory, key, x):
    """Set the coordinates of a part minimized before and get its slot, negative if it was not."""
    slots, words = memory
    value = np.uint64(14695981039346656037)
    for word in key:
        value = (value ^ np.uint64(word)) * np.uint64(1099511628211)
        value ^= value >> np.uint64(29)
    slot = np.int64(value & np.uint64(len(slots) - 2))
    while slots[slot]:
        at = slots[slot]
        if words[at] == len(key):
            is_same = True
            for i in range(len(key)):
                if words[at + 1 + i] != key[i]:
                    is_same = False
                    break
            if is_same:
                at += 1 + len(key)
                bits = x.view(np.int64)
                for atom in range(key[0]):
                    for axis in range(3):
                        bits[atom, axis] = words[at + 3 * atom + axis]
                return slot
        slot = (slot + 1) % (len(slots) - 1)
    return -1 - slot


@compiled
def remember(memory, key, x, slot):
    """Store the coordinates of a minimized part, starting over when the memory is full."""
    slots, words = memory
    size = 1 + len(key) + 3 * key[0]
    # The last slot holds the start of the free words, the first one the number of parts
    if words[0] * 2 > len(slots) or slots[-1] + size > len(words):
        slots[:] = 0
        slots[-1], words[0] = 1, 0
        return
    at = slots[-1]
    slots[slot], slots[-1] = at, at + size
    words[0] += 1
    words[at] = len(key)
    words[at + 1:at + 1 + len(key)] = key
    at += 1 + len(key)
    bits = x.view(np.int64)
    for atom in range(key[0]):
        for axis in range(3):
            words[at + 3 * atom + axis] = bits[atom, axis]


@compiled
def start_field(graph):
    """Get the atoms left out of the force field, the flags of the pairs of atoms and the terms."""
    count = graph[0][0]
    skipped = np.empty(count, np.bool_)
    for atom in range(count):
        skipped[atom] = is_skipped(graph, atom)
    flags, terms = np.zeros((count, count), np.uint8), new_terms(graph, 1)
    add_terms(graph, skipped, flags, terms)
    return skipped, flags, terms


@compiled
def minimize_all(graph, skipped, flags, terms, iterations, jitter, is_fast):
    """Minimize the energy of a molecule."""
    active, x = list_active(skipped), graph[4]
    if is_fast:
        count = quick.settle(x, active, quick.make_field(graph, active, flags, terms), iterations, jitter)
    else:
        shake(x, active, jitter)
        count = descend(x, active, make_field(graph, active, flags, terms), iterations, TOLERANCE)
    if len(active) < graph[0][0]:
        update_carbon_hydrogens(graph)
    return count


@compiled
def minimize_part(part, jitter, memory, is_fast):
    """Minimize a part of the molecule, whose hydrogens are counted as if it were a whole one."""
    size, atoms, _, _, x = part
    for atom in range(size[0]):
        atoms[atom, IMPLICIT] = estimate_implicit(part, atom)
    key = describe(part)
    slot = recall(memory, key, x)
    if slot < 0:
        skipped, flags, terms = start_field(part)
        minimize_all(part, skipped, flags, terms, ITERATIONS, jitter, is_fast)
        remember(memory, key, x, -1 - slot)


@compiled
def bulk_values(graph, ring_bonds):
    """Get values ranking the bulk of atoms."""
    size, atoms, links, _, _ = graph
    values = np.empty(size[0], np.int64)
    for atom in range(size[0]):
        values[atom] = 10 * atoms[atom, DEGREE]
        for i in range(atoms[atom, DEGREE]):
            values[atom] += ring_bonds[links[atom, i]]
    return values


@compiled
def update_carbon_hydrogens(graph):
    """Place again the hydrogens left out of the force field."""
    size, atoms, _, _, x = graph
    bulk, vectors = bulk_values(graph, find_ring_bonds(graph)), np.empty((graph[2].shape[1] + 4, 3))
    no_state = np.empty(0, np.int64)
    for atom in range(size[0]):
        if atoms[atom, NUMBER] != 6 or atoms[atom, STEREO] != NO_STEREO or not explicit_hydrogens(graph, atom):
            continue
        count, at = valence_vectors(graph, atom, CARBON_HYDROGEN_LENGTH, bulk, False, no_state, vectors), 0
        for i in range(atoms[atom, DEGREE]):
            nbr = neighbor(graph, atom, i)
            if at < count and is_hydrogen(atoms, nbr):
                put(x, nbr, get(vectors, at))
                at += 1


@leaf
def is_removed(graph, atom):
    """Tell if an atom is a hydrogen bonded to a single heavier atom."""
    atoms = graph[1]
    return (
        is_hydrogen(atoms, atom) and atoms[atom, DEGREE] == 1 and not is_hydrogen(atoms, neighbor(graph, atom, 0))
    )


@compiled
def remove_hydrogens(graph, width):
    """Get the graph without the hydrogens bonded to a single heavier atom."""
    size, atoms, links, bonds, x = graph
    index, count = np.full(size[0], -1), 0
    for atom in range(size[0]):
        if not is_removed(graph, atom):
            index[atom] = count
            count += 1
    result = new_graph(count, size[1], width)
    result[0][0] = count
    for atom in range(size[0]):
        new = index[atom]
        if new >= 0:
            result[1][new] = atoms[atom]
            result[1][new, ORIGIN], result[1][new, DEGREE] = atom, 0
            result[4][new] = x[atom]
    for bond in range(size[1]):
        first, second = index[bonds[bond, START]], index[bonds[bond, END]]
        if first >= 0 and second >= 0:
            configuration = bonds[bond, CONFIGURATION]
            if configuration in (FIRST, SECOND):
                for end in (START, END):
                    atom, far, has_heavy, first_nbr = bonds[bond, end], bonds[bond, 1 - end], False, -1
                    for i in range(atoms[atom, DEGREE]):
                        nbr = neighbor(graph, atom, i)
                        if nbr != far:
                            first_nbr = nbr if first_nbr < 0 else first_nbr
                            has_heavy |= index[nbr] >= 0
                    if index[first_nbr] < 0 and has_heavy:
                        configuration = 5 - configuration
            add_bond(result, first, second, bonds[bond, ORDER], configuration, bonds[bond, AROMATIC])
    for atom in range(size[0]):
        new = index[atom]
        if new < 0:
            continue
        if atoms[atom, STEREO] in (FIRST, SECOND):
            swaps = 0
            for i in range(atoms[atom, DEGREE]):
                if index[neighbor(graph, atom, i)] < 0:
                    for j in range(i + 1, atoms[atom, DEGREE]):
                        swaps += index[neighbor(graph, atom, j)] >= 0
            if swaps % 2:
                result[1][new, STEREO] = 5 - atoms[atom, STEREO]
        result[1][new, IMPLICIT] = estimate_implicit(result, new)
    return result


@compiled
def copy_atoms(graph, chosen, count):
    """Create a part of the molecule from its atoms, without their charges and radicals."""
    part = new_graph(graph[0][0], graph[0][1], graph[2].shape[1])
    part[0][0] = count
    for i in range(count):
        part[1][i] = graph[1][chosen[i]]
        part[1][i, ORIGIN], part[1][i, DEGREE], part[1][i, CHARGE], part[1][i, RADICAL] = chosen[i], 0, 0, 0
        part[4][i] = graph[4][chosen[i]]
    return part


@leaf
def copy_bond(graph, part, first, second):
    """Add to a part of the molecule the bond between two of its atoms, and get it in the molecule."""
    bond, bonds = bond_between(graph, part[1][first, ORIGIN], part[1][second, ORIGIN]), graph[3]
    if bond >= 0:
        add_bond(part, first, second, bonds[bond, ORDER], bonds[bond, CONFIGURATION], bonds[bond, AROMATIC])
    return bond


@compiled
def build_ring(graph, ring, ring_sizes, polygons, jitter, memory, is_fast):
    """Build a ring from a regular polygon."""
    size, atoms, _, bonds, _ = graph
    # 1 for members, 2 once seen
    state, stack, stored = np.zeros(size[0], np.int64), np.empty(size[0], np.int64), np.empty(size[0], np.int64)
    first = size[0]
    for bond in range(size[1]):
        if ring[bond]:
            for end in (START, END):
                state[bonds[bond, end]] = 1
                first = min(first, bonds[bond, end])
    stack[0], state[first], top, count = first, 2, 1, 0
    while top:
        top -= 1
        atom = stack[top]
        stored[count] = atom
        count += 1
        for i in range(atoms[atom, DEGREE]):
            nbr = neighbor(graph, atom, i)
            if state[nbr] == 1:
                state[nbr] = 2
                stack[top] = nbr
                top += 1
    part = copy_atoms(graph, stored, count)
    for i in range(count):
        put(part[4], i, (polygons[count, i, 0], polygons[count, i, 1], 0.0))
    sizes = np.empty(count, np.int64)
    for i in range(count):
        bond = copy_bond(graph, part, i, (i + 1) % count)
        if bond >= 0:
            sizes[part[0][1] - 1] = ring_sizes[bond]
    check_bond_stereo(part, graph, sizes)
    minimize_part(part, jitter, memory, is_fast)
    return part


@compiled
def build_chain(graph, path):
    """Build a chain as a planar zigzag."""
    chain = copy_atoms(graph, path, len(path))
    x, y, step = 0.0, 0.0, 1.5 * 0.5
    for i in range(len(path)):
        if i > 0:
            x += 1.5 * 0.86666
            y += step
            if graph[1][path[i], HYBRID] != SP:
                step = -step
            copy_bond(graph, chain, i - 1, i)
        put(chain[4], i, (x, y, 0.0))
    return chain


@compiled
def add_templates(graph, part, ring_bonds, skip_ring_bonds, only, allowed, bulk, state):
    """Add placeholders for the neighbors of atoms, or of a single one, that are outside of a part of the molecule."""
    _, atoms, links, bonds, _ = graph
    size, own, own_links, _, x = part
    present, vectors = np.zeros(graph[0][0], np.bool_), np.empty((graph[2].shape[1] + 4, 3))
    for atom in range(size[0]):
        present[own[atom, ORIGIN]] = True
    for atom in range(size[0]) if only < 0 else range(only, only + 1):
        if own[atom, NUMBER] == TEMPLATE:
            continue
        origin, added = own[atom, ORIGIN], False
        for i in range(atoms[origin, DEGREE]):
            bond = links[origin, i]
            nbr = other(bonds, bond, origin)
            if present[nbr] or (skip_ring_bonds and ring_bonds[bond]) or (len(allowed) and not allowed[nbr]):
                continue
            present[nbr] = added = True
            new = size[0]
            size[0] += 1
            own[new] = 0
            own[new, NUMBER], own[new, ORIGIN], own[new, HYBRID] = TEMPLATE, nbr, own[atom, HYBRID]
            put(x, new, (0.0, 0.0, 0.0))
            add_bond(part, atom, new, bonds[bond, ORDER], bonds[bond, CONFIGURATION], bonds[bond, AROMATIC])
        if not added:
            continue
        degree = own[atom, DEGREE]
        if own[atom, STEREO] in (FIRST, SECOND) and degree == atoms[origin, DEGREE]:
            # Bonds in the order of the molecule
            sorted_links, count = np.empty(degree, np.int64), 0
            for i in range(degree):
                nbr = neighbor(graph, origin, i)
                for j in range(degree):
                    if own[neighbor(part, atom, j), ORIGIN] == nbr:
                        sorted_links[count] = own_links[atom, j]
                        count += 1
                        break
            own_links[atom, :degree] = sorted_links
        own[atom, IMPLICIT] = estimate_implicit(part, atom)
        found, count = valence_vectors(part, atom, 1.5, bulk, True, state, vectors), 0
        for i in range(degree):
            nbr = neighbor(part, atom, i)
            if own[nbr, NUMBER] == TEMPLATE and count < found:
                put(x, nbr, get(vectors, count))
                count += 1


@compiled
def check_fragment(graph, part, ring_bonds, skip_ring_bonds, bulk, state, jitter, memory, is_fast):
    """Add placeholders for the missing neighbors of a part of the molecule and minimize it."""
    add_templates(graph, part, ring_bonds, skip_ring_bonds, -1, np.zeros(0, np.bool_), bulk, state)
    atoms = part[1]
    is_template = atoms[:part[0][0], NUMBER] == TEMPLATE
    for atom in range(part[0][0]):
        if is_template[atom]:
            atoms[atom, NUMBER] = graph[1][atoms[atom, ORIGIN], NUMBER]
    minimize_part(part, jitter, memory, is_fast)
    for atom in range(part[0][0]):
        if is_template[atom]:
            atoms[atom, NUMBER] = TEMPLATE


@compiled
def common_atoms(out, part, count):
    """Get the pairs of atoms standing for the same one, real ones first and pairs of placeholders last."""
    index = np.full(count, -1)
    for atom in range(part[0][0]):
        index[part[1][atom, ORIGIN]] = atom
    keys, pairs, found = np.empty(out[0][0], np.int64), np.empty((out[0][0], 2), np.int64), 0
    for atom in range(out[0][0]):
        origin = out[1][atom, ORIGIN]
        match = index[origin]
        if match < 0:
            continue
        rank = (out[1][atom, NUMBER] == TEMPLATE) + 2 * (part[1][match, NUMBER] == TEMPLATE)
        key, at = rank * count + origin, found
        while at and keys[at - 1] > key:
            keys[at], pairs[at, 0], pairs[at, 1] = keys[at - 1], pairs[at - 1, 0], pairs[at - 1, 1]
            at -= 1
        keys[at], pairs[at, 0], pairs[at, 1] = key, atom, match
        found += 1
    return pairs[:found]


@compiled
def mark_origins(part, count):
    """Tell which atoms of the molecule are in a part."""
    result = np.zeros(count, np.bool_)
    for atom in range(part[0][0]):
        result[part[1][atom, ORIGIN]] = True
    return result


@compiled
def fuse(graph, out, part, ring_bonds, bulk, state):
    """Superpose a part of the molecule onto those already assembled and merge their atoms, if they have any in common.

    Tells if they were merged.
    """
    total, atoms, own = graph[0][0], out[1], part[1]
    pairs = common_atoms(out, part, total)
    real = known = 0
    for i, j in pairs:
        real += atoms[i, NUMBER] != TEMPLATE and own[j, NUMBER] != TEMPLATE
        known += atoms[i, NUMBER] != TEMPLATE or own[j, NUMBER] != TEMPLATE
    if real == 0:
        return False, out
    if known == part[0][0] == 2:
        for i, j in pairs:
            if atoms[i, NUMBER] == TEMPLATE:
                atoms[i, NUMBER] = own[j, NUMBER]
        return True, out
    if known < 3:
        # Real pairs come first
        for k in range(real):
            i, j = pairs[k]
            if graph[1][atoms[i, ORIGIN], DEGREE] - atoms[i, DEGREE] < 2 and part[0][0] != 2:
                add_templates(graph, part, ring_bonds, False, j, mark_origins(out, total), bulk, state)
            else:
                add_templates(graph, out, ring_bonds, False, i, mark_origins(part, total), bulk, state)
        pairs = common_atoms(out, part, total)
    position(out, part, pairs)
    return True, fuse_atoms(graph, out, part, pairs)


@compiled
def position(out, part, pairs):
    """Superpose a part of the molecule onto those already assembled."""
    count, size, atoms = len(pairs), part[0][0], part[1]
    x = part[4][:size]
    reference, moving, weights, moved = np.empty((count, 3)), np.empty((count, 3)), np.empty(count), np.empty((size, 3))
    for k in range(count):
        i, j = pairs[k]
        reference[k], moving[k] = out[4][i], x[j]
        weights[k] = 100.0 if out[1][i, NUMBER] == TEMPLATE else 1.0 if atoms[j, NUMBER] == TEMPLATE else 10000.0
    deviation = superpose(reference, moving, weights, count, x, moved)
    if count > 3:
        for atom in range(size):
            if atoms[atom, STEREO] in (FIRST, SECOND) and atoms[atom, DEGREE] > 2:
                break
        else:
            moving[:, 1] = -moving[:, 1]
            x[:, 1] = -x[:, 1]
            mirrored = np.empty((size, 3))
            if superpose(reference, moving, weights, count, x, mirrored) < deviation:
                moved = mirrored
    x[:] = moved


@leaf
def drop(graph, atom, bond):
    """Remove a bond from those of an atom."""
    links, degree = graph[2], graph[1][atom, DEGREE]
    at = 0
    while links[atom, at] != bond:
        at += 1
    for i in range(at, degree - 1):
        links[atom, i] = links[atom, i + 1]
    graph[1][atom, DEGREE] -= 1


@compiled
def append(joined, part):
    """Append the atoms and bonds of a part of the molecule."""
    size, atoms, links, bonds, x = joined
    offset, first = size[0], size[1]
    count, more = part[0]
    atoms[offset:offset + count], x[offset:offset + count] = part[1][:count], part[4][:count]
    bonds[first:first + more] = part[3][:more]
    bonds[first:first + more, :2] += offset
    for atom in range(count):
        for i in range(part[1][atom, DEGREE]):
            links[offset + atom, i] = first + part[2][atom, i]
    size[0] += count
    size[1] += more


@compiled
def fuse_atoms(graph, out, part, pairs):
    """Merge two parts of the molecule, keeping real atoms rather than placeholders."""
    count, width = out[0][0], graph[2].shape[1]
    joined = new_graph(count + part[0][0], out[0][1] + part[0][1], width)
    append(joined, out)
    append(joined, part)
    size, atoms, links, bonds, x = joined
    merged, later = np.empty((len(pairs), 2), np.int64), np.zeros(size[0], np.bool_)
    removed, deleted = np.zeros(size[0], np.bool_), np.zeros(size[1], np.bool_)
    for k in range(len(pairs)):
        i, j = pairs[k, 0], count + pairs[k, 1]
        merged[k, 0], merged[k, 1] = j, i
        if out[1][i, NUMBER] == TEMPLATE:
            merged[k, 0], merged[k, 1] = i, j
            atoms[j, STEREO] = NO_STEREO
        later[i] = later[j] = True
    for k in range(len(pairs)):
        dropped, kept = merged[k]
        later[dropped] = later[kept] = False
        removed[dropped] = True
        while atoms[dropped, DEGREE]:
            bond = links[dropped, atoms[dropped, DEGREE] - 1]
            atoms[dropped, DEGREE] -= 1
            far = other(bonds, bond, dropped)
            is_double = far == kept or later[far] or bond_between(joined, kept, far) >= 0
            if is_double:
                drop(joined, far, bond)
                deleted[bond] = True
            else:
                bonds[bond, START if bonds[bond, START] == dropped else END] = kept
                links[kept, atoms[kept, DEGREE]] = bond
                atoms[kept, DEGREE] += 1
    result = new_graph(graph[0][0], graph[0][1], width)
    index, bond_index = np.empty(size[0], np.int64), np.empty(size[1], np.int64)
    for atom in range(size[0]):
        if not removed[atom]:
            new = result[0][0]
            index[atom] = new
            result[1][new], result[4][new] = atoms[atom], x[atom]
            result[0][0] += 1
    for bond in range(size[1]):
        if not deleted[bond]:
            new = result[0][1]
            bond_index[bond] = new
            result[3][new] = bonds[bond]
            result[3][new, START], result[3][new, END] = index[bonds[bond, START]], index[bonds[bond, END]]
            result[0][1] += 1
    for atom in range(size[0]):
        if not removed[atom]:
            for i in range(atoms[atom, DEGREE]):
                result[2][index[atom], i] = bond_index[links[atom, i]]
    return result


@compiled
def fuse_all(graph, parts, biggest, ring_bonds, bulk, state):
    """Assemble parts of the molecule around the biggest one."""
    count = len(parts)
    if biggest < 0:
        biggest = find_biggest(parts)
    result, order = parts[biggest], np.empty(count, np.int64)
    count -= 1
    for i in range(count):
        order[i] = i + (i >= biggest)
    changed = True
    while changed and count:
        changed, index = False, 0
        while index < count:
            is_fused, result = fuse(graph, result, parts[order[index]], ring_bonds, bulk, state)
            if is_fused:
                changed = True
                count -= 1
                for i in range(index, count):
                    order[i] = order[i + 1]
            index += 1
    return result


@compiled
def find_biggest(parts):
    """Get the index of the first of the parts with most atoms."""
    best = 0
    for i in range(1, len(parts)):
        if parts[i][0][0] > parts[best][0][0]:
            best = i
    return best


@compiled
def offset(x, y):
    """Move a part of the molecule to the right of the others."""
    low, high, low_part, high_part = np.empty(3), np.empty(3), np.empty(3), np.empty(3)
    for axis in range(3):
        low[axis], high[axis] = x[:, axis].min(), x[:, axis].max()
        low_part[axis], high_part[axis] = y[:, axis].min(), y[:, axis].max()
    shift = high[0] + 2.5 - low_part[0], ((low[1] + high[1]) - (low_part[1] + high_part[1])) / 2.0, 0.0
    for atom in range(len(y)):
        put(y, atom, add(get(y, atom), shift))


@compiled
def build(graph, polygons, jitter, state, memory, is_fast):
    """Set the coordinates of a molecule without hydrogens.

    Gets the size of a ring whose polygon is missing, in which case nothing is done, or 0.
    """
    size, _, _, bonds, x = graph
    label, fragments, ring_bonds, assembly, assemblies, rings, smallest, total = perceive(graph)
    for i in range(total):
        length = rings[i].sum()
        if length >= len(polygons) or math.isnan(polygons[length, 0, 0]):
            return length
    ring_sizes, bulk = smallest_ring_sizes(rings, smallest), bulk_values(graph, ring_bonds)
    chains, starts, group_of, count, groups = find_chains(graph, ring_bonds)
    sizes = np.zeros(fragments, np.int64)
    for atom in range(size[0]):
        sizes[label[atom]] += 1
    order, last = np.empty(fragments, np.int64), 0
    for i in range(fragments):
        if sizes[i] > 1:
            order[last] = i
            last += 1
    # Isolated atoms come last, in reverse order
    for i in range(fragments - 1, -1, -1):
        if sizes[i] == 1:
            order[last] = i
            last += 1
    done, placed, points = 0, np.empty(size[0], np.int64), np.empty((size[0], 3))
    for fragment in order:
        components = []
        for group in range(assemblies):
            bond = 0
            while assembly[bond] != group:
                bond += 1
            if label[bonds[bond, START]] != fragment:
                continue
            parts = []
            for i in range(total):
                bond = 0
                while not rings[i, bond]:
                    bond += 1
                if assembly[bond] == group:
                    parts.append(build_ring(graph, rings[i], ring_sizes, polygons, jitter, memory, is_fast))
            component = fuse_all(graph, parts, -1, ring_bonds, bulk, state)
            check_fragment(graph, component, ring_bonds, True, bulk, state, jitter, memory, is_fast)
            components.append(component)
        biggest = find_biggest(components) if len(components) else -1
        chain = 0
        for group in range(groups):
            first = chain
            while chain < count and group_of[chain] == group:
                chain += 1
            if label[chains[starts[first]]] != fragment:
                continue
            parts = [build_chain(graph, chains[starts[i]:starts[i + 1]]) for i in range(first, chain)]
            component = fuse_all(graph, parts, -1, ring_bonds, bulk, state)
            check_fragment(graph, component, ring_bonds, False, bulk, state, jitter, memory, is_fast)
            components.append(component)
        whole = fuse_all(graph, components, biggest, ring_bonds, bulk, state)
        number = whole[0][0]
        if done:
            offset(points[:done], whole[4][:number])
        points[done:done + number] = whole[4][:number]
        for atom in range(number):
            is_template = whole[1][atom, NUMBER] == TEMPLATE
            placed[done + atom] = -1 if is_template else whole[1][atom, ORIGIN]
        done += number
    for i in range(done):
        if placed[i] >= 0:
            x[placed[i]] = points[i]
    return 0


@leaf
def find_far(graph, atom, near, neighbors):
    """Set the neighbors of an atom of a double bond, the other one being left out, and get their number."""
    count = 0
    for i in range(graph[1][atom, DEGREE]):
        nbr = neighbor(graph, atom, i)
        if nbr != near:
            neighbors[count] = nbr
            count += 1
    return count


@leaf
def can_have_configuration(graph, bond, first, second, neighbors, counts):
    """Tell if a double bond may have a configuration, unlike those of cumulenes and sulfoximines."""
    if graph[3][bond, ORDER] != 2:
        return False
    for i, atom in enumerate((first, second)):
        if not 0 < counts[i] < 3 or graph[1][atom, STEREO] != NO_STEREO:
            return False
        if graph[3][bond_between(graph, atom, neighbors[i, 0]), ORDER] != 1:
            return False
    return True


@compiled
def linear_bond_code(x, first, second, neighbors, counts):
    """Get the stereo code of a double bond aligned with some of its neighbors."""
    is_linear, is_widest, starts = np.zeros(2, np.bool_), np.zeros(2, np.bool_), np.empty(2)
    for i, (atom, far) in enumerate(((first, second), (second, first))):
        widest = -1.0
        for j in range(counts[i]):
            value = abs(angle(get(x, neighbors[i, j]), get(x, atom), get(x, far)))
            is_linear[i] |= abs(value - 180.0) < 0.01
            widest = max(widest, value)
            if j == 0:
                starts[i] = value
        is_widest[i] = starts[i] == widest
    if not is_linear.any():
        return EITHER
    if is_linear.all():
        return FIRST if is_widest[0] != is_widest[1] else SECOND
    bent = 1 if is_linear[0] else 0
    if counts[bent] == 1:
        return FIRST if starts[bent] < 90.0 else SECOND
    return SECOND if is_widest[bent] else FIRST


@compiled
def check_bond_stereo(part, graph, ring_sizes):
    """Rotate double bonds whose configuration is not that of the molecule, except in small rings."""
    size, atoms, links, bonds, x = part
    index = np.empty(0, np.int64)
    for bond in range(size[1]):
        code = bonds[bond, CONFIGURATION]
        if bonds[bond, ORDER] != 2 or bonds[bond, AROMATIC] or code not in (FIRST, SECOND):
            continue
        if 0 < ring_sizes[bond] < 8:
            continue
        if len(index) == 0:
            index = np.full(graph[0][0], -1)
            for atom in range(size[0]):
                index[atoms[atom, ORIGIN]] = atom
        first, second, is_flipped = bonds[bond, START], bonds[bond, END], False
        neighbors, counts = np.empty((2, links.shape[1]), np.int64), np.zeros(2, np.int64)
        for i, (atom, far) in enumerate(((first, second), (second, first))):
            counts[i] = find_far(part, atom, far, neighbors[i])
            if counts[i] == 0:
                break
            origin, k = atoms[atom, ORIGIN], 0
            while neighbor(graph, origin, k) == atoms[far, ORIGIN]:
                k += 1
            if index[neighbor(graph, origin, k)] != neighbors[i, 0]:
                is_flipped = not is_flipped
        if counts[0] == 0 or counts[1] == 0:
            continue
        found = NO_STEREO
        if can_have_configuration(part, bond, first, second, neighbors, counts):
            found = double_bond_code(get(x, neighbors[0, 0]), get(x, first), get(x, second), get(x, neighbors[1, 0]))
            if found == EITHER:
                found = linear_bond_code(x, first, second, neighbors, counts)
        if is_flipped:
            found = SECOND if found == FIRST else FIRST
        if found != code:
            rotate_around_bond(part, bond, ring_sizes[bond] > 0)


@compiled
def rotate_around_bond(part, bond, in_ring):
    """Rotate the atoms at the second end of a bond by half a turn, or only its neighbors in a ring."""
    size, atoms, _, bonds, coords = part
    first, second = bonds[bond, START], bonds[bond, END]
    origin = get(coords, second)
    x, y, z = normalize(subtract(origin, get(coords, first)))
    xy, xz, yz = y * (x * 2.0), (x * 2.0) * z, (y * 2.0) * z
    xx, yy, zz = x * (x * 2.0) - 1.0, y * y * 2.0 - 1.0, z * 2.0 * z - 1.0
    seen, queue = np.zeros(size[0], np.bool_), np.empty(size[0], np.int64)
    seen[first] = seen[second] = True
    queue[0], start, last = second, 0, 1
    while start < last:
        center = queue[start]
        if in_ring and start > 0:
            break
        start += 1
        for i in range(atoms[center, DEGREE]):
            atom = neighbor(part, center, i)
            if seen[atom]:
                continue
            seen[atom] = True
            queue[last] = atom
            last += 1
            a, b, c = subtract(get(coords, atom), origin)
            moved = xx * a + xy * b + xz * c, xy * a + yy * b + yz * c, xz * a + yz * b + zz * c
            put(coords, atom, add(moved, origin))


@compiled
def place_hydrogens(graph, ring_sizes, state):
    """Place hydrogens along the free directions around their neighbors."""
    size, atoms, _, _, x = graph
    bulk, vectors = bulk_values(graph, ring_sizes > 0), np.empty((graph[2].shape[1] + 4, 3))
    for atom in range(size[0]):
        if is_hydrogen(atoms, atom) or not explicit_hydrogens(graph, atom):
            continue
        count, at, center = valence_vectors(graph, atom, 1.5, bulk, False, state, vectors), 0, get(x, atom)
        if count == 0:
            continue
        for i in range(atoms[atom, DEGREE]):
            nbr = neighbor(graph, atom, i)
            if is_hydrogen(atoms, nbr):
                direction = subtract(get(vectors, min(at, count - 1)), center)
                length = COVALENT[atoms[atom, NUMBER]] + COVALENT[atoms[nbr, NUMBER]]
                put(x, nbr, add(center, scale(direction, length / norm(direction))))
                at += 1


@compiled
def has_bumps(graph, active, flags):
    """Tell if atoms are too close."""
    count = len(active)
    width = (count + 3) // 4 * 4
    columns, sums = np.zeros(3 * width), np.zeros(count * width)
    for i in range(count):
        for axis in range(3):
            columns[axis * width + i] = graph[4][active[i], axis]
    add_radii(graph, active, flags, sums, width)
    return nonbonded_energy(columns, np.zeros(3 * width), count, width, sums) > BUMP_ENERGY


@leaf
def can_have_stereo(graph, atom):
    """Tell if an atom can be a stereocenter, which some phosphorus and sulfur atoms cannot, e.g. those of acids."""
    atoms = graph[1]
    number, charge, degree = atoms[atom, NUMBER], atoms[atom, CHARGE], atoms[atom, DEGREE]
    kind = valence_type(number, charge)
    if kind == 7:
        return True
    if degree - explicit_hydrogens(graph, atom) < 3:
        return False
    single, double = count_orders(graph, atom, 1), count_orders(graph, atom, 2)
    if (kind in (6, 14) or (number == 15 and kind == 15 and degree == 3)) and single == degree:
        return True
    terminal, is_oxide = 0, False
    for i in range(degree):
        nbr = neighbor(graph, atom, i)
        is_oxide |= charge == 1 and atoms[nbr, CHARGE] == -1
        if atoms[nbr, NUMBER] == 8:
            terminal += atoms[nbr, DEGREE] - explicit_hydrogens(graph, nbr) == 1 - int(is_hydrogen(atoms, atom))
    if kind in (16, 34, 52):
        is_bonded = single == 2 and double in (1, 2)
    elif kind in (15, 33, 83):
        is_bonded = (single in (2, 3) and double == 1) or (single == 3 and is_oxide)
    else:
        return False
    return is_bonded and terminal < 2


@compiled
def is_wrong(graph, atom):
    """Tell if the configuration of an atom is wrong, acids and sulfoniums always being so."""
    _, atoms, _, _, x = graph
    if atoms[atom, STEREO] not in (FIRST, SECOND):
        return False
    if not can_have_stereo(graph, atom):
        return True
    degree, points = atoms[atom, DEGREE], np.zeros((4, 3))
    for i in range(min(degree, 4)):
        points[i] = x[neighbor(graph, atom, i)]
    ends = get(points, 0), get(points, 1), get(points, 2), get(points, 3)
    return tetrahedral_code(*ends, degree, get(x, atom)) != atoms[atom, STEREO]


@leaf
def invert_center(graph, atom):
    """Invert a stereocenter by moving it across the plane of three of its neighbors."""
    _, atoms, _, _, x = graph
    if atoms[atom, DEGREE] == 3:
        total = 0.0, 0.0, 0.0
        for i in range(3):
            total = add(total, subtract(get(x, atom), get(x, neighbor(graph, atom, i))))
        put(x, atom, subtract(get(x, atom), normalize(total)))
    elif atoms[atom, DEGREE] == 4:
        moved = neighbor(graph, atom, 0)
        for i in range(1, 4):
            nbr = neighbor(graph, atom, i)
            if atoms[nbr, DEGREE] < atoms[moved, DEGREE]:
                moved = nbr
        shift = subtract(get(x, moved), get(x, atom))
        put(x, atom, subtract(get(x, atom), shift))
        put(x, moved, subtract(get(x, atom), shift))


@compiled
def minimize_around(graph, atom, iterations, jitter, is_fast):
    """Minimize the energy of the surroundings of an atom."""
    size, atoms, _, _, x = graph
    count = size[0]
    depth, queue, first, last = np.full(count, -1), np.empty(count, np.int64), 0, 1
    depth[atom], queue[0] = 0, atom
    while first < last:
        center = queue[first]
        first += 1
        for i in range(atoms[center, DEGREE]):
            nbr = neighbor(graph, center, i)
            if depth[nbr] < 0:
                depth[nbr] = depth[center] + 1
                queue[last] = nbr
                last += 1
    skipped, flags, terms = np.empty(count, np.bool_), np.zeros((count, count), np.uint8), new_terms(graph, 2)
    for i in range(count):
        skipped[i] = is_skipped(graph, i)
    add_terms(graph, skipped, flags, terms)
    updated = list_active(skipped)
    for i in range(count):
        is_near = 0 <= depth[i] <= LOCAL_RADIUS
        skipped[i] = not is_near and (skipped[i] or depth[i] > LOCAL_RADIUS)
    add_terms(graph, skipped, flags, terms)
    active, moved = list_active(skipped), x[:count].copy()
    if is_fast:
        quick.settle(moved, active, quick.make_field(graph, active, flags, terms), iterations, jitter)
    else:
        shake(moved, active, jitter)
        descend(moved, active, make_field(graph, active, flags, terms), iterations, TOLERANCE)
    # Hydrogens left out at first are not updated
    for i in updated:
        x[i] = moved[i]
    if len(updated) < count:
        update_carbon_hydrogens(graph)


@compiled
def finish(graph, ring_sizes, jitter, state, is_fast):
    """Place the hydrogens of a molecule and clean it up."""
    place_hydrogens(graph, ring_sizes, state)
    skipped, flags, terms = start_field(graph)
    iterations = ITERATIONS
    if has_bumps(graph, list_active(skipped), flags):
        iterations = BUMP_ITERATIONS
        minimize_all(graph, skipped, flags, terms, BUMP_ITERATIONS, jitter, is_fast)
    check_bond_stereo(graph, graph, ring_sizes)
    wrong, count = np.empty(graph[0][0], np.int64), 0
    for atom in range(graph[0][0]):
        # Inverting a stereocenter may change the configuration of the next ones
        if is_wrong(graph, atom):
            invert_center(graph, atom)
            wrong[count] = atom
            count += 1
    for i in range(count):
        if is_wrong(graph, wrong[i]):
            minimize_around(graph, wrong[i], iterations, jitter, is_fast)
    if count:
        check_bond_stereo(graph, graph, ring_sizes)


@compiled
def generate(graph, polygons, jitter, state, memory, is_fast):
    """Set the coordinates of a graph with explicit hydrogens, see `build` for the value it gets."""
    heavy = remove_hydrogens(graph, graph[2].shape[1])
    missing = build(heavy, polygons, jitter, state, memory, is_fast)
    if missing:
        return missing
    _, _, _, _, _, rings, _, total = perceive(graph)
    for atom in range(heavy[0][0]):
        graph[4][heavy[1][atom, ORIGIN]] = heavy[4][atom]
    finish(graph, smallest_ring_sizes(rings, total), jitter, state, is_fast)
    return 0


@compiled
def relax(graph, iterations, jitter, is_fast):
    """Minimize the energy of a graph with coordinates and get the number of iterations."""
    skipped, flags, terms = start_field(graph)
    return minimize_all(graph, skipped, flags, terms, iterations, jitter, is_fast)


@compiled
def locate_hydrogens(graph, known, is_3d, state):
    """Perceive a graph and place all the hydrogens of the atoms to which some were added.

    :param known: number of atoms with coordinates, those added coming last
    """
    size, atoms, _, _, x = graph
    _, _, ring_bonds, _, _, rings, _, total = perceive(graph)
    if known == size[0]:
        return
    bulk, vectors = bulk_values(graph, ring_bonds), np.empty((graph[2].shape[1] + 4, 3))
    chosen = np.zeros(known, np.bool_)
    for atom in range(known, size[0]):
        chosen[neighbor(graph, atom, 0)] = True
    for atom in range(known):
        if not chosen[atom] or is_hydrogen(atoms, atom) or not explicit_hydrogens(graph, atom):
            continue
        if is_3d:
            count = valence_vectors(graph, atom, 1.5, bulk, False, state, vectors)
        else:
            count = drawn_vectors(graph, atom, ring_bonds, rings, total, bulk, state, vectors)
        if count == 0:
            continue
        center, at = get(x, atom), 0
        for i in range(atoms[atom, DEGREE]):
            nbr = neighbor(graph, atom, i)
            if not is_hydrogen(atoms, nbr):
                continue
            point, length = get(vectors, min(at, count - 1)), 1.0
            if at >= count:
                point = add(point, (0.5, 0.5, 0.5 * is_3d))
            if is_3d:
                length = COVALENT[atoms[atom, NUMBER]] + COVALENT[atoms[nbr, NUMBER]]
            put(x, nbr, add(center, set_length(subtract(point, center), length)))
            at += 1


@leaf
def direction(graph, start, end):
    """Get the direction from an atom to another."""
    return set_length(subtract(get(graph[4], end), get(graph[4], start)), 1.0)


@compiled
def drawn_vectors(graph, atom, ring_bonds, rings, total, bulk, state, vectors):
    """Set positions in 2D for the hydrogens of an atom and get their number."""
    _, atoms, links, _, x = graph
    center, degree = get(x, atom), atoms[atom, DEGREE]
    placed, count, in_ring = np.empty(degree, np.int64), 0, 0
    for i in range(degree):
        in_ring += ring_bonds[links[atom, i]]
        nbr = neighbor(graph, atom, i)
        if not is_hydrogen(atoms, nbr):
            placed[count] = nbr
            count += 1
    if count == 0:
        for i, vector in enumerate(((1.0, 0.0, 0.0), (-0.5, 0.87, 0.0), (-0.5, -0.87, 0.0))):
            put(vectors, i, add(center, vector))
        found = 3
    elif count == 1:
        if atoms[atom, HYBRID] == SP:
            put(vectors, 0, add(center, direction(graph, placed[0], atom)))
            return 1
        around_one(graph, atom, placed[0], in_ring < 2, vectors)
        found = min(3, degree - 1)
    elif count == 2:
        first, second = placed[0], placed[1]
        if bulk[second] < bulk[first]:
            first, second = second, first
        away = direction(graph, first, atom), direction(graph, second, atom)
        if in_ring < 2 or degree < 4:
            middle = set_length(add(away[0], away[1]), 1.0)
            away = middle, set_length(add(direction(graph, atom, first), middle), 1.0)
        found = min(2, degree - 2)
        for i in range(found):
            put(vectors, i, add(center, away[0] if i == 0 else away[1]))
    else:
        first, second = pick_neighbors(graph, atom, placed, count == 3 and in_ring == 3, rings, total, bulk)
        total_direction = add(direction(graph, atom, first), direction(graph, atom, second))
        put(vectors, 0, add(center, set_length(total_direction, 1.0)))
        found = 1
    for _ in range(degree - count - found):
        a, b, _ = draw(state, -0.5, 0.5), draw(state, -0.5, 0.5), draw(state, -0.5, 0.5)
        put(vectors, found, add(center, set_length((a, b, 0.0), 1.0)))
        found += 1
    return found


@compiled
def pick_neighbors(graph, atom, placed, can_be_shared, rings, total, bulk):
    """Get the least bulky of three neighbors, or those that are not along a bond shared by two rings."""
    if can_be_shared:
        uses = np.zeros(3, np.int64)
        for i in range(3):
            bond = bond_between(graph, atom, placed[i])
            for j in range(total):
                uses[i] += rings[j, bond]
        if uses.sum() == 4 and uses.max() == 2 and uses.min() == 1:
            chosen = placed[:3][uses == 1]
            return chosen[0], chosen[1]
    order = placed[:3].copy()
    for i in range(1, 3):
        for j in range(i, 0, -1):
            if bulk[order[j]] < bulk[order[j - 1]]:
                order[j], order[j - 1] = order[j - 1], order[j]
    return order[0], order[1]


@compiled
def around_one(graph, atom, near, in_chain, vectors):
    """Set positions around an atom with a single neighbor, the first being trans to the next atom."""
    _, atoms, _, _, x = graph
    center = get(x, atom)
    first = distance(center, get(x, near))
    targets, template, points, count = np.empty((3, 3)), np.zeros((3, 3)), np.empty((3, 3)), 2
    put(targets, 0, center)
    put(targets, 1, get(x, near))
    put(template, 1, (first, 0.0, 0.0))
    far = second_shell(graph, atom, near) if 2 <= atoms[near, DEGREE] <= 3 else -1
    if far >= 0:
        second = distance(get(x, near), get(x, far))
        put(targets, 2, get(x, far))
        put(template, 2, (first + 0.5 * second, -0.87 * second, 0.0))
        count = 3
    last = (-1.0, 0.0, 0.0) if in_chain else (0.5, 0.87, 0.0)
    for i, vector in enumerate(((-0.5, 0.87, 0.0), (-0.5, -0.87, 0.0), last)):
        put(points, i, scale(vector, 1.5))
    superpose(targets, template, np.ones(3), count, points, vectors)
