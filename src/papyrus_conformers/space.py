# -*- coding: utf-8 -*-

"""Compiled graphs, vectors and positions around atoms, see `graph` and `geometry`."""

import math

import numpy as np

from papyrus_conformers.caching import cached_njit
from papyrus_conformers.elements import ELEMENTS, TEMPLATE
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, SP, SP2, is_metal
from papyrus_conformers.trigonometry import arccosine
from papyrus_conformers.vector import fill, pack, unpack

EPSILON = 2.220446049250313e-16
PI = 3.14159

# Columns of the atoms and bonds of graphs, which are tuples of sizes, atoms, bonds of each atom, bonds and coordinates
NUMBER, CHARGE, RADICAL, ISOTOPE, STEREO, ORIGIN, HYBRID, IMPLICIT, DEGREE = range(9)
START, END, ORDER, CONFIGURATION, AROMATIC = range(5)

VDW = np.array([element[0] for element in ELEMENTS])
COVALENT = np.array([element[1] for element in ELEMENTS])
VALENCES = np.array([[*element[3], *[-1] * (7 - len(element[3]))] for element in ELEMENTS])
METALS = np.array([is_metal(number) for number in range(len(ELEMENTS))])

compiled = cached_njit(error_model="numpy")
# For functions that do not create arrays, whose references are not counted
leaf = cached_njit(error_model="numpy", _nrt=False)


@compiled
def new_graph(atoms, bonds, width):
    """Create an empty graph with room for some atoms and bonds."""
    return (
        np.zeros(2, np.int64),
        np.empty((atoms, 9), np.int64),
        np.empty((atoms, width), np.int64),
        np.empty((bonds, 5), np.int64),
        np.empty((atoms, 3), np.float64),
    )


@leaf
def add_bond(graph, first, second, order, configuration, aromatic):
    """Add a bond."""
    size, atoms, links, bonds, _ = graph
    new = size[1]
    size[1] += 1
    bonds[new, START], bonds[new, END], bonds[new, ORDER] = first, second, order
    bonds[new, CONFIGURATION], bonds[new, AROMATIC] = configuration, aromatic
    for atom in (first, second):
        links[atom, atoms[atom, DEGREE]] = new
        atoms[atom, DEGREE] += 1


@leaf
def other(bonds, bond, atom):
    """Get the atom at the other end of a bond."""
    return bonds[bond, START] + bonds[bond, END] - atom


@leaf
def neighbor(graph, atom, i):
    """Get a neighbor of an atom, in the order of its bonds."""
    return other(graph[3], graph[2][atom, i], atom)


@leaf
def bond_between(graph, first, second):
    """Get the bond between two atoms, -1 if there is none."""
    for i in range(graph[1][first, DEGREE]):
        if neighbor(graph, first, i) == second:
            return graph[2][first, i]
    return -1


@leaf
def is_hydrogen(atoms, atom):
    """Tell if an atom is a hydrogen of natural abundance."""
    return atoms[atom, NUMBER] == 1 and atoms[atom, ISOTOPE] == 0


@leaf
def explicit_hydrogens(graph, atom):
    """Get the number of hydrogens bonded to an atom."""
    count = 0
    for i in range(graph[1][atom, DEGREE]):
        count += is_hydrogen(graph[1], neighbor(graph, atom, i))
    return count


@leaf
def hydrogens(graph, atom):
    """Get the total number of hydrogens of an atom."""
    return explicit_hydrogens(graph, atom) + graph[1][atom, IMPLICIT]


@leaf
def sum_orders(graph, atom):
    """Get the sum of the orders of the bonds of an atom."""
    total = 0
    for i in range(graph[1][atom, DEGREE]):
        total += graph[3][graph[2][atom, i], ORDER]
    return total


@leaf
def count_orders(graph, atom, order):
    """Get the number of bonds of an atom with some order."""
    count = 0
    for i in range(graph[1][atom, DEGREE]):
        count += graph[3][graph[2][atom, i], ORDER] == order
    return count


@leaf
def valence_type(number, charge):
    """Get the atomic number of the element with the same valence electrons as a charged atom."""
    if number == 0 or number >= TEMPLATE or abs(charge) > 8:
        return 0
    return max(number - charge, 0)


@leaf
def atom_valence(number, charge, total):
    """Get the smallest valence of an atom that is not below a sum of bond orders, -1 if it has none."""
    kind, last = valence_type(number, charge), -1
    for i in range(VALENCES.shape[1]):
        value = VALENCES[kind, i]
        if value < 0:
            break
        if value >= total:
            return value
        last = value
    return last


@leaf
def estimate_implicit(graph, atom):
    """Estimate the number of implicit hydrogens of an atom from its valence."""
    atoms = graph[1]
    number, charge, radical = atoms[atom, NUMBER], atoms[atom, CHARGE], atoms[atom, RADICAL]
    if number == 0 or number >= TEMPLATE:
        return 0
    if METALS[number] and not (number == 13 and charge < 0):
        return 0
    total = sum_orders(graph, atom)
    if number == 1:
        return max(1 - abs(charge) - total, 0)
    valence = atom_valence(number, charge, total)
    if valence < 0:
        return 0
    missing = 0 if radical == 0 else 1 if radical in (2, 4) else 2
    return max(valence - total - missing, 0)


@leaf
def get(x, atom):
    """Get the position of an atom."""
    return x[atom, 0], x[atom, 1], x[atom, 2]


@leaf
def put(x, atom, a):
    """Set the position of an atom."""
    x[atom, 0], x[atom, 1], x[atom, 2] = a


@leaf
def add(a, b):
    """Add two vectors."""
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@leaf
def subtract(a, b):
    """Subtract a vector from another."""
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@leaf
def scale(a, factor):
    """Multiply a vector by a number."""
    return a[0] * factor, a[1] * factor, a[2] * factor


@leaf
def dot(a, b):
    """Get the dot product of two vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@leaf
def cross(a, b):
    """Get the cross product of two vectors."""
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@leaf
def norm(a):
    """Get the length of a vector."""
    return math.sqrt(dot(a, a))


@leaf
def distance(a, b):
    """Get the distance between two points."""
    return norm(subtract(a, b))


@leaf
def normalize(a):
    """Scale a vector to unit length, unless it is null."""
    length = norm(a)
    return scale(a, 1.0 / length) if length > EPSILON else a


@leaf
def set_length(a, length):
    """Give a length to a vector, the order of squares changing the last digits."""
    x, y, z = a
    size = math.sqrt(y * y + z * z + x * x)
    return scale(a, length / size) if size > EPSILON else a


@leaf
def normalize_last(a):
    """Normalize a vector, adding the square of its last component first."""
    x, y, z = a
    length = math.sqrt(z * z + x * x + y * y)
    return scale(a, 1.0 / length) if length > EPSILON else a


@leaf
def angle(a, b, c):
    """Get the angle at the second of three points, in degrees."""
    u, v = normalize(subtract(a, b)), normalize(subtract(c, b))
    return math.acos(min(max(dot(u, v), -1.0), 1.0)) * 180.0 / PI


@leaf
def dihedral(a, b, c, d):
    """Get the unsigned dihedral angle between four points in degrees, NaN if three of them are aligned."""
    first, second = cross(subtract(a, b), subtract(c, b)), cross(subtract(b, c), subtract(d, c))
    size = math.sqrt(dot(first, first) * dot(second, second))
    if not size > 0.0:
        return math.nan
    return arccosine(min(max(dot(first, second) / size, -1.0), 1.0)) * 180.0 / PI


@leaf
def rotation(b, first, second):
    """Get the cosine and sine of the rotation cancelling an element of a matrix, and the new diagonal elements."""
    gap = second - first
    if abs(gap) + abs(b) <= abs(gap):
        t = b / gap
    else:
        q = 0.5 * gap / b
        t = 1.0 / (abs(q) + math.sqrt(1.0 + q * q))
        t = -t if q < 0 else t
    c = 1.0 / math.sqrt(t * t + 1.0)
    s = t * c
    return (
        c, s, (second * s - b * (c + c)) * s + first * c * c, (s * first + b * (c + c)) * s + c * second * c,
    )


@leaf
def turn(c, s, a, b):
    """Rotate two elements, or vectors of elements."""
    return c * a - s * b, s * a + c * b


@leaf
def highest_eigenvector(d0, d1, d2, d3, a01, a02, a12, a03, a13, a23):
    """Get the eigenvector of a symmetric 4x4 matrix with the highest eigenvalue, see `geometry.jacobi`."""
    v0, v1 = pack(1.0, 0.0, 0.0, 0.0), pack(0.0, 1.0, 0.0, 0.0)
    v2, v3 = pack(0.0, 0.0, 1.0, 0.0), pack(0.0, 0.0, 0.0, 1.0)
    for _ in range(30):
        off = abs(a01) + abs(a02) + abs(a12) + abs(a03) + abs(a13) + abs(a23)
        diagonal = abs(d0) + abs(d1) + abs(d2) + abs(d3)
        if off == 0.0 or (diagonal > 0.0 and off / diagonal <= 1e-12):
            break
        if a01 != 0.0:
            c, s, d0, d1 = rotation(a01, d0, d1)
            a01 = 0.0
            a02, a12 = turn(c, s, a02, a12)
            a03, a13 = turn(c, s, a03, a13)
            v0, v1 = turn(fill(c), fill(s), v0, v1)
        if a02 != 0.0:
            c, s, d0, d2 = rotation(a02, d0, d2)
            a02 = 0.0
            a01, a12 = turn(c, s, a01, a12)
            a03, a23 = turn(c, s, a03, a23)
            v0, v2 = turn(fill(c), fill(s), v0, v2)
        if a12 != 0.0:
            c, s, d1, d2 = rotation(a12, d1, d2)
            a12 = 0.0
            a01, a02 = turn(c, s, a01, a02)
            a13, a23 = turn(c, s, a13, a23)
            v1, v2 = turn(fill(c), fill(s), v1, v2)
        if a03 != 0.0:
            c, s, d0, d3 = rotation(a03, d0, d3)
            a03 = 0.0
            a01, a13 = turn(c, s, a01, a13)
            a02, a23 = turn(c, s, a02, a23)
            v0, v3 = turn(fill(c), fill(s), v0, v3)
        if a13 != 0.0:
            c, s, d1, d3 = rotation(a13, d1, d3)
            a13 = 0.0
            a01, a03 = turn(c, s, a01, a03)
            a12, a23 = turn(c, s, a12, a23)
            v1, v3 = turn(fill(c), fill(s), v1, v3)
        if a23 != 0.0:
            c, s, d2, d3 = rotation(a23, d2, d3)
            a23 = 0.0
            a02, a03 = turn(c, s, a02, a03)
            a12, a13 = turn(c, s, a12, a13)
            v2, v3 = turn(fill(c), fill(s), v2, v3)
    # Eigenvalues are sorted by exchanges, which matters when some are equal
    lowest, value = 0, d0
    if d1 - value < -1e-7:
        lowest, value = 1, d1
    if d2 - value < -1e-7:
        lowest, value = 2, d2
    if d3 - value < -1e-7:
        lowest, value = 3, d3
    if lowest == 1:
        d1, v1 = d0, v0
    elif lowest == 2:
        d2, v2 = d0, v0
    elif lowest == 3:
        d3, v3 = d0, v0
    lowest, value = 1, d1
    if d2 - value < -1e-7:
        lowest, value = 2, d2
    if d3 - value < -1e-7:
        lowest, value = 3, d3
    if lowest == 2:
        d2, v2 = d1, v1
    elif lowest == 3:
        d3, v3 = d1, v1
    return unpack(v2 if d3 - d2 < -1e-7 else v3)

@leaf
def superpose(reference, moving, weights, count, points, out):
    """Move points with the transformation superposing a set of points onto a reference, and get the deviation."""
    if count == 1:
        shift = subtract(get(reference, 0), get(moving, 0))
        for i in range(len(points)):
            put(out, i, add(get(points, i), shift))
        return 0.0
    rx = ry = rz = mx = my = mz = total = 0.0
    for i in range(count):
        root = math.sqrt(weights[i])
        rx += reference[i, 0] * root
        ry += reference[i, 1] * root
        rz += reference[i, 2] * root
        mx += moving[i, 0] * root
        my += moving[i, 1] * root
        mz += moving[i, 2] * root
        total += root
    center_r, center_m = (rx / total, ry / total, rz / total), (mx / total, my / total, mz / total)
    xx = xy = xz = yx = yy = yz = zx = zy = zz = 0.0
    for i in range(count):
        r, p, w = subtract(get(reference, i), center_r), subtract(get(moving, i), center_m), weights[i]
        xx += w * p[0] * r[0]
        xy += w * p[0] * r[1]
        xz += w * p[0] * r[2]
        yx += w * p[1] * r[0]
        yy += w * p[1] * r[1]
        yz += w * p[1] * r[2]
        zx += w * p[2] * r[0]
        zy += w * p[2] * r[1]
        zz += w * p[2] * r[2]
    q0, q1, q2, q3 = highest_eigenvector(
        xx + yy + zz, xx - yy - zz, -(xx - yy + zz), zz - xx - yy,
        zy - yz, xz - zx, xy + yx, yx - xy, zx + xz, yz + zy,
    )
    first = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)
    second = 2.0 * (q1 * q2 - q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 + q0 * q1)
    third = 2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
    deviation = 0.0
    for i in range(count):
        r, p = subtract(get(reference, i), center_r), subtract(get(moving, i), center_m)
        dx, dy, dz = subtract(r, (dot(first, p), dot(second, p), dot(third, p)))
        deviation += dx * dx + dy * dy + dz * dz
    for i in range(len(points)):
        p = subtract(get(points, i), center_m)
        put(out, i, add((dot(first, p), dot(second, p), dot(third, p)), center_r))
    return math.sqrt(deviation / count)


@leaf
def tetrahedral_code(a, b, c, d, count, center):
    """Get the stereo code of an atom from the positions of its neighbors, in the order of its bonds."""
    if count not in (3, 4):
        return NO_STEREO
    a, b, c = subtract(a, center), subtract(b, center), subtract(c, center)
    d = scale(add(add(a, b), c), -1.0) if count == 3 else subtract(d, center)
    normal = cross(subtract(a, b), subtract(c, b))
    volume = dot(subtract(d, b), normal)
    size = dot(normal, normal)
    if math.sqrt(size) <= EPSILON or volume * volume / size < 1e-5:
        return EITHER
    return FIRST if volume < 0 else SECOND


@leaf
def double_bond_code(first, start, end, second):
    """Get the stereo code of a double bond from the positions of a neighbor of each end."""
    axis = subtract(end, start)
    size = dot(axis, axis)
    if size < EPSILON:
        return EITHER
    value = dot(cross(subtract(first, start), axis), cross(scale(axis, -1.0), subtract(second, end))) / (size * size)
    if abs(value) < 1e-4:
        return EITHER
    return FIRST if value > 0 else SECOND


@leaf
def draw(state, low, high):
    """Draw a number between two bounds, see `SubtractiveRandom`."""
    state[55] = (state[55] + 1) % 55
    state[56] = (state[56] + 1) % 55
    value = (state[state[55]] - state[state[56]]) & 0xFFFFFFFF
    state[state[55]] = value
    return low + (high - low) * (((value >> 4) % 1000007) / 1000007.0)


@leaf
def second_shell(graph, atom, near):
    """Get the first other neighbor of a neighbor of an atom, -1 if the latter is linear."""
    if graph[1][near, HYBRID] != SP:
        for i in range(graph[1][near, DEGREE]):
            nbr = neighbor(graph, near, i)
            if nbr != atom:
                return nbr
    return -1


@leaf
def bulk_of(graph, atom, bulk, by_origin):
    """Get the bulk of an atom, given for the atoms of the graph or of the molecule it is a part of."""
    return bulk[graph[1][atom, ORIGIN] if by_origin else atom]


@compiled
def fit_directions(center, first, second, start, next_start, directions, count, length, vectors):
    """Superpose the start of a template around an atom and transform the remaining directions with it."""
    size = 2 if next_start[0] == math.inf else 3
    targets, template, weights, points = np.empty((3, 3)), np.empty((3, 3)), np.ones(3), np.empty((count, 3))
    put(targets, 0, center)
    put(targets, 1, first)
    put(targets, 2, second)
    put(template, 0, (0.0, 0.0, 0.0))
    put(template, 1, start)
    put(template, 2, next_start)
    for i in range(count):
        put(points, i, scale(directions[i], length))
    superpose(targets, template, weights, size, points, vectors)


@compiled
def valence_vectors(graph, atom, length, bulk, by_origin, state, vectors):
    """Set ideal positions for the hydrogens and placeholders around an atom, and get their number.

    :param bulk: values ranking the bulk of atoms
    :param by_origin: are these values those of the molecule rather than the graph
    :param state: state of the random generator, empty to leave out the fifth and next neighbors
    """
    _, atoms, links, bonds, x = graph
    degree, center, hybrid = atoms[atom, DEGREE], get(x, atom), atoms[atom, HYBRID]
    placed, missing = np.empty(degree + 1, np.int64), np.empty(degree + 1, np.int64)
    count = left = 0
    for i in range(degree):
        nbr = neighbor(graph, atom, i)
        if is_hydrogen(atoms, nbr) or atoms[nbr, NUMBER] == TEMPLATE:
            missing[left] = nbr
            left += 1
        else:
            placed[count] = nbr
            count += 1
    if atoms[atom, NUMBER] == 7 and degree < 4 and degree - hydrogens(graph, atom) < 3:
        can_be_planar, is_conjugated = atoms[atom, CHARGE] <= 0, False
        for i in range(degree):
            can_be_planar |= bonds[links[atom, i], ORDER] != 1
            is_conjugated |= atoms[neighbor(graph, atom, i), HYBRID] == SP2
        if can_be_planar and is_conjugated:
            hybrid = SP2
    if hybrid == SP and count < 2:
        if count == 0:
            put(vectors, 0, add(center, (1.0, 0.0, 0.0)))
        else:
            put(vectors, 0, add(center, scale(normalize_last(subtract(center, get(x, placed[0]))), length)))
        return 1
    if hybrid in (SP, SP2):
        return trigonal_vectors(graph, atom, placed, count, missing, left, length, bulk, by_origin, vectors)
    found = tetrahedral_vectors(graph, atom, placed, count, length, vectors)
    if len(state):
        for _ in range(degree - count - found):
            direction = draw(state, -0.5, 0.5), draw(state, -0.5, 0.5), draw(state, -0.5, 0.5)
            put(vectors, found, add(center, set_length(direction, 1.0)))
            found += 1
    return found


@compiled
def tetrahedral_vectors(graph, atom, placed, count, length, vectors):
    """Set the free positions around a tetrahedral atom and get their number."""
    _, atoms, _, _, x = graph
    a, b, c, d = (1.0, 0.0, 0.0), (-0.334, -0.471, 0.816), (-0.334, -0.471, -0.816), (-0.334, 0.945, 0.0)
    center, nowhere = get(x, atom), (math.inf, math.inf, math.inf)
    if count == 0:
        for i, direction in enumerate((a, b, c, d)):
            put(vectors, i, add(center, scale(direction, length)))
        return 4
    first = get(x, placed[0])
    if count == 1:
        d1 = distance(center, first)
        second, target, start = second_shell(graph, atom, placed[0]), nowhere, nowhere
        if second >= 0:
            target = get(x, second)
            d2 = distance(first, target)
            start = d1 + 0.334 * d2, -0.945 * d2, 0.0
        fit_directions(center, first, target, scale(a, d1), start, (b, c, d), 3, length, vectors)
        found = 3
    elif count == 2:
        second = get(x, placed[1])
        starts = scale(a, distance(center, first)), scale(b, distance(center, second))
        fit_directions(center, first, second, starts[0], starts[1], (c, d), 2, length, vectors)
        if atoms[atom, STEREO] not in (FIRST, SECOND):
            sort_by_equatorial(graph, atom, vectors)
        found = 2
    elif count == 3:
        total = 0.0, 0.0, 0.0
        for i in range(3):
            total = add(total, set_length(subtract(center, get(x, placed[i])), 1.0))
        put(vectors, 0, add(center, scale(set_length(total, 1.0), length)))
        return 1
    else:
        return 0
    if atoms[atom, STEREO] in (FIRST, SECOND):
        if count == 1:
            code = tetrahedral_code(first, get(vectors, 0), get(vectors, 1), get(vectors, 2), 4, center)
        else:
            code = tetrahedral_code(first, get(x, placed[1]), get(vectors, 0), get(vectors, 1), 4, center)
        if code != atoms[atom, STEREO]:
            swap(vectors)
    return found


@leaf
def swap(vectors):
    """Exchange the first two positions."""
    first, second = get(vectors, 0), get(vectors, 1)
    put(vectors, 0, second)
    put(vectors, 1, first)


@leaf
def sort_by_equatorial(graph, atom, vectors):
    """Put the most equatorial of two positions first."""
    _, atoms, _, _, x = graph
    first, second = neighbor(graph, atom, 0), neighbor(graph, atom, 1)
    degree = atoms[second, DEGREE]
    if degree < 2 or (atoms[first, DEGREE] < 2 and atoms[atom, DEGREE] < 3):
        return
    third = neighbor(graph, second, 0)
    if third == atom:
        third = neighbor(graph, second, 1)
    if atoms[third, NUMBER] == TEMPLATE and degree > 2:
        third = neighbor(graph, second, 2)
    if third == atom:
        return
    ends = get(x, atom), get(x, second), get(x, third)
    if dihedral(get(vectors, 1), *ends) > dihedral(get(vectors, 0), *ends):
        swap(vectors)


@compiled
def trigonal_vectors(graph, atom, placed, count, missing, left, length, bulk, by_origin, vectors):
    """Set the free positions around a planar atom and get their number."""
    _, atoms, _, _, x = graph
    a, b, c = (1.0, 0.0, 0.0), (-0.5, 0.866, 0.0), (-0.5, -0.866, 0.0)
    center, nowhere = get(x, atom), (math.inf, math.inf, math.inf)
    if count == 0:
        for i, direction in enumerate((a, b, c)):
            put(vectors, i, add(center, scale(direction, length)))
        return 3
    if count == 1:
        near, first = placed[0], get(x, placed[0])
        d1 = distance(center, first)
        second = second_shell(graph, atom, near) if 2 <= atoms[near, DEGREE] <= 3 else -1
        target, start = nowhere, nowhere
        if second >= 0:
            target = get(x, second)
            d2 = distance(first, target)
            start = d1 + 0.5 * d2, 0.866 * d2, 0.0
        fit_directions(center, first, target, (d1, 0.0, 0.0), start, (b, c), 2, length, vectors)
        if second >= 0 and left > 1:
            if bulk_of(graph, missing[1], bulk, by_origin) < bulk_of(graph, missing[0], bulk, by_origin):
                swap(vectors)
        return 2
    if count == 2:
        near, far = placed[0], placed[1]
        if bulk_of(graph, far, bulk, by_origin) < bulk_of(graph, near, bulk, by_origin):
            near, far = far, near
        total = add(normalize(subtract(center, get(x, near))), normalize_last(subtract(center, get(x, far))))
        put(vectors, 0, add(center, scale(normalize_last(total), length)))
        return 1
    return 0
