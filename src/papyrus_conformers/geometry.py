# -*- coding: utf-8 -*-

"""Superposition of points, and directions of the bonds around atoms."""

import math
from collections.abc import Callable

from papyrus_conformers.elements import TEMPLATE
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, SP, SP2, Graph
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.trigonometry import arccosine

EPSILON = 2.220446049250313e-16
PI = 3.14159

Point = tuple[float, float, float]

# Rounded tetrahedral directions
TETRAHEDRON = ((1.0, 0.0, 0.0), (-0.334, -0.471, 0.816), (-0.334, -0.471, -0.816), (-0.334, 0.945, 0.0))
TRIGONAL = ((1.0, 0.0, 0.0), (-0.5, 0.866, 0.0), (-0.5, -0.866, 0.0))


def add(a: Point, b: Point) -> Point:
    """Add two vectors."""
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def subtract(a: Point, b: Point) -> Point:
    """Subtract a vector from another."""
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def scale(a: Point, factor: float) -> Point:
    """Multiply a vector by a number."""
    return a[0] * factor, a[1] * factor, a[2] * factor


def dot(a: Point, b: Point) -> float:
    """Get the dot product of two vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Point, b: Point) -> Point:
    """Get the cross product of two vectors."""
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def norm(a: Point) -> float:
    """Get the length of a vector."""
    return math.sqrt(dot(a, a))


def normalize(a: Point) -> Point:
    """Scale a vector to unit length, unless it is null."""
    length = norm(a)
    return scale(a, 1.0 / length) if length > EPSILON else a


def set_length(a: Point, length: float = 1.0) -> Point:
    """Give a length to a vector, the order of squares changing the last digits."""
    x, y, z = a
    size = math.sqrt(y * y + z * z + x * x)
    return scale(a, length / size) if size > EPSILON else a


def _normalize_last(a: Point) -> Point:
    """Normalize a vector, adding the square of its last component first."""
    x, y, z = a
    length = math.sqrt(z * z + x * x + y * y)
    return scale(a, 1.0 / length) if length > EPSILON else a


def distance(a: Point, b: Point) -> float:
    """Get the distance between two points."""
    return norm(subtract(a, b))


def angle(a: Point, b: Point, c: Point) -> float:
    """Get the angle at the second of three points, in degrees."""
    u, v = normalize(subtract(a, b)), normalize(subtract(c, b))
    return math.acos(min(max(dot(u, v), -1.0), 1.0)) * 180.0 / PI


def dihedral(a: Point, b: Point, c: Point, d: Point) -> float:
    """Get the unsigned dihedral angle between four points in degrees, NaN if three of them are aligned."""
    first, second = cross(subtract(a, b), subtract(c, b)), cross(subtract(b, c), subtract(d, c))
    size = math.sqrt(dot(first, first) * dot(second, second))
    return arccosine(min(max(dot(first, second) / size, -1.0), 1.0)) * 180.0 / PI if size > 0.0 else math.nan


def jacobi(a: list[list[float]], sweeps: int = 30) -> tuple[list[float], list[list[float]]]:
    """Diagonalize a symmetric 4x4 matrix, sorting eigenvalues in ascending order.

    The order of the rotations matters when eigenvalues are equal, i.e. when the superposition is not unique.
    """
    v = [[float(i == j) for j in range(4)] for i in range(4)]
    d = [a[i][i] for i in range(4)]
    for _ in range(sweeps):
        # Recent versions of Python correct the rounding errors of sum
        off = diagonal = 0.0
        for j in range(4):
            diagonal += abs(d[j])
            for i in range(j):
                off += abs(a[i][j])
        if off == 0.0 or (diagonal > 0.0 and off / diagonal <= 1e-12):
            break
        for j in range(1, 4):
            for i in range(j):
                b = a[i][j]
                if abs(b) == 0.0:
                    continue
                gap = d[j] - d[i]
                if abs(gap) + abs(b) <= abs(gap):
                    t = b / gap
                else:
                    q = 0.5 * gap / b
                    t = 1.0 / (abs(q) + math.sqrt(1.0 + q * q))
                    t = -t if q < 0 else t
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                a[i][j] = 0.0
                for k in range(i):
                    a[k][i], a[k][j] = c * a[k][i] - s * a[k][j], s * a[k][i] + c * a[k][j]
                for k in range(i + 1, j):
                    a[i][k], a[k][j] = c * a[i][k] - s * a[k][j], s * a[i][k] + c * a[k][j]
                for k in range(j + 1, 4):
                    a[i][k], a[j][k] = c * a[i][k] - s * a[j][k], s * a[i][k] + c * a[j][k]
                for k in range(4):
                    v[k][i], v[k][j] = c * v[k][i] - s * v[k][j], s * v[k][i] + c * v[k][j]
                d[i], d[j] = (
                    (d[j] * s - b * (c + c)) * s + d[i] * c * c,
                    (s * d[i] + b * (c + c)) * s + c * d[j] * c,
                )
    for i in range(3):
        lowest = i
        for j in range(i + 1, 4):
            if d[j] - d[lowest] < -1e-7:
                lowest = j
        if lowest != i:
            d[i], d[lowest] = d[lowest], d[i]
            for row in v:
                row[i], row[lowest] = row[lowest], row[i]
    return d, v


def superpose(
    reference: list[Point], moving: list[Point], points: list[Point], weights: list[float] | None = None,
) -> tuple[list[Point], float]:
    """Move points with the transformation superposing a set of points onto a reference.

    :param reference: positions to superpose onto
    :param moving: positions to superpose, matching those of the reference
    :param points: positions to transform
    :param weights: weights of the pairs of positions
    :return: the transformed points and the root-mean-square deviation of the superposition
    """
    if len(reference) == 1:
        shift = subtract(reference[0], moving[0])
        return [add(point, shift) for point in points], 0.0
    weights = weights or [1.0] * len(reference)
    # Centers are weighted by the square roots of the weights
    roots = [math.sqrt(weight) for weight in weights]
    center_r, center_m = _weighted_center(reference, roots), _weighted_center(moving, roots)
    m = [[0.0] * 3 for _ in range(3)]
    for r, p, w in zip(reference, moving, weights, strict=True):
        r, p = subtract(r, center_r), subtract(p, center_m)
        for i in range(3):
            for j in range(3):
                m[i][j] += w * p[i] * r[j]
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = m
    a = [[0.0] * 4 for _ in range(4)]
    a[0][0] = xx + yy + zz
    a[0][1] = zy - yz
    a[1][1] = xx - yy - zz
    a[0][2] = xz - zx
    a[1][2] = xy + yx
    a[2][2] = -(xx - yy + zz)
    a[0][3] = yx - xy
    a[1][3] = zx + xz
    a[2][3] = yz + zy
    a[3][3] = zz - xx - yy
    _, vectors = jacobi(a)
    q0, q1, q2, q3 = (vectors[i][3] for i in range(4))
    rotation = (
        (q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)),
        (2.0 * (q1 * q2 - q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 + q0 * q1)),
        (2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3),
    )

    def transform(point: Point) -> Point:
        shifted = subtract(point, center_m)
        return add((dot(rotation[0], shifted), dot(rotation[1], shifted), dot(rotation[2], shifted)), center_r)

    deviation = 0.0
    for r, p in zip(reference, moving, strict=True):
        r, p = subtract(r, center_r), subtract(p, center_m)
        dx, dy, dz = subtract(r, (dot(rotation[0], p), dot(rotation[1], p), dot(rotation[2], p)))
        # The order of the sums decides between mirror images that fit equally well
        deviation += dx * dx + dy * dy + dz * dz
    return [transform(point) for point in points], math.sqrt(deviation / len(reference))


def _weighted_center(points: list[Point], weights: list[float]) -> Point:
    x = y = z = 0.0
    for point, weight in zip(points, weights, strict=True):
        x += point[0] * weight
        y += point[1] * weight
        z += point[2] * weight
    total = sum(weights)
    return x / total, y / total, z / total


def tetrahedral_code(points: list[Point], center: Point) -> int:
    """Get the stereo code of an atom from the positions of its neighbors, in the order of its bonds."""
    if len(points) not in (3, 4):
        return NO_STEREO
    v = [subtract(point, center) for point in points]
    if len(v) == 3:
        v.append(scale(add(add(v[0], v[1]), v[2]), -1.0))
    normal = cross(subtract(v[0], v[1]), subtract(v[2], v[1]))
    volume = dot(subtract(v[3], v[1]), normal)
    size = dot(normal, normal)
    # The sign counts even if two neighbors are superposed
    if math.sqrt(size) <= EPSILON or volume * volume / size < 1e-5:
        return EITHER
    return FIRST if volume < 0 else SECOND


def can_have_configuration(graph: Graph, bond: int, neighbors: list[list[int]]) -> bool:
    """Tell if a double bond may have a configuration, unlike those of cumulenes and sulfoximines."""
    return graph.order[bond] == 2 and all(
        0 < len(nbrs) < 3 and graph.stereo[atom] == NO_STEREO and graph.order[graph.bond_between(atom, nbrs[0])] == 1
        for atom, nbrs in zip(graph.ends[bond], neighbors, strict=True)
    )


def double_bond_code(first: Point, start: Point, end: Point, second: Point) -> int:
    """Get the stereo code of a double bond from the positions of a neighbor of each end: 2 for cis, 3 for trans."""
    axis = subtract(end, start)
    size = dot(axis, axis)
    if size < EPSILON:
        return EITHER
    value = dot(cross(subtract(first, start), axis), cross(scale(axis, -1.0), subtract(second, end))) / (size * size)
    if abs(value) < 1e-4:
        return EITHER
    return FIRST if value > 0 else SECOND


def linear_bond_code(coords: list[Point], ends: tuple[int, int], neighbors: list[list[int]]) -> int:
    """Get the stereo code of a double bond aligned with some of its neighbors.

    :param coords: coordinates of the atoms
    :param ends: atoms of the double bond
    :param neighbors: other neighbors of each end, the code being relative to the first ones
    """
    angles = [
        [abs(angle(coords[nbr], coords[atom], coords[other])) for nbr in nbrs]
        for atom, other, nbrs in zip(ends, ends[::-1], neighbors, strict=True)
    ]
    is_linear = [any(abs(value - 180.0) < 0.01 for value in values) for values in angles]
    is_widest = [values[0] == max(values) for values in angles]
    if not any(is_linear):
        return EITHER
    if all(is_linear):
        return FIRST if is_widest[0] != is_widest[1] else SECOND
    # The end that is not linear tells the configuration
    bent = is_linear.index(False)
    if len(angles[bent]) == 1:
        return FIRST if angles[bent][0] < 90.0 else SECOND
    return SECOND if is_widest[bent] else FIRST


def drawn_bond_code(coords: list[Point], ends: tuple[int, int], neighbors: list[list[int]]) -> int:
    """Get the stereo code of a double bond from 2D coordinates, see `linear_bond_code` for parameters."""
    start, end = (coords[atom] for atom in ends)
    pairs = (start, end), (start, coords[neighbors[0][0]]), (end, coords[neighbors[1][0]])
    if any(dot(subtract(a, b), subtract(a, b)) < 1e-6 for a, b in pairs):
        return EITHER
    axis = subtract(end, start)
    size = dot(axis, axis)
    value, is_flipped = 1.0, False
    for atom, other, nbrs in zip(ends, ends[::-1], neighbors, strict=True):
        sides = [cross(axis, subtract(coords[nbr], coords[atom]))[2] / size for nbr in nbrs[:2]]
        side = sides[0]
        if len(sides) == 2:
            if side * sides[1] > 0.0:
                # Both on the same side, the one closest to the other end tells the configuration
                first, second = (angle(coords[nbr], coords[atom], coords[other]) for nbr in nbrs[:2])
                use_second = second < first
            else:
                use_second = abs(side) < 1e-4 < abs(sides[1])
            if use_second:
                side, is_flipped = sides[1], not is_flipped
        value *= side
    if abs(value) < 1e-4:
        return linear_bond_code(coords, ends, neighbors)
    code = FIRST if value > 0.0 else SECOND
    return 5 - code if is_flipped else code


def valence_vectors(
    graph: Graph,
    atom: int,
    length: float = 1.5,
    skip_hydrogens: bool = True,
    skip_templates: bool = True,
    bulk: Callable[[int], int] | None = None,
    random: SubtractiveRandom | None = None,
) -> list[Point]:
    """Get ideal positions for the neighbors of an atom that are not placed yet.

    :param graph: molecule
    :param atom: atom to get the positions around
    :param length: length of the bonds
    :param skip_hydrogens: should hydrogens be considered as not placed
    :param skip_templates: should placeholders be considered as not placed
    :param bulk: function ranking the bulk of the neighbors, the bulkiest being placed trans
    :param random: generator of the directions of the fifth and next neighbors, which are left out without it
    """
    placed: list[int] = []
    missing: list[int] = []
    for nbr in graph.neighbors(atom):
        skip = (skip_hydrogens and graph.is_hydrogen(nbr)) or (skip_templates and graph.number[nbr] == TEMPLATE)
        (missing if skip else placed).append(nbr)
    hybrid = graph.hybrid[atom]
    if graph.number[atom] == 7 and graph.degree(atom) < 4:
        heavy = graph.degree(atom) - graph.hydrogens(atom)
        can_be_planar = graph.charge[atom] <= 0 or any(graph.order[bond] != 1 for bond in graph.bonds[atom])
        if heavy < 3 and can_be_planar and any(graph.hybrid[nbr] == SP2 for nbr in graph.neighbors(atom)):
            hybrid = SP2
    if hybrid == SP and len(placed) < 2:
        return _linear_vectors(graph, atom, placed, length)
    if hybrid in (SP, SP2):
        return _trigonal_vectors(graph, atom, placed, missing, length, bulk)
    vectors = _tetrahedral_vectors(graph, atom, placed, length)
    if random is not None:
        for _ in range(graph.degree(atom) - len(placed) - len(vectors)):
            direction = random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5)
            vectors.append(add(graph.coords[atom], set_length(direction)))
    return vectors


def _fit_directions(
    center: Point, targets: list[Point], template: list[Point], directions: list[Point], length: float,
) -> list[Point]:
    """Superpose a template around an atom and transform the remaining directions with it."""
    points = [scale(direction, length) for direction in directions]
    return superpose([center, *targets], [(0.0, 0.0, 0.0), *template], points)[0]


def _tetrahedral_vectors(graph: Graph, atom: int, placed: list[int], length: float) -> list[Point]:
    coords, center = graph.coords, graph.coords[atom]
    if not placed:
        return [add(center, scale(direction, length)) for direction in TETRAHEDRON]
    if len(placed) == 1:
        first = placed[0]
        d1 = distance(center, coords[first])
        targets, template = [coords[first]], [scale(TETRAHEDRON[0], d1)]
        second = second_shell(graph, atom, first)
        if second is not None:
            d2 = distance(coords[first], coords[second])
            targets.append(coords[second])
            template.append((d1 + 0.334 * d2, -0.945 * d2, 0.0))
        vectors = _fit_directions(center, targets, template, list(TETRAHEDRON[1:]), length)
    elif len(placed) == 2:
        targets = [coords[nbr] for nbr in placed]
        template = [scale(TETRAHEDRON[i], distance(center, targets[i])) for i in range(2)]
        vectors = _fit_directions(center, targets, template, list(TETRAHEDRON[2:]), length)
        if graph.stereo[atom] not in (FIRST, SECOND):
            _sort_by_equatorial(graph, atom, vectors)
    elif len(placed) == 3:
        total = (0.0, 0.0, 0.0)
        for nbr in placed:
            total = add(total, set_length(subtract(center, coords[nbr])))
        vectors = [add(center, scale(set_length(total), length))]
    else:
        return []
    if graph.stereo[atom] in (FIRST, SECOND) and len(vectors) > 1:
        # New atoms come last, whatever the order of the bonds
        points = [coords[nbr] for nbr in placed] + vectors
        if tetrahedral_code(points, center) != graph.stereo[atom]:
            vectors[0], vectors[1] = vectors[1], vectors[0]
    return vectors


def second_shell(graph: Graph, atom: int, neighbor: int) -> int | None:
    """Get the first other neighbor of a neighbor of an atom, None if the latter is linear."""
    if graph.hybrid[neighbor] == SP:
        return None
    return next((nbr for nbr in graph.neighbors(neighbor) if nbr != atom), None)


def _sort_by_equatorial(graph: Graph, atom: int, vectors: list[Point]) -> None:
    """Put the most equatorial of two positions first."""
    # Neighbors are chosen by the order of the bonds, whether they are placed or not
    first, second = graph.neighbors(atom)[:2]
    others = graph.neighbors(second)
    if len(others) < 2 or (graph.degree(first) < 2 and graph.degree(atom) < 3):
        return
    third = others[1] if others[0] == atom else others[0]
    if graph.number[third] == TEMPLATE and len(others) > 2:
        third = others[2]
    if third == atom:
        # No dihedral to compare
        return
    coords = graph.coords
    scores = [dihedral(vector, coords[atom], coords[second], coords[third]) for vector in vectors]
    if scores[1] > scores[0]:
        vectors.reverse()


def _trigonal_vectors(
    graph: Graph,
    atom: int,
    placed: list[int],
    missing: list[int],
    length: float,
    bulk: Callable[[int], int] | None = None,
) -> list[Point]:
    coords, center = graph.coords, graph.coords[atom]
    if not placed:
        return [add(center, scale(direction, length)) for direction in TRIGONAL]
    if len(placed) == 1:
        first = placed[0]
        d1 = distance(center, coords[first])
        targets, template = [coords[first]], [(d1, 0.0, 0.0)]
        second = second_shell(graph, atom, first) if 2 <= graph.degree(first) <= 3 else None
        if second is not None:
            d2 = distance(coords[first], coords[second])
            targets.append(coords[second])
            template.append((d1 + 0.5 * d2, 0.866 * d2, 0.0))
        vectors = _fit_directions(center, targets, template, list(TRIGONAL[1:]), length)
        if bulk and second is not None and len(missing) > 1 and bulk(missing[1]) < bulk(missing[0]):
            vectors.reverse()
        return vectors
    if len(placed) == 2:
        if bulk and bulk(placed[1]) < bulk(placed[0]):
            placed = placed[::-1]
        near, far = (subtract(center, coords[nbr]) for nbr in placed)
        total = add(normalize(near), _normalize_last(far))
        return [add(center, scale(_normalize_last(total), length))]
    return []


def _linear_vectors(graph: Graph, atom: int, placed: list[int], length: float) -> list[Point]:
    center = graph.coords[atom]
    if not placed:
        return [add(center, (1.0, 0.0, 0.0))]
    return [add(center, scale(_normalize_last(subtract(center, graph.coords[placed[0]])), length))]
