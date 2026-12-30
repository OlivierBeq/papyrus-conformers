# -*- coding: utf-8 -*-

"""Compiled minimization of the fast mode, in single precision and with fewer steps than `field`.

It must also run without being compiled, with the same roundings, on the functions of `emulation`.
"""

import math

import numpy as np

from papyrus_conformers.field import add_radii, cross_rows, place_active
from papyrus_conformers.space import compiled, leaf
from papyrus_conformers.vector import (
    add_up,
    fill_wide,
    gather,
    is_null,
    largest,
    load,
    scatter,
    scatter_add,
    smallest,
    square_root,
    store,
    unpack,
    where_less,
)

# Number of steps remembered to estimate the curvature
STEPS = 4
LONGEST_STEP = 0.3
FIRST_STEP = 1e-3
# Displacements are larger than those of the default mode, for planar rings to leave their plane sooner
SHAKE = 10.0
TOLERANCE = 0.03
# Stiffness of atoms without any term, and usual one
LOWEST_STIFFNESS = 20.0
STIFFNESS = 200.0


@leaf
def angle_of(cosine):
    """Get angles from their cosines, and their sines."""
    zero, one = fill_wide(0.0), fill_wide(1.0)
    size = where_less(cosine, zero, zero - cosine, cosine)
    # Abramowitz and Stegun, 4.4.46, faster than the library of Intel
    value = fill_wide(-0.0012624911)
    for term in (
        0.0066700901, -0.0170881256, 0.0308918810, -0.0501743046, 0.0889789874, -0.2145988016, 1.5707963050,
    ):
        value = value * size + fill_wide(term)
    root = square_root(one - size)
    angle = root * value
    return where_less(cosine, zero, fill_wide(math.pi) - angle, angle), root * square_root(one + size)

@leaf
def bond_energy(x, forces, atoms, terms, count):
    """Add the forces of the bond terms and get their energy."""
    energy, tiny = fill_wide(0.0), fill_wide(1e-6)
    for t in range(0, count, 8):
        ax, ay, az = gather(x, atoms, 2 * t, 2)
        bx, by, bz = gather(x, atoms, 2 * t + 1, 2)
        dx, dy, dz = ax - bx, ay - by, az - bz
        r = largest(square_root(dx * dx + dy * dy + dz * dz), tiny)
        delta = r - load(terms, 2 * t)
        term = load(terms, 2 * t + 8) * delta
        energy = energy + term * delta
        f = (term + term) / r
        fx, fy, fz, zero = f * dx, f * dy, f * dz, fill_wide(0.0)
        scatter_add(forces, atoms, 2 * t, 2, zero - fx, zero - fy, zero - fz)
        scatter_add(forces, atoms, 2 * t + 1, 2, fx, fy, fz)
    return add_up(energy)


@leaf
def angle_energy(x, forces, atoms, terms, count):
    """Add the forces of the angle terms and get their energy."""
    energy, zero, one, tiny = fill_wide(0.0), fill_wide(0.0), fill_wide(1.0), fill_wide(1e-4)
    for t in range(0, count, 8):
        cx, cy, cz = gather(x, atoms, 3 * t + 1, 3)
        ax, ay, az = gather(x, atoms, 3 * t, 3)
        bx, by, bz = gather(x, atoms, 3 * t + 2, 3)
        ux, uy, uz, vx, vy, vz = ax - cx, ay - cy, az - cz, bx - cx, by - cy, bz - cz
        iu = one / largest(square_root(ux * ux + uy * uy + uz * uz), tiny)
        iv = one / largest(square_root(vx * vx + vy * vy + vz * vz), tiny)
        ux, uy, uz, vx, vy, vz = ux * iu, uy * iu, uz * iu, vx * iv, vy * iv, vz * iv
        c = smallest(largest(ux * vx + uy * vy + uz * vz, zero - one), one)
        angle, s = angle_of(c)
        delta = angle - load(terms, 2 * t)
        term = load(terms, 2 * t + 8) * delta
        energy = energy + term * delta
        g = (term + term) / largest(s, tiny)
        gu, gv = g * iu, g * iv
        fx, fy, fz = (vx - c * ux) * gu, (vy - c * uy) * gu, (vz - c * uz) * gu
        hx, hy, hz = (ux - c * vx) * gv, (uy - c * vy) * gv, (uz - c * vz) * gv
        scatter_add(forces, atoms, 3 * t, 3, fx, fy, fz)
        scatter_add(forces, atoms, 3 * t + 2, 3, hx, hy, hz)
        scatter_add(forces, atoms, 3 * t + 1, 3, zero - fx - hx, zero - fy - hy, zero - fz - hz)
    return add_up(energy)


@leaf
def torsion_energy(x, forces, atoms, terms, count):
    """Add the forces of the torsion and improper terms, with a period of zero, and get their energy."""
    energy, zero, one, tiny = fill_wide(0.0), fill_wide(0.0), fill_wide(1.0), fill_wide(1e-4)
    half, two, three, four, twelve = fill_wide(0.5), fill_wide(2.0), fill_wide(3.0), fill_wide(4.0), fill_wide(12.0)
    limit = fill_wide(2.5)
    for t in range(0, count, 8):
        jx, jy, jz = gather(x, atoms, 4 * t + 1, 4)
        kx, ky, kz = gather(x, atoms, 4 * t + 2, 4)
        ax, ay, az = gather(x, atoms, 4 * t, 4)
        cx, cy, cz = gather(x, atoms, 4 * t + 3, 4)
        ax, ay, az, bx, by, bz = ax - jx, ay - jy, az - jz, jx - kx, jy - ky, jz - kz
        cx, cy, cz = cx - kx, cy - ky, cz - kz
        ux, uy, uz = cross_rows(ax, ay, az, bx, by, bz)
        wx, wy, wz = cross_rows(cx, cy, cz, bx, by, bz)
        iu = one / largest(square_root(ux * ux + uy * uy + uz * uz), tiny)
        iw = one / largest(square_root(wx * wx + wy * wy + wz * wz), tiny)
        ux, uy, uz, wx, wy, wz = ux * iu, uy * iu, uz * iu, wx * iw, wy * iw, wz * iw
        c = smallest(largest(ux * wx + uy * wy + uz * wz, zero - one), one)
        w, v, period = load(terms, 3 * t), load(terms, 3 * t + 8), load(terms, 3 * t + 16)
        e = where_less(period, limit, (two * c * c - one) * w, (c * c * four - three) * c * w) + v
        d = where_less(period, limit, four * c * w, (c * c * twelve - three) * w)
        # Improper terms, few of the blocks having any
        if not is_null(where_less(period, half, one, zero)):
            phi, s = angle_of(c)
            bent = v * phi
            e = where_less(period, half, bent * half * phi, e)
            d = where_less(period, half, zero - bent / largest(s, tiny), d)
        energy = energy + e
        du, dw = d * iu, d * iw
        px, py, pz = (wx - c * ux) * du, (wy - c * uy) * du, (wz - c * uz) * du
        qx, qy, qz = (ux - c * wx) * dw, (uy - c * wy) * dw, (uz - c * wz) * dw
        fx, fy, fz = cross_rows(px, py, pz, bx, by, bz)
        hx, hy, hz = cross_rows(qx, qy, qz, bx, by, bz)
        mx, my, mz = cross_rows(px, py, pz, ax, ay, az)
        nx, ny, nz = cross_rows(qx, qy, qz, cx, cy, cz)
        gx, gy, gz = mx + nx, my + ny, mz + nz
        scatter_add(forces, atoms, 4 * t, 4, fx, fy, fz)
        scatter_add(forces, atoms, 4 * t + 1, 4, zero - fx - gx, zero - fy - gy, zero - fz - gz)
        scatter_add(forces, atoms, 4 * t + 2, 4, gx - hx, gy - hy, gz - hz)
        scatter_add(forces, atoms, 4 * t + 3, 4, hx, hy, hz)
    return add_up(energy)


@leaf
def nonbonded_energy(columns, forces, count, width, sums):
    """Add the forces between non-bonded atoms and get their energy, see `field.nonbonded_energy`."""
    energy, zero, one, far = fill_wide(0.0), fill_wide(0.0), fill_wide(1.0), fill_wide(49.0)
    tenth, fifth, six, tiny = fill_wide(0.1), fill_wide(0.2), fill_wide(6.0), fill_wide(1e-9)
    y, z = width, 2 * width
    for i in range(count - 1):
        xi, yi, zi = fill_wide(columns[i]), fill_wide(columns[y + i]), fill_wide(columns[z + i])
        ax = ay = az = zero
        for j in range((i + 1) // 8 * 8, width, 8):
            dx, dy, dz = xi - load(columns, j), yi - load(columns, y + j), zi - load(columns, z + j)
            r2 = dx * dx + dy * dy + dz * dz
            s = where_less(far, r2, zero, load(sums, i * width + j))
            if is_null(s):
                continue
            inverse = one / largest(r2, one)
            s2 = s * s * inverse
            x6 = s2 * s2 * s2
            x12, x6 = x6 * tenth * x6, x6 * fifth
            energy = energy + (x12 - x6)
            f = (x12 + x12 - x6) * six * inverse
            # The force is constant below 1 angstrom, to prevent overflows
            if not is_null(where_less(r2, one, s, zero)):
                r = largest(square_root(r2), tiny)
                energy = energy + where_less(r, one, f * (one - r), zero)
                f = f / smallest(r, one)
            fx, fy, fz = f * dx, f * dy, f * dz
            ax, ay, az = ax + fx, ay + fy, az + fz
            store(forces, j, load(forces, j) - fx)
            store(forces, y + j, load(forces, y + j) - fy)
            store(forces, z + j, load(forces, z + j) - fz)
        forces[i] += add_up(ax)
        forces[y + i] += add_up(ay)
        forces[z + i] += add_up(az)
    return add_up(energy)


@leaf
def total_energy(rows, row_forces, columns, forces, every, count, field):
    """Compute the energy and the forces of atoms, given by columns."""
    bonds, bond_terms, angles, angle_terms, torsions, torsion_terms, counts, sums = field
    width, zero = len(columns) // 3, fill_wide(0.0)
    for i in range(0, width, 8):
        scatter(rows, every, i, 1, load(columns, i), load(columns, width + i), load(columns, 2 * width + i))
    for i in range(0, len(row_forces), 8):
        store(row_forces, i, zero)
    energy = bond_energy(rows, row_forces, bonds, bond_terms, counts[0])
    energy += angle_energy(rows, row_forces, angles, angle_terms, counts[1])
    energy += torsion_energy(rows, row_forces, torsions, torsion_terms, counts[2])
    for i in range(0, width, 8):
        fx, fy, fz = gather(row_forces, every, i, 1)
        store(forces, i, fx)
        store(forces, width + i, fy)
        store(forces, 2 * width + i, fz)
    return np.float64(energy + nonbonded_energy(columns, forces, count, width, sums))


@leaf
def dot(a, i, b, j, size):
    """Get the scalar product of parts of two arrays."""
    total = fill_wide(0.0)
    for k in range(0, size, 8):
        total = total + load(a, i + k) * load(b, j + k)
    return add_up(total)


@leaf
def add_scaled(a, factor, b, j, size):
    """Add to an array a part of another one times a number."""
    factors = fill_wide(factor)
    for k in range(0, size, 8):
        store(a, k, load(a, k) + factors * load(b, j + k))


@leaf
def set_direction(direction, forces, steps, changes, inverses, weights, stored, scale, softness):
    """Set the direction to move atoms along, from their forces, softness and the last steps (L-BFGS)."""
    size, kept = len(forces), min(stored, STEPS)
    for k in range(0, size, 8):
        store(direction, k, load(forces, k))
    for i in range(stored - 1, stored - 1 - kept, -1):
        k = i % STEPS
        weights[k] = dot(steps, k * size, direction, 0, size) * inverses[k]
        add_scaled(direction, -weights[k], changes, k * size, size)
    scales = fill_wide(scale)
    for k in range(0, size, 8):
        store(direction, k, load(direction, k) * scales * load(softness, k))
    for i in range(stored - kept, stored):
        k = i % STEPS
        factor = weights[k] - dot(changes, k * size, direction, 0, size) * inverses[k]
        add_scaled(direction, factor, steps, k * size, size)


@compiled
def get_softness(field, atoms, count, width):
    """Get how easily each coordinate changes, from the bonds and angles of its atom."""
    bonds, bond_terms, angles, angle_terms, _, _, counts, _ = field
    stiffness, softness = np.full(width + atoms + 1, LOWEST_STIFFNESS), np.zeros(3 * width, np.float32)
    for t in range(counts[0]):
        for i in range(2):
            stiffness[bonds[2 * t + i] // 4] += 2.0 * bond_terms[t // 8 * 16 + 8 + t % 8]
    for t in range(counts[1]):
        for i in range(3):
            stiffness[angles[3 * t + i] // 4] += angle_terms[t // 8 * 16 + 8 + t % 8]
    for i in range(count):
        for axis in range(3):
            softness[axis * width + i] = STIFFNESS / stiffness[i]
    return softness


@leaf
def norm_of(changes, at, softness, size):
    """Get the squared norm of changes of the forces, weighted by the softness."""
    total = fill_wide(0.0)
    for k in range(0, size, 8):
        value = load(changes, at + k)
        total = total + value * value * load(softness, k)
    return add_up(total)


@leaf
def longest(direction, width):
    """Get the longest displacement of an atom."""
    result = fill_wide(0.0)
    for k in range(0, width, 8):
        x, y, z = load(direction, k), load(direction, width + k), load(direction, 2 * width + k)
        result = largest(result, x * x + y * y + z * z)
    a, b, c, d, e, f, g, h = unpack(result)
    return math.sqrt(np.float64(max(a, b, c, d, e, f, g, h)))


@compiled
def list_atoms(atoms, count, order):
    """Get the first number of the atoms of terms, repeating the last term to complete a block of 8."""
    size, blocks = atoms.shape[1], (count + 7) // 8 * 8
    result = np.empty(blocks * size, np.int64)
    for t in range(blocks):
        for i in range(size):
            result[t * size + i] = order[atoms[min(t, count - 1), i]]
    return result


@compiled
def list_terms(terms, count):
    """Get the parameters of terms by blocks of 8, null for those added."""
    size, blocks = terms.shape[1], (count + 7) // 8 * 8
    result = np.zeros(blocks * size, np.float32)
    for t in range(count):
        for i in range(size):
            result[t // 8 * 8 * size + 8 * i + t % 8] = terms[t, i]
    return result


@compiled
def make_field(graph, active, flags, terms):
    """Get the terms as used by the kernels."""
    pairs, lengths, angles, references, torsions, constants, counts = terms
    count = len(active)
    width = (count + 7) // 8 * 8
    order, sums = place_active(active, graph[0][0], width), np.zeros(count * width, np.float32)
    add_radii(graph, active, flags, sums, width)
    return (
        list_atoms(pairs, counts[0], order), list_terms(lengths, counts[0]), list_atoms(angles, counts[1], order),
        list_terms(references, counts[1]), list_atoms(torsions, counts[2], order), list_terms(constants, counts[2]),
        counts, sums,
    )


@compiled
def settle(x, active, field, max_steps, jitter):
    """Slightly move atoms then minimize their energy in place, and get the number of times it was calculated."""
    count, atoms = len(active), len(x)
    if max_steps <= 0 or count == 0:
        return 0
    width = (count + 7) // 8 * 8
    size, order, every = 3 * width, place_active(active, atoms, width), 4 * np.arange(width)
    rows = np.zeros(4 * (width + (atoms - count + 1) // 2 * 2), np.float32)
    row_forces, columns, forces = np.empty_like(rows), np.zeros(size, np.float32), np.empty(size, np.float32)
    for atom in range(atoms):
        for axis in range(3):
            rows[order[atom] + axis] = x[atom, axis]
    for i in range(count):
        for axis in range(3):
            columns[axis * width + i] = x[active[i], axis] + SHAKE * jitter[3 * i + axis]
    old, old_forces, direction = np.empty(size, np.float32), np.empty(size, np.float32), np.empty(size, np.float32)
    steps, changes = np.empty(STEPS * size, np.float32), np.empty(STEPS * size, np.float32)
    inverses, weights = np.empty(STEPS, np.float32), np.empty(STEPS, np.float32)
    softness = get_softness(field, atoms, count, width)
    energy = total_energy(rows, row_forces, columns, forces, every, count, field)
    calls, stored, scale, is_near = 1, 0, np.float32(FIRST_STEP), False
    while calls < max_steps:
        set_direction(direction, forces, steps, changes, inverses, weights, stored, scale, softness)
        slope = np.float64(dot(direction, 0, forces, 0, size))
        if not slope > 0.0:
            if stored == 0:
                break
            stored, scale = 0, np.float32(FIRST_STEP)
            continue
        old[:], old_forces[:], previous = columns, forces, energy
        step = min(1.0, LONGEST_STEP / np.float64(longest(direction, width)))
        is_lower = False
        for _ in range(8):
            columns[:] = old
            add_scaled(columns, np.float32(step), direction, 0, size)
            energy = total_energy(rows, row_forces, columns, forces, every, count, field)
            calls += 1
            if energy <= previous - 1e-4 * step * slope:
                is_lower = True
                break
            # Minimum of the parabola through both energies
            lowest = slope * step * step / (2.0 * (energy - previous + slope * step))
            step = max(0.1 * step, min(0.5 * step, lowest)) if math.isfinite(lowest) else 0.1 * step
        if not is_lower:
            columns[:], forces[:], energy = old, old_forces, previous
            if stored == 0:
                break
            stored, scale = 0, np.float32(FIRST_STEP)
            continue
        at = stored % STEPS
        steps[at * size:(at + 1) * size] = columns - old
        changes[at * size:(at + 1) * size] = old_forces - forces
        product = np.float64(dot(steps, at * size, changes, at * size, size))
        norm = np.float64(norm_of(changes, at * size, softness, size))
        if product > 1e-6 * norm:
            inverses[at], scale = 1.0 / product, np.float32(product / norm)
            stored += 1
        if previous - energy < TOLERANCE:
            if is_near:
                break
            is_near = True
        else:
            is_near = False
    for i in range(count):
        for axis in range(3):
            x[active[i], axis] = columns[axis * width + i]
    return calls
