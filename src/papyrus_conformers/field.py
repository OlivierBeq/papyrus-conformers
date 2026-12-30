# -*- coding: utf-8 -*-

"""Compiled energy, forces and minimization on vectors, summing terms in the same order as `kernels`."""

import math

import numpy as np

from papyrus_conformers.graph import SP, SP2, SP3
from papyrus_conformers.kernels import PI, TWO_PI
from papyrus_conformers.space import (
    AROMATIC,
    COVALENT,
    DEGREE,
    END,
    HYBRID,
    NUMBER,
    ORDER,
    START,
    STEREO,
    VDW,
    bond_between,
    compiled,
    count_orders,
    explicit_hydrogens,
    hydrogens,
    is_hydrogen,
    leaf,
    neighbor,
    other,
)
from papyrus_conformers.trigonometry import arccosine, sine
from papyrus_conformers.vector import (
    fill,
    is_null,
    largest,
    load,
    pack,
    smallest,
    square_root,
    store,
    transpose,
    unpack,
    where_less,
)


@leaf
def cross_rows(ax, ay, az, bx, by, bz):
    """Get cross products."""
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


@leaf
def push(forces, atom, value):
    """Add to the force on an atom."""
    store(forces, atom, load(forces, atom) + value)


@leaf
def pull(forces, atom, value):
    """Subtract from the force on an atom."""
    store(forces, atom, load(forces, atom) - value)


@leaf
def bond_energy(x, forces, atoms, terms, count):
    """Add the forces of the bond terms and get their energy.

    Positions and forces are rows of 4 numbers, the last one being unused, and atoms are given by their first number.
    """
    energy = 0.0
    for t in range(count):
        i, j, r0, k = atoms[2 * t], atoms[2 * t + 1], terms[2 * t], terms[2 * t + 1]
        d = load(x, i) - load(x, j)
        xx, yy, zz, _ = unpack(d * d)
        r = math.sqrt(xx + yy + zz)
        delta = r - r0
        energy += k * delta * delta
        force = fill(2.0 * k * delta / r if r > 0.0 else 0.0) * d
        pull(forces, i, force)
        push(forces, j, force)
    return energy


@leaf
def angle_energy(x, forces, atoms, terms, count):
    """Add the forces of the angle terms and get their energy, terms coming by blocks of 4."""
    energy, zero, one, minus, two, tiny = 0.0, fill(0.0), fill(1.0), fill(-1.0), fill(2.0), fill(1e-9)
    for t in range(0, count, 4):
        a = 3 * t
        i0, j0, k0, i1, j1, k1 = atoms[a], atoms[a + 1], atoms[a + 2], atoms[a + 3], atoms[a + 4], atoms[a + 5]
        i2, j2, k2, i3, j3, k3 = atoms[a + 6], atoms[a + 7], atoms[a + 8], atoms[a + 9], atoms[a + 10], atoms[a + 11]
        c0, c1, c2, c3 = load(x, j0), load(x, j1), load(x, j2), load(x, j3)
        ux, uy, uz, _ = transpose(load(x, i0) - c0, load(x, i1) - c1, load(x, i2) - c2, load(x, i3) - c3)
        vx, vy, vz, _ = transpose(load(x, k0) - c0, load(x, k1) - c1, load(x, k2) - c2, load(x, k3) - c3)
        lu, lv = square_root(ux * ux + uy * uy + uz * uz), square_root(vx * vx + vy * vy + vz * vz)
        size = lu * lv
        c = smallest(largest((ux * vx + uy * vy + uz * vz) / size, minus), one)
        s0, s1, s2, s3 = unpack(c)
        a0, a1, a2, a3 = arccosine(s0), arccosine(s1), arccosine(s2), arccosine(s3)
        s = pack(sine(a0), sine(a1), sine(a2), sine(a3))
        delta = pack(a0, a1, a2, a3) - load(terms, 2 * t)
        term = load(terms, 2 * t + 4) * delta
        g = where_less(tiny, s, two * term / s, zero)
        cg, along = c * g, g / size
        b, d = cg / (lv * lv), cg / (lu * lu)
        fx, fy, fz = along * vx - d * ux, along * vy - d * uy, along * vz - d * uz
        hx, hy, hz = along * ux - b * vx, along * uy - b * vy, along * uz - b * vz
        f0, f1, f2, f3 = transpose(fx, fy, fz, zero)
        h0, h1, h2, h3 = transpose(hx, hy, hz, zero)
        g0, g1, g2, g3 = transpose(fx + hx, fy + hy, fz + hz, zero)
        e0, e1, e2, e3 = unpack(term * delta)
        l0, l1, l2, l3 = unpack(size)
        left = count - t
        if l0 != 0.0:
            energy += e0
            push(forces, i0, f0)
            push(forces, k0, h0)
            pull(forces, j0, g0)
        if left > 1 and l1 != 0.0:
            energy += e1
            push(forces, i1, f1)
            push(forces, k1, h1)
            pull(forces, j1, g1)
        if left > 2 and l2 != 0.0:
            energy += e2
            push(forces, i2, f2)
            push(forces, k2, h2)
            pull(forces, j2, g2)
        if left > 3 and l3 != 0.0:
            energy += e3
            push(forces, i3, f3)
            push(forces, k3, h3)
            pull(forces, j3, g3)
    return energy


@leaf
def improper(cosine, s, k):
    """Get the energy of an improper term and its derivative."""
    phi = arccosine(cosine)
    if s < 1e-6:
        s = phi = 1e-6
    if phi > PI:
        phi -= TWO_PI
    return k * phi * 0.5 * phi, -(k * phi) / s


@leaf
def torsion_energy(x, forces, atoms, terms, count):
    """Add the forces of the torsion and improper terms, with a period of zero, and get their energy."""
    energy, zero, one, minus, two, three = 0.0, fill(0.0), fill(1.0), fill(-1.0), fill(2.0), fill(3.0)
    four, twelve, tiny, limit = fill(4.0), fill(12.0), fill(1e-9), fill(2.5)
    for t in range(0, count, 4):
        a = 4 * t
        i0, j0, k0, l0, i1, j1, k1, l1 = (
            atoms[a], atoms[a + 1], atoms[a + 2], atoms[a + 3], atoms[a + 4], atoms[a + 5], atoms[a + 6], atoms[a + 7],
        )
        a += 8
        i2, j2, k2, l2, i3, j3, k3, l3 = (
            atoms[a], atoms[a + 1], atoms[a + 2], atoms[a + 3], atoms[a + 4], atoms[a + 5], atoms[a + 6], atoms[a + 7],
        )
        c0, c1, c2, c3 = load(x, j0), load(x, j1), load(x, j2), load(x, j3)
        d0, d1, d2, d3 = load(x, k0), load(x, k1), load(x, k2), load(x, k3)
        ax, ay, az, _ = transpose(load(x, i0) - c0, load(x, i1) - c1, load(x, i2) - c2, load(x, i3) - c3)
        bx, by, bz, _ = transpose(c0 - d0, c1 - d1, c2 - d2, c3 - d3)
        cx, cy, cz, _ = transpose(load(x, l0) - d0, load(x, l1) - d1, load(x, l2) - d2, load(x, l3) - d3)
        ux, uy, uz = cross_rows(ax, ay, az, bx, by, bz)
        wx, wy, wz = cross_rows(cx, cy, cz, bx, by, bz)
        iu = one / largest(square_root(ux * ux + uy * uy + uz * uz), tiny)
        iw = one / largest(square_root(wx * wx + wy * wy + wz * wz), tiny)
        ux, uy, uz, wx, wy, wz = ux * iu, uy * iu, uz * iu, wx * iw, wy * iw, wz * iw
        c = smallest(largest(ux * wx + uy * wy + uz * wz, minus), one)
        w, v, period = load(terms, 3 * t), load(terms, 3 * t + 4), load(terms, 3 * t + 8)
        e = where_less(period, limit, (two * c * c - one) * w, (c * c * four - three) * c * w) + v
        d = where_less(period, limit, four * c * w, (c * c * twelve - three) * w)
        e0, e1, e2, e3 = unpack(e)
        p0, p1, p2, p3 = unpack(period)
        if p0 == 0.0 or p1 == 0.0 or p2 == 0.0 or p3 == 0.0:
            nx, ny, nz = cross_rows(ux, uy, uz, wx, wy, wz)
            s0, s1, s2, s3 = unpack(square_root(nx * nx + ny * ny + nz * nz))
            c0_, c1_, c2_, c3_ = unpack(c)
            v0, v1, v2, v3 = unpack(v)
            g0, g1, g2, g3 = unpack(d)
            if p0 == 0.0:
                e0, g0 = improper(c0_, s0, v0)
            if p1 == 0.0:
                e1, g1 = improper(c1_, s1, v1)
            if p2 == 0.0:
                e2, g2 = improper(c2_, s2, v2)
            if p3 == 0.0:
                e3, g3 = improper(c3_, s3, v3)
            d = pack(g0, g1, g2, g3)
        du, dw = d * iu, d * iw
        px, py, pz = (wx - c * ux) * du, (wy - c * uy) * du, (wz - c * uz) * du
        qx, qy, qz = (ux - c * wx) * dw, (uy - c * wy) * dw, (uz - c * wz) * dw
        f1x, f1y, f1z = cross_rows(px, py, pz, bx, by, bz)
        f2x, f2y, f2z = cross_rows(qx, qy, qz, bx, by, bz)
        f3x, f3y, f3z = cross_rows(px, py, pz, ax, ay, az)
        f4x, f4y, f4z = cross_rows(qx, qy, qz, cx, cy, cz)
        gx, gy, gz = f3x + f4x, f3y + f4y, f3z + f4z
        a0, a1, a2, a3 = transpose(f1x, f1y, f1z, zero)
        b0, b1, b2, b3 = transpose(f1x + gx, f1y + gy, f1z + gz, zero)
        h0, h1, h2, h3 = transpose(f2x - gx, f2y - gy, f2z - gz, zero)
        o0, o1, o2, o3 = transpose(f2x, f2y, f2z, zero)
        left = count - t
        energy += e0
        push(forces, i0, a0)
        pull(forces, j0, b0)
        pull(forces, k0, h0)
        push(forces, l0, o0)
        if left > 1:
            energy += e1
            push(forces, i1, a1)
            pull(forces, j1, b1)
            pull(forces, k1, h1)
            push(forces, l1, o1)
        if left > 2:
            energy += e2
            push(forces, i2, a2)
            pull(forces, j2, b2)
            pull(forces, k2, h2)
            push(forces, l2, o2)
        if left > 3:
            energy += e3
            push(forces, i3, a3)
            pull(forces, j3, b3)
            pull(forces, k3, h3)
            push(forces, l3, o3)
    return energy


@leaf
def nonbonded_energy(columns, forces, count, width, sums):
    """Add the forces between non-bonded atoms and get their energy.

    :param columns: x, then y, then z of the atoms
    :param forces: forces in the same order
    :param count: number of atoms
    :param width: length of the columns, a multiple of 4
    :param sums: for each pair of atoms, the sum of their radii, 0 to leave it out
    """
    energy, zero, one, far = 0.0, fill(0.0), fill(1.0), fill(49.0)
    tenth, fifth, six, twelve = fill(0.1), fill(0.2), fill(6.0), fill(12.0)
    y, z = width, 2 * width
    for i in range(count - 1):
        xi, yi, zi = fill(columns[i]), fill(columns[y + i]), fill(columns[z + i])
        total = pack(forces[i], forces[y + i], forces[z + i], energy)
        for j in range((i + 1) // 4 * 4, width, 4):
            dx, dy, dz = xi - load(columns, j), yi - load(columns, y + j), zi - load(columns, z + j)
            r2 = dx * dx + dy * dy + dz * dz
            s = where_less(zero, r2, where_less(far, r2, zero, load(sums, i * width + j)), zero)
            if is_null(s):
                continue
            inverse = one / square_root(where_less(zero, r2, r2, one))
            s = s * inverse
            x6 = s * s * s * s * s * s
            x12 = x6 * tenth * x6
            f = (x12 * twelve - x6 * fifth * six) * (inverse * inverse)
            fx, fy, fz = f * dx, f * dy, f * dz
            store(forces, j, load(forces, j) - fx)
            store(forces, y + j, load(forces, y + j) - fy)
            store(forces, z + j, load(forces, z + j) - fz)
            f0, f1, f2, f3 = transpose(fx, fy, fz, x12 - x6 * fifth)
            total = total + f0 + f1 + f2 + f3
        forces[i], forces[y + i], forces[z + i], energy = unpack(total)
    return energy


@compiled
def total_energy(rows, row_forces, columns, column_forces, count, width, field):
    """Compute the energy and the forces."""
    bonds, bond_terms, angles, angle_terms, torsions, torsion_terms, counts, sums = field
    row_forces[:] = 0.0
    bond = bond_energy(rows, row_forces, bonds, bond_terms, counts[0])
    angle = angle_energy(rows, row_forces, angles, angle_terms, counts[1])
    torsion = torsion_energy(rows, row_forces, torsions, torsion_terms, counts[2])
    for i in range(0, width, 4):
        a, b, c, _ = transpose(
            load(row_forces, 4 * i), load(row_forces, 4 * i + 4), load(row_forces, 4 * i + 8),
            load(row_forces, 4 * i + 12),
        )
        store(column_forces, i, a)
        store(column_forces, width + i, b)
        store(column_forces, 2 * width + i, c)
    return nonbonded_energy(columns, column_forces, count, width, sums) + bond + angle + torsion


@leaf
def move(rows, columns, forces, width, step):
    """Move atoms along their forces, by 0.4 at most."""
    y, z = width, 2 * width
    limit, longest, zero, factor = fill(0.4 * 0.4), fill(0.4), fill(0.0), fill(step)
    for i in range(0, width, 4):
        dx, dy, dz = load(forces, i) * factor, load(forces, y + i) * factor, load(forces, z + i) * factor
        size = dx * dx + dy * dy + dz * dz
        scale = longest / square_root(size)
        a = load(columns, i) + where_less(limit, size, dx * scale, dx)
        b = load(columns, y + i) + where_less(limit, size, dy * scale, dy)
        c = load(columns, z + i) + where_less(limit, size, dz * scale, dz)
        store(columns, i, a)
        store(columns, y + i, b)
        store(columns, z + i, c)
        r0, r1, r2, r3 = transpose(a, b, c, zero)
        store(rows, 4 * i, r0)
        store(rows, 4 * i + 4, r1)
        store(rows, 4 * i + 8, r2)
        store(rows, 4 * i + 12, r3)


@compiled
def descend(x, active, field, max_iterations, tolerance):
    """Minimize the energy in place by steepest descent, and get the number of iterations."""
    if max_iterations <= 0:
        return 0
    count = len(active)
    width = (count + 3) // 4 * 4
    order = place_active(active, len(x), width)
    rows, row_forces = np.zeros(4 * (width + len(x) - count)), np.empty(4 * (width + len(x) - count))
    columns, forces = np.zeros(3 * width), np.empty(3 * width)
    for atom in range(len(x)):
        for axis in range(3):
            rows[order[atom] + axis] = x[atom, axis]
            if order[atom] < 4 * count:
                columns[axis * width + order[atom] // 4] = x[atom, axis]
    step, iteration, near = 1e-6, 0, False
    energy = total_energy(rows, row_forces, columns, forces, count, width, field)
    while True:
        previous = energy
        move(rows, columns, forces, width, step)
        iteration += 1
        if iteration >= max_iterations:
            break
        energy = total_energy(rows, row_forces, columns, forces, count, width, field)
        if energy < previous:
            if near and iteration > 5 and abs(energy - previous) <= tolerance:
                break
            step *= 1.2
        else:
            if step <= 1e-6 and near:
                break
            if abs(energy - previous) <= tolerance * 100.0:
                near = True
            step *= 0.5
    for i in range(count):
        for axis in range(3):
            x[active[i], axis] = rows[4 * i + axis]
    return iteration


@compiled
def place_active(active, atoms, width):
    """Get the first number of each atom in the rows, active atoms coming first."""
    order, last = np.full(atoms, -1), width
    for i in range(len(active)):
        order[active[i]] = 4 * i
    for atom in range(atoms):
        if order[atom] < 0:
            order[atom] = 4 * last
            last += 1
    return order


@leaf
def hybrid_scale(hybrid):
    """Get the scale of the radii of an atom."""
    return 1.0 if hybrid == SP3 else 0.95 if hybrid == SP2 else 0.9


@leaf
def nonbonded_radius(graph, atom):
    """Get the van der Waals radius of an atom in the force field."""
    number, scale = graph[1][atom, NUMBER], hybrid_scale(graph[1][atom, HYBRID])
    if number == 6:
        return scale * 1.9 + 0.08 * hydrogens(graph, atom)
    if number in (7, 8, 16):
        return scale * (1.6 if number == 7 else 1.5 if number == 8 else 1.85)
    if number in (1, 9, 15, 17, 35):
        return 1.1 if number == 1 else 1.6 if number == 9 else 1.9 if number == 15 else 1.8 if number == 17 else 2.0
    return VDW[number]


@leaf
def is_skipped(graph, atom):
    """Tell if an atom is a hydrogen left out of the force field."""
    atoms = graph[1]
    if not is_hydrogen(atoms, atom) or atoms[atom, DEGREE] != 1:
        return False
    nbr = neighbor(graph, atom, 0)
    return atoms[nbr, NUMBER] == 6 and atoms[nbr, STEREO] == 0


@leaf
def is_amide_nitrogen(graph, atom):
    """Tell if an atom is a nitrogen bonded to a carbonyl whose carbon has a single terminal oxygen."""
    _, atoms, links, bonds, _ = graph
    if atoms[atom, NUMBER] != 7:
        return False
    for i in range(atoms[atom, DEGREE]):
        carbon = neighbor(graph, atom, i)
        if atoms[carbon, NUMBER] != 6:
            continue
        terminal, has_double = 0, False
        for j in range(atoms[carbon, DEGREE]):
            bond = links[carbon, j]
            nbr = other(bonds, bond, carbon)
            if atoms[nbr, NUMBER] == 8:
                has_double |= bonds[bond, ORDER] == 2
                terminal += atoms[nbr, DEGREE] - explicit_hydrogens(graph, nbr) == 1
        if terminal == 1 and has_double:
            return True
    return False


@leaf
def reference_angle(graph, center, hybrid, first, second):
    """Get the reference angle, in degrees, and the constant of an angle term."""
    _, atoms, _, _, _ = graph
    if hybrid == SP3:
        angle, last = 109.5, atoms[first, DEGREE]
        for i in range(last):
            if neighbor(graph, first, i) == second:
                angle, last = 80.0, i
                break
        for i in range(last):
            nbr = neighbor(graph, first, i)
            if nbr != center:
                for j in range(atoms[second, DEGREE]):
                    if neighbor(graph, second, j) == nbr:
                        return 100.0, 60.0
        return angle, 60.0
    if hybrid == SP2:
        is_linear = atoms[first, HYBRID] == SP2 and atoms[second, HYBRID] == SP2 and atoms[center, DEGREE] == 2
        return 180.0 if is_linear and count_orders(graph, center, 2) == 2 else 120.0, 70.0
    return (180.0, 80.0) if hybrid == SP else (109.5, 60.0)


@leaf
def torsion_parameters(graph, first, second):
    """Get the period and the constant of the torsions around a bond."""
    atoms = graph[1]
    a, b = atoms[first, HYBRID], atoms[second, HYBRID]
    period, constant = -2, 0.2
    if a == SP3 and b == SP3:
        period, constant = 3, 1.0
    elif a == SP2 and b == SP2:
        constant = 2.0 if graph[3][bond_between(graph, first, second), ORDER] == 1 else 15.0
    elif (a == SP2 and b == SP3) or (a == SP3 and b == SP2):
        if atoms[first if b == SP2 else second, NUMBER] in (7, 8):
            constant = 10.0
    else:
        period, constant = 3, 0.5
    for atom in (first, second):
        if atoms[atom, NUMBER] == 6:
            constant += hydrogens(graph, first) * 0.275
    return period, constant


@leaf
def count_terms(graph):
    """Get upper bounds of the numbers of angle and torsion terms."""
    size, atoms, _, bonds, _ = graph
    angles, torsions = 0, size[0]
    for atom in range(size[0]):
        angles += atoms[atom, DEGREE] * (atoms[atom, DEGREE] - 1) // 2
    for bond in range(size[1]):
        torsions += (atoms[bonds[bond, START], DEGREE] - 1) * (atoms[bonds[bond, END], DEGREE] - 1)
    return angles, torsions


@leaf
def add_terms(graph, skipped, flags, terms):
    """Append the terms between the atoms that are not skipped, and flag their ends."""
    size, atoms, links, bonds, _ = graph
    pairs, lengths, angles, references, torsions, constants, counts = terms
    for atom in range(size[0]):
        if skipped[atom]:
            continue
        for i in range(atoms[atom, DEGREE]):
            bond = links[atom, i]
            if other(bonds, bond, atom) < atom or skipped[other(bonds, bond, atom)]:
                continue
            first, second, t = bonds[bond, START], bonds[bond, END], counts[0]
            length = COVALENT[atoms[first, NUMBER]] * hybrid_scale(atoms[first, HYBRID])
            length += COVALENT[atoms[second, NUMBER]] * hybrid_scale(atoms[second, HYBRID])
            constant = 100.0
            if bonds[bond, AROMATIC]:
                length, constant = length * 0.95, 500.0
            elif bonds[bond, ORDER] == 2:
                length, constant = length * 0.91, 300.0
            elif bonds[bond, ORDER] == 3:
                length, constant = length * 0.87, 600.0
            pairs[t, 0], pairs[t, 1], lengths[t, 0], lengths[t, 1] = first, second, length, constant
            flags[first, second] |= 1
            flags[second, first] |= 1
            counts[0] += 1
    for center in range(size[0]):
        if skipped[center]:
            continue
        hybrid = SP2 if is_amide_nitrogen(graph, center) else atoms[center, HYBRID]
        for i in range(atoms[center, DEGREE]):
            first = neighbor(graph, center, i)
            if skipped[first]:
                continue
            for j in range(i + 1, atoms[center, DEGREE]):
                second, t = neighbor(graph, center, j), counts[1]
                if skipped[second]:
                    continue
                angle, constant = reference_angle(graph, center, hybrid, first, second)
                angles[t, 0], angles[t, 1], angles[t, 2] = first, center, second
                references[t, 0], references[t, 1] = angle * PI / 180.0, constant
                flags[first, second] |= 2
                flags[second, first] |= 2
                counts[1] += 1
    for second in range(size[0]):
        if skipped[second]:
            continue
        degree, near = atoms[second, DEGREE], 0
        for i in range(degree):
            third = neighbor(graph, second, i)
            if skipped[third]:
                continue
            near += 1
            if third < second or degree == 1 or atoms[third, DEGREE] == 1:
                continue
            period, constant = torsion_parameters(graph, second, third)
            for j in range(degree):
                first = neighbor(graph, second, j)
                if first == third or skipped[first]:
                    continue
                for k in range(atoms[third, DEGREE]):
                    fourth, t = neighbor(graph, third, k), counts[2]
                    if fourth in (first, second) or skipped[fourth]:
                        continue
                    torsions[t, 0], torsions[t, 1], torsions[t, 2], torsions[t, 3] = first, second, third, fourth
                    constants[t, 0] = constant if period > 0 else -constant
                    constants[t, 1], constants[t, 2] = constant, abs(period)
                    flags[first, fourth] |= 4
                    flags[fourth, first] |= 4
                    counts[2] += 1
        if atoms[second, HYBRID] == SP2 and degree == near == 3:
            t = counts[2]
            torsions[t, 0] = second
            for i in range(3):
                torsions[t, i + 1] = neighbor(graph, second, i)
            constants[t, 0], constants[t, 1], constants[t, 2] = 40.0, 40.0, 0.0
            counts[2] += 1


@compiled
def list_atoms(atoms, count, order):
    """Get the first number of the atoms of terms, repeating the last term to complete a block of 4."""
    size, blocks = atoms.shape[1], (count + 3) // 4 * 4
    result = np.empty(blocks * size, np.int64)
    for t in range(blocks):
        for i in range(size):
            result[t * size + i] = order[atoms[min(t, count - 1), i]]
    return result


@compiled
def list_terms(terms, count):
    """Get the parameters of terms by blocks of 4."""
    size, blocks = terms.shape[1], (count + 3) // 4 * 4
    result = np.empty(blocks * size)
    for t in range(blocks):
        for i in range(size):
            result[t // 4 * 4 * size + 4 * i + t % 4] = terms[min(t, count - 1), i]
    return result


@compiled
def list_active(skipped):
    """Get the atoms that are not skipped."""
    active, count = np.empty(len(skipped), np.int64), 0
    for atom in range(len(skipped)):
        if not skipped[atom]:
            active[count] = atom
            count += 1
    return active[:count]


@compiled
def new_terms(graph, factor):
    """Create empty terms."""
    angles, torsions = count_terms(graph)
    bonds, angles, torsions = factor * graph[0][1], factor * angles, factor * torsions
    return (
        np.empty((bonds, 2), np.int64), np.empty((bonds, 2)), np.empty((angles, 3), np.int64), np.empty((angles, 2)),
        np.empty((torsions, 4), np.int64), np.empty((torsions, 3)), np.zeros(3, np.int64),
    )


@compiled
def add_radii(graph, active, flags):
    """Get the sums of the radii of the pairs of atoms, 0 for those left out."""
    count, atoms = len(active), graph[0][0]
    width = (count + 3) // 4 * 4
    sums, radii = np.zeros(count * width), np.empty(atoms)
    for i in range(count):
        radii[i] = nonbonded_radius(graph, active[i])
    for i in range(count):
        for j in range(i + 1, count):
            flag = flags[active[i], active[j]]
            if flag & 0xFB:
                continue
            total = radii[i] + radii[j]
            sums[i * width + j] = total * 0.75 if flag & 4 else total
    return sums


@compiled
def make_field(graph, active, flags, terms):
    """Get the terms as used by the kernels."""
    pairs, lengths, angles, references, torsions, constants, counts = terms
    order = place_active(active, graph[0][0], (len(active) + 3) // 4 * 4)
    first = np.empty(2 * counts[0], np.int64)
    second = np.empty(2 * counts[0])
    for t in range(counts[0]):
        for i in range(2):
            first[2 * t + i], second[2 * t + i] = order[pairs[t, i]], lengths[t, i]
    return (
        first, second, list_atoms(angles, counts[1], order), list_terms(references, counts[1]),
        list_atoms(torsions, counts[2], order), list_terms(constants, counts[2]), counts,
        add_radii(graph, active, flags),
    )


@leaf
def shake(x, active, jitter):
    """Slightly move atoms to break the symmetry."""
    for i in range(len(active)):
        for axis in range(3):
            x[active[i], axis] += jitter[3 * i + axis]
