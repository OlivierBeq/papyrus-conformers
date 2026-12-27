# -*- coding: utf-8 -*-

"""Compiled energy, forces and minimization."""

import math

import numba
import numpy as np

from papyrus_conformers.trigonometry import arccosine, sine

# Truncated values, which change the coordinates
PI = 3.14159
TWO_PI = 6.28318

CUTOFF_SQUARED = 49.0


@numba.njit(cache=True)
def bond_energy(x, atoms, r0, k, forces):
    """Add the forces of the bond terms and get their energy."""
    energy = 0.0
    for t in range(len(atoms)):
        i, j = atoms[t]
        ux, uy, uz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        r = math.sqrt(ux * ux + uy * uy + uz * uz)
        delta = r - r0[t]
        energy += k[t] * delta * delta
        f = 2.0 * k[t] * delta / r if r > 0.0 else 0.0
        forces[i, 0] -= f * ux
        forces[i, 1] -= f * uy
        forces[i, 2] -= f * uz
        forces[j, 0] += f * ux
        forces[j, 1] += f * uy
        forces[j, 2] += f * uz
    return energy


@numba.njit(cache=True)
def angle_energy(x, atoms, theta0, k, forces):
    """Add the forces of the angle terms and get their energy."""
    energy = 0.0
    for t in range(len(atoms)):
        i, j, m = atoms[t]
        ux, uy, uz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        vx, vy, vz = x[m, 0] - x[j, 0], x[m, 1] - x[j, 1], x[m, 2] - x[j, 2]
        lu = math.sqrt(ux * ux + uy * uy + uz * uz)
        lv = math.sqrt(vx * vx + vy * vy + vz * vz)
        if lu == 0.0 or lv == 0.0:
            continue
        c = (ux * vx + uy * vy + uz * vz) / (lu * lv)
        c = min(max(c, -1.0), 1.0)
        theta = arccosine(c)
        delta = theta - theta0[t]
        term = k[t] * delta
        energy += term * delta
        s = sine(theta)
        g = 0.0 if s <= 1e-9 else 2.0 * term / s
        a = g / (lu * lv)
        b = c * g / (lv * lv)
        d = c * g / (lu * lu)
        fix, fiy, fiz = a * vx - d * ux, a * vy - d * uy, a * vz - d * uz
        fmx, fmy, fmz = a * ux - b * vx, a * uy - b * vy, a * uz - b * vz
        forces[i, 0] += fix
        forces[i, 1] += fiy
        forces[i, 2] += fiz
        forces[m, 0] += fmx
        forces[m, 1] += fmy
        forces[m, 2] += fmz
        forces[j, 0] -= fix + fmx
        forces[j, 1] -= fiy + fmy
        forces[j, 2] -= fiz + fmz
    return energy


@numba.njit(cache=True)
def torsion_energy(x, atoms, period, v, forces):
    """Add the forces of the torsion and improper terms, with a period of zero, and get their energy."""
    energy = 0.0
    for t in range(len(atoms)):
        i, j, m, n = atoms[t]
        ax, ay, az = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        bx, by, bz = x[j, 0] - x[m, 0], x[j, 1] - x[m, 1], x[j, 2] - x[m, 2]
        cx, cy, cz = x[n, 0] - x[m, 0], x[n, 1] - x[m, 1], x[n, 2] - x[m, 2]
        ux, uy, uz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        wx, wy, wz = cy * bz - cz * by, cz * bx - cx * bz, cx * by - cy * bx
        iu = 1.0 / max(math.sqrt(ux * ux + uy * uy + uz * uz), 1e-9)
        iw = 1.0 / max(math.sqrt(wx * wx + wy * wy + wz * wz), 1e-9)
        ux, uy, uz = ux * iu, uy * iu, uz * iu
        wx, wy, wz = wx * iw, wy * iw, wz * iw
        c = min(max(ux * wx + uy * wy + uz * wz, -1.0), 1.0)
        p = period[t]
        if p == 0:
            nx, ny, nz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
            s = math.sqrt(nx * nx + ny * ny + nz * nz)
            phi = arccosine(c)
            if s < 1e-6:
                s = phi = 1e-6
            if phi > PI:
                phi -= TWO_PI
            energy += v[t] * phi * 0.5 * phi
            d = -(v[t] * phi) / s
        else:
            w = v[t] if p > 0 else -v[t]
            if abs(p) == 2:
                energy += (2.0 * c * c - 1.0) * w + v[t]
                d = 4.0 * c * w
            else:
                energy += (c * c * 4.0 - 3.0) * c * w + v[t]
                d = (c * c * 12.0 - 3.0) * w
        d1, d2 = d * iu, d * iw
        px, py, pz = (wx - c * ux) * d1, (wy - c * uy) * d1, (wz - c * uz) * d1
        qx, qy, qz = (ux - c * wx) * d2, (uy - c * wy) * d2, (uz - c * wz) * d2
        f1x, f1y, f1z = py * bz - pz * by, pz * bx - px * bz, px * by - py * bx
        f2x, f2y, f2z = qy * bz - qz * by, qz * bx - qx * bz, qx * by - qy * bx
        f3x, f3y, f3z = py * az - pz * ay, pz * ax - px * az, px * ay - py * ax
        f4x, f4y, f4z = qy * cz - qz * cy, qz * cx - qx * cz, qx * cy - qy * cx
        forces[i, 0] += f1x
        forces[i, 1] += f1y
        forces[i, 2] += f1z
        forces[j, 0] -= f1x + (f3x + f4x)
        forces[j, 1] -= f1y + (f3y + f4y)
        forces[j, 2] -= f1z + (f3z + f4z)
        forces[m, 0] -= f2x - (f3x + f4x)
        forces[m, 1] -= f2y - (f3y + f4y)
        forces[m, 2] -= f2z - (f3z + f4z)
        forces[n, 0] += f2x
        forces[n, 1] += f2y
        forces[n, 2] += f2z
    return energy


@numba.njit(cache=True)
def nonbonded_energy(x, active, radii, flags, forces):
    """Add the forces between non-bonded atoms and get their energy."""
    energy = 0.0
    count = len(active)
    for a in range(count):
        i = active[a]
        for b in range(a + 1, count):
            j = active[b]
            flag = flags[i, j]
            if flag & 0xFB:
                continue
            dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > CUTOFF_SQUARED or r2 == 0.0:
                continue
            s = radii[i] + radii[j]
            if flag & 4:
                s *= 0.75
            inverse = 1.0 / math.sqrt(r2)
            s *= inverse
            x6 = s * s * s * s * s * s
            x12 = x6 * 0.1 * x6
            energy += x12 - x6 * 0.2
            f = (x12 * 12.0 - x6 * 0.2 * 6.0) * (inverse * inverse)
            forces[i, 0] += f * dx
            forces[i, 1] += f * dy
            forces[i, 2] += f * dz
            forces[j, 0] -= f * dx
            forces[j, 1] -= f * dy
            forces[j, 2] -= f * dz
    return energy


@numba.njit(cache=True)
def total_energy(x, active, bonds, angles, torsions, radii, flags, forces):
    """Compute the energy and the forces."""
    forces[:] = 0.0
    bond = bond_energy(x, bonds[0], bonds[1], bonds[2], forces)
    angle = angle_energy(x, angles[0], angles[1], angles[2], forces)
    torsion = torsion_energy(x, torsions[0], torsions[1], torsions[2], forces)
    return nonbonded_energy(x, active, radii, flags, forces) + bond + angle + torsion


@numba.njit(cache=True)
def descend(x, active, bonds, angles, torsions, radii, flags, max_iterations, tolerance):
    """Minimize the energy in place by steepest descent, and get the number of iterations."""
    if max_iterations <= 0:
        return 0
    forces = np.zeros_like(x)
    step, iteration, near = 1e-6, 0, False
    energy = total_energy(x, active, bonds, angles, torsions, radii, flags, forces)
    while True:
        previous = energy
        for i in active:
            dx, dy, dz = forces[i, 0] * step, forces[i, 1] * step, forces[i, 2] * step
            size = dx * dx + dy * dy + dz * dz
            if size > 0.4 * 0.4:
                scale = 0.4 / math.sqrt(size)
                dx, dy, dz = dx * scale, dy * scale, dz * scale
            x[i, 0] += dx
            x[i, 1] += dy
            x[i, 2] += dz
        iteration += 1
        if iteration >= max_iterations:
            break
        energy = total_energy(x, active, bonds, angles, torsions, radii, flags, forces)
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
    return iteration
