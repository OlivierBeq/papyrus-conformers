# -*- coding: utf-8 -*-

"""Compiled reordering of the bonds of a molecule as in its SMILES, in its binary form."""

import numpy as np

from papyrus_conformers.reader import BONDS, MAGIC, VERSION, read_integer
from papyrus_conformers.space import compiled

# What follows the bonds of molecules without rings, conformers nor properties
LAST, LAST_SIZE = 0x17, 10
MOST_NEIGHBORS = 12
AROMATIC = 12


@compiled
def reorder_bonds(text, data):
    """Write bonds in the order of the SMILES, those closing rings coming with their last atom.

    :param text: characters of the SMILES
    :param data: binary form of the molecule read from it, not sanitized
    :return: whether it could be done, the new binary form, and the bonds between two atoms having neighbors with
        directions, with one such neighbor of each and whether they are on the same side
    """
    failed = False, np.empty(0, np.uint8), np.empty((0, 4), np.int64)
    is_valid = len(data) > 30 and read_integer(data, 0) == MAGIC and read_integer(data, 4) == 0
    if not is_valid or read_integer(data, 8) != VERSION or data[28] != 0x80 or data[29] != 1:
        return failed
    n, m, at = read_integer(data, 20), read_integer(data, 24), 30
    if n > 255 or m > 255:
        return failed
    chiral, is_aromatic = np.zeros(n, np.int64), np.zeros(n, np.bool_)
    for atom in range(n):
        flags, fields = data[at + 1], read_integer(data, at + 2)
        # Queries, labels and radicals
        if flags & ~0x60 or fields & ~0x17E:
            return failed
        is_aromatic[atom] = flags & 0x40 != 0
        at += 6 + (fields & 0x2 != 0)
        if fields & 0x4:
            if data[at] > 2:
                return failed
            chiral[atom] = at if data[at] else 0
            at += 1
        for field in (0x8, 0x10, 0x20, 0x40):
            at += fields & field != 0
        if fields & 0x100:
            at += 4
    if data[at] != BONDS:
        return failed
    at += 1
    result, new = np.empty(len(data), np.uint8), at
    result[:at] = data[:at]

    # Bonds by their last atom, and a neighbor of each atom with a direction
    latest, following, first = np.full(n, -1), np.empty(m, np.int64), np.empty(m, np.int64)
    order, beside, is_up = np.empty(m, np.int64), np.full(n, -1), np.zeros(n, np.bool_)
    for bond in range(m):
        begin, end, flags = np.int64(data[at]), np.int64(data[at + 1]), data[at + 2]
        at += 3
        if flags & ~0x4C:
            return failed
        order[bond] = 1
        if flags & 0x8:
            order[bond] = data[at]
            at += 1
            if order[bond] not in (2, 3, AROMATIC):
                return failed
        if (flags & 0x40 != 0) != (order[bond] == AROMATIC):
            return failed
        if order[bond] == AROMATIC and not (is_aromatic[begin] and is_aromatic[end]):
            return failed
        if flags & 0x4:
            mark = data[at]
            at += 1
            if mark not in (3, 4):
                return failed
            for atom, other in ((begin, end), (end, begin)):
                if beside[atom] < 0:
                    beside[atom], is_up[atom] = other, (mark == 4) == (atom == begin)
        last = max(begin, end)
        first[bond], following[bond], latest[last] = min(begin, end), latest[last], bond
    if len(data) != at + LAST_SIZE or data[at] != LAST:
        return failed

    # Neighbors of atoms in the order they are written, and in that of the new bonds
    written, near = np.full((n, MOST_NEIGHBORS), -1), np.empty((n, MOST_NEIGHBORS), np.int64)
    count, degree = np.zeros(n, np.int64), np.zeros(n, np.int64)
    is_first, is_inverted = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    rings, places = np.full(100, -1), np.empty(100, np.int64)
    branches, depth = np.empty(len(text), np.int64), 0
    pairs, configurations, marked = np.empty((m, 2), np.int64), np.empty((m, 4), np.int64), 0
    atoms, bonds, previous, i = 0, 0, -1, 0
    while i < len(text):
        c, begin, end = text[i], -1, -1
        i += 1
        if c <= 32 or c > 126:
            return failed
        if c == ord("[") or c == ord("*") or ord("A") <= c <= ord("Z") or ord("a") <= c <= ord("z"):
            if atoms == n:
                return failed
            if c == ord("["):
                while i < len(text) and text[i] != ord("]"):
                    if (text[i] == ord("@") and text[i - 1] == ord("@")) or (
                        text[i] == ord("2") and text[i - 1] == ord("H") and text[i - 2] == ord("T")
                    ):
                        is_inverted[atoms] = True
                    i += 1
                i += 1
            elif i < len(text) and (
                (c == ord("B") and text[i] == ord("r")) or (c == ord("C") and text[i] == ord("l"))
            ):
                i += 1
            is_first[atoms] = previous < 0
            if previous >= 0:
                begin, end = previous, atoms
                if count[previous] == MOST_NEIGHBORS:
                    return failed
                written[previous, count[previous]], written[atoms, 0] = atoms, previous
                count[previous] += 1
                count[atoms] = 1
            previous = atoms
            atoms += 1
        elif c == ord("%") or ord("0") <= c <= ord("9"):
            ring = np.int64(c) - ord("0")
            if c == ord("%"):
                if i + 1 >= len(text) or not (48 <= text[i] <= 57 and 48 <= text[i + 1] <= 57):
                    return failed
                ring = 10 * (np.int64(text[i]) - 48) + np.int64(text[i + 1]) - 48
                i += 2
            if previous < 0 or count[previous] == MOST_NEIGHBORS:
                return failed
            if rings[ring] < 0:
                rings[ring], places[ring] = previous, count[previous]
            else:
                begin, end = previous, rings[ring]
                written[begin, count[begin]], written[end, places[ring]] = end, begin
                rings[ring] = -1
            count[previous] += 1
        elif c == ord("("):
            branches[depth] = previous
            depth += 1
        elif c == ord(")"):
            if depth == 0:
                return failed
            depth -= 1
            previous = branches[depth]
        elif c == ord("."):
            previous = -1
        if begin < 0:
            continue
        bond = latest[max(begin, end)]
        while bond >= 0 and first[bond] != min(begin, end):
            bond = following[bond]
        if bond < 0 or bonds == m or degree[begin] == MOST_NEIGHBORS or degree[end] == MOST_NEIGHBORS:
            return failed
        pairs[bonds] = begin, end
        near[begin, degree[begin]], near[end, degree[end]] = end, begin
        degree[begin] += 1
        degree[end] += 1
        result[new], result[new + 1], result[new + 2] = begin, end, 0
        if order[bond] != 1:
            result[new + 2], result[new + 3] = 0x48 if order[bond] == AROMATIC else 0x8, order[bond]
            new += 1
        new += 3
        if beside[begin] >= 0 and beside[end] >= 0:
            configurations[marked] = bonds, beside[begin], beside[end], int(is_up[begin] == is_up[end])
            marked += 1
        bonds += 1
    if atoms != n or bonds != m:
        return failed
    result[new:new + LAST_SIZE] = data[at:]

    for atom in range(n):
        if chiral[atom]:
            # RDKit is wrong for some sulfoniums
            swaps = int(is_inverted[atom]) + int(is_first[atom] and count[atom] == 3)
            ranks = np.empty(degree[atom], np.int64)
            for i in range(degree[atom]):
                for k in range(count[atom]):
                    if written[atom, k] == near[atom, i]:
                        ranks[i] = k
                        break
                for k in range(i):
                    swaps += ranks[k] > ranks[i]
            result[chiral[atom]] = 1 if swaps % 2 else 2
    return True, result[:new + LAST_SIZE], configurations[:marked]
