# -*- coding: utf-8 -*-

"""Assembly of the coordinates of fragments into those of a molecule."""

from collections import defaultdict

import numpy as np
from rdkit import Chem

from papyrus_conformers.fragments import Fragment

# Torsion angles tried when joining two fragments
TORSIONS = np.radians(np.arange(0, 360, 10))

# Fraction of the sum of van der Waals radii under which atoms bump
BUMP_FACTOR = 0.85

# Weight of bumps relative to torsion preferences
BUMP_WEIGHT = 10.0

# Maximum number of passes over the joints of an assembled molecule
MAX_REFINEMENTS = 5

# Ratio to the sum of covalent radii above which bonds are too long
MAX_STRETCH = 1.25


def assemble(mol: Chem.Mol, fragments: list[Fragment], cuts: list[tuple[int, int]]) -> np.ndarray:
    """Put fragments together, starting from the largest one of each disconnected component.

    :param mol: molecule the fragments originate from
    :param fragments: fragments with 3D coordinates
    :param cuts: bonds joining the fragments
    :return: coordinates of all atoms of the molecule
    """
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()])
    owner = {atom: i for i, fragment in enumerate(fragments) for atom in fragment.atoms}
    joints = defaultdict(list)
    for begin, end in cuts:
        joints[owner[begin]].append((begin, end))
        joints[owner[end]].append((end, begin))
    coords = np.zeros((mol.GetNumAtoms(), 3))
    done = set()
    for root in sorted(range(len(fragments)), key=lambda i: -len(fragments[i].atoms)):
        if root in done:
            continue
        # Coordinates of placed fragments, caps included
        frames = {root: fragments[root].coords}
        placed = list(fragments[root].atoms)
        coords[placed] = _core_coords(fragments[root], frames[root])
        queue = [root]
        while queue:
            current = queue.pop(0)
            for anchor, atom in joints[current]:
                new = owner[atom]
                if new in frames:
                    continue
                cap = frames[current][fragments[current].index[atom]]
                frame = _align(fragments[new], anchor, atom, coords[anchor], cap)
                bond = mol.GetBondBetweenAtoms(anchor, atom)
                sides = [
                    _neighbor_coords(mol.GetAtomWithIdx(anchor), atom, fragments[current], frames[current]),
                    _neighbor_coords(mol.GetAtomWithIdx(atom), anchor, fragments[new], frame),
                ]
                axis = _unit(frame[fragments[new].index[atom]] - coords[anchor])
                moving = [idx for idx in fragments[new].atoms if idx != atom]
                fixed = [idx for idx in placed if idx != anchor]
                points = frame[[fragments[new].index[idx] for idx in moving]]
                limits = BUMP_FACTOR * (radii[moving][:, None] + radii[fixed][None, :])
                scores = _torsion_scores(bond, sides, coords[anchor], axis)
                scores += BUMP_WEIGHT * _bump_scores(points, coords[fixed], limits, coords[anchor], axis)
                frames[new] = _rotate(frame, coords[anchor], axis, _best_torsion(scores))[0]
                coords[fragments[new].atoms] = _core_coords(fragments[new], frames[new])
                placed.extend(fragments[new].atoms)
                queue.append(new)
        done.update(frames)
    _refine_joints(mol, coords, cuts, radii)
    return coords


def _refine_joints(mol: Chem.Mol, coords: np.ndarray, cuts: list[tuple[int, int]], radii: np.ndarray) -> None:
    """Revisit the torsions of all joints once every fragment is placed, until none changes."""
    sides = [(anchor, atom, *_split_at(mol, anchor, atom)) for anchor, atom in cuts]
    for _ in range(MAX_REFINEMENTS):
        changed = False
        for anchor, atom, fixed, moving in sides:
            origin = coords[anchor]
            axis = _unit(coords[atom] - origin)
            neighbors = [
                coords[[nbr.GetIdx() for nbr in mol.GetAtomWithIdx(end).GetNeighbors() if nbr.GetIdx() != other]]
                for end, other in ((anchor, atom), (atom, anchor))
            ]
            limits = BUMP_FACTOR * (radii[moving][:, None] + radii[fixed][None, :])
            scores = _torsion_scores(mol.GetBondBetweenAtoms(anchor, atom), neighbors, origin, axis)
            scores += BUMP_WEIGHT * _bump_scores(coords[moving], coords[fixed], limits, origin, axis)
            # The first torsion is the current one
            if scores.min() < scores[0] - 0.1:
                coords[moving] = _rotate(coords[moving], origin, axis, _best_torsion(scores))[0]
                changed = True
        if not changed:
            break


def _split_at(mol: Chem.Mol, anchor: int, atom: int) -> tuple[list[int], list[int]]:
    """Get the atoms on both sides of an acyclic bond, without those of the bond."""
    moving, stack = {anchor, atom}, [atom]
    while stack:
        for nbr in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
            if nbr.GetIdx() not in moving:
                moving.add(nbr.GetIdx())
                stack.append(nbr.GetIdx())
    component = next(atoms for atoms in Chem.GetMolFrags(mol) if atom in atoms)
    return [idx for idx in component if idx not in moving], sorted(moving - {anchor, atom})


def _best_torsion(scores: np.ndarray) -> np.ndarray:
    """Get the torsion with the lowest score, rounded for equivalent torsions to give reproducible results."""
    best = int(np.argmin(np.round(scores, 6)))
    return TORSIONS[best : best + 1]


def count_stretched_bonds(mol: Chem.Mol, coords: np.ndarray) -> int:
    """Count the bonds that are far too long, e.g. because a ring is threaded by another one."""
    table = Chem.GetPeriodicTable()
    count = 0
    for bond in mol.GetBonds():
        ends = bond.GetBeginAtom(), bond.GetEndAtom()
        expected = sum(table.GetRcovalent(end.GetAtomicNum()) for end in ends)
        length = np.linalg.norm(coords[ends[0].GetIdx()] - coords[ends[1].GetIdx()])
        count += int(length > MAX_STRETCH * expected)
    return count


def separate_components(mol: Chem.Mol, coords: np.ndarray, gap: float = 3.0) -> np.ndarray:
    """Lay disconnected components side by side along the x axis, and center the whole on the origin.

    :param mol: molecule the coordinates belong to
    :param coords: atomic coordinates
    :param gap: distance between components, in angstroms
    """
    coords = coords.copy()
    edge = 0.0
    for component in Chem.GetMolFrags(mol):
        atoms = list(component)
        coords[atoms] -= coords[atoms].mean(axis=0)
        coords[atoms, 0] += edge - coords[atoms, 0].min()
        edge = coords[atoms, 0].max() + gap
    return coords - coords.mean(axis=0)


def _core_coords(fragment: Fragment, frame: np.ndarray) -> np.ndarray:
    """Get the coordinates of a fragment without its caps."""
    return frame[[fragment.index[atom] for atom in fragment.atoms]]


def _align(fragment: Fragment, anchor: int, atom: int, origin: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Superimpose the bond between a cap (anchor) and an atom of a fragment onto that of the placed fragment."""
    start = fragment.coords[fragment.index[anchor]]
    rotation = _rotation_between(fragment.coords[fragment.index[atom]] - start, target - origin)
    return (fragment.coords - start) @ rotation.T + origin


def _unit(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length."""
    return vector / np.linalg.norm(vector)


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Get the matrix rotating a vector onto the direction of another."""
    source, target = _unit(source), _unit(target)
    half = source + target
    norm = half @ half
    if norm < 1e-8:
        # Opposite vectors: half turn around any perpendicular axis
        half = np.cross(source, np.eye(3)[np.argmin(np.abs(source))])
        return 2 * np.outer(half, half) / (half @ half) - np.eye(3)
    # Half turn around the source, then around the bisector
    return (2 * np.outer(half, half) / norm - np.eye(3)) @ (2 * np.outer(source, source) - np.eye(3))


def _rotate(points: np.ndarray, origin: np.ndarray, axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotate points around an axis by each of the angles."""
    vectors = points - origin
    parallel = np.outer(vectors @ axis, axis)
    perpendicular = vectors - parallel
    normal = np.cross(axis, vectors)
    cos, sin = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    return origin + parallel + cos * perpendicular + sin * normal


def _neighbor_coords(atom: Chem.Atom, other: int, fragment: Fragment, frame: np.ndarray) -> np.ndarray:
    """Get the coordinates of the neighbors of an atom at the end of a joint, except the other end."""
    return frame[[fragment.index[nbr.GetIdx()] for nbr in atom.GetNeighbors() if nbr.GetIdx() != other]]


def _bump_scores(
    points: np.ndarray,
    fixed: np.ndarray,
    limits: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
) -> np.ndarray:
    """Score the overlap between moving and fixed atoms for each torsion."""
    scores = []
    for rotated in _rotate(points, origin, axis, TORSIONS):
        distances = np.linalg.norm(rotated[:, None, :] - fixed[None, :, :], axis=-1)
        scores.append((np.clip(limits - distances, 0, None) ** 2).sum())
    return np.array(scores)


def _torsion_scores(bond: Chem.Bond, sides: list[np.ndarray], origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Score torsions: conjugated bonds should be planar and saturated ones staggered."""
    scores = np.zeros(len(TORSIONS))
    ends = bond.GetBeginAtom(), bond.GetEndAtom()
    if bond.GetIsConjugated():
        periodicity, sign = 2, -1
    elif all(end.GetHybridization() == Chem.HybridizationType.SP3 for end in ends):
        periodicity, sign = 3, 1
    else:
        return scores
    first = _unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))
    second = np.cross(axis, first)
    fixed, moving = (_azimuths(side - origin, first, second) for side in sides)
    for i in fixed:
        for j in moving:
            scores += sign * np.cos(periodicity * (j - i + TORSIONS)) / (len(fixed) * len(moving))
    return scores


def _azimuths(vectors: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Get the angles of vectors around a bond, leaving out those colinear with it."""
    x, y = vectors @ first, vectors @ second
    keep = np.hypot(x, y) > 0.1
    return np.arctan2(y[keep], x[keep])
