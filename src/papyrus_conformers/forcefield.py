# -*- coding: utf-8 -*-

"""Force field used to clean up structures."""

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from papyrus_conformers import kernels
from papyrus_conformers.compilation import run_kernel
from papyrus_conformers.elements import covalent_radius, vdw_radius
from papyrus_conformers.geometry import valence_vectors
from papyrus_conformers.graph import NO_STEREO, SP, SP2, SP3, Graph
from papyrus_conformers.perception import find_ring_bonds
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.tables import JITTER_SEED, get_jitter

TOLERANCE = 1e-4
CARBON_HYDROGEN_LENGTH = 1.07

HYBRID_SCALE = {SP3: 1.0, SP2: 0.95, SP: 0.9}

# Atoms and both parameters of terms
Terms = tuple[np.ndarray, np.ndarray, np.ndarray]


class ForceField:
    """Energy terms of a molecule.

    Hydrogens of carbons that are not stereocenters are left out.
    """

    bonds: Terms
    angles: Terms
    torsions: Terms

    def __init__(self, graph: Graph) -> None:
        """Create the terms of a molecule."""
        self.graph = graph
        self.radii = np.array([nonbonded_radius(graph, atom) for atom in range(len(graph))], dtype=np.float64)
        self.flags = np.zeros((len(graph), len(graph)), dtype=np.uint8)
        self._create_terms([is_skipped(graph, atom) for atom in range(len(graph))])
        self.updated = self.active

    def restrict(self, near: set[int], far: set[int]) -> None:
        """Add terms for some atoms, any hydrogen included, and freeze others."""
        existing = self.bonds, self.angles, self.torsions
        self._create_terms([atom not in near and (skip or atom in far) for atom, skip in enumerate(self.skipped)])
        self.bonds, self.angles, self.torsions = (
            (np.concatenate((old[0], new[0])), np.concatenate((old[1], new[1])), np.concatenate((old[2], new[2])))
            for old, new in zip(existing, (self.bonds, self.angles, self.torsions), strict=True)
        )

    def _create_terms(self, skipped: list[bool]) -> None:
        self.skipped = skipped
        self.active = np.array([i for i, skip in enumerate(skipped) if not skip], dtype=np.int64)
        self._neighbors = [
            [nbr for nbr in self.graph.neighbors(atom) if not skipped[nbr]] for atom in range(len(self.graph))
        ]
        self.bonds = self._bond_terms()
        self.angles = self._angle_terms()
        self.torsions = self._torsion_terms()

    def _flag(self, first: int, second: int, value: int) -> None:
        self.flags[first, second] |= value
        self.flags[second, first] |= value

    def _bond_terms(self) -> Terms:
        graph, atoms, lengths, constants = self.graph, [], [], []
        # The order of the terms matters for rounding errors
        for bond in (
            bond for atom in self.active.tolist() for bond in graph.bonds[atom] if graph.other(bond, atom) > atom
        ):
            first, second = graph.ends[bond]
            if self.skipped[first] or self.skipped[second]:
                continue
            length = sum(
                covalent_radius(graph.number[atom]) * HYBRID_SCALE[graph.hybrid[atom]] for atom in (first, second)
            )
            constant = 100.0
            if graph.aromatic[bond]:
                length, constant = length * 0.95, 500.0
            elif graph.order[bond] == 2:
                length, constant = length * 0.91, 300.0
            elif graph.order[bond] == 3:
                length, constant = length * 0.87, 600.0
            atoms.append((first, second))
            lengths.append(length)
            constants.append(constant)
            self._flag(first, second, 1)
        return _terms(atoms, 2, lengths, constants)

    def _angle_terms(self) -> Terms:
        graph, atoms, angles, constants = self.graph, [], [], []
        for center in self.active.tolist():
            hybrid = SP2 if graph.is_amide_nitrogen(center) else graph.hybrid[center]
            for first, second in combinations(self._neighbors[center], 2):
                angle, constant = 109.5, 60.0
                if hybrid == SP3:
                    nbrs = graph.neighbors(first)
                    if second in nbrs:
                        angle, nbrs = 80.0, nbrs[:nbrs.index(second)]
                    if (set(nbrs) & set(graph.neighbors(second))) - {center}:
                        angle = 100.0
                elif hybrid == SP2:
                    angle, constant = 120.0, 70.0
                    if (
                        graph.hybrid[first] == graph.hybrid[second] == SP2
                        and graph.degree(center) == 2
                        and all(graph.order[bond] == 2 for bond in graph.bonds[center])
                    ):
                        angle = 180.0
                elif hybrid == SP:
                    angle, constant = 180.0, 80.0
                atoms.append((first, center, second))
                angles.append(angle * kernels.PI / 180.0)
                constants.append(constant)
                self._flag(first, second, 2)
        return _terms(atoms, 3, angles, constants)

    def _torsion_terms(self) -> Terms:
        graph, atoms, periods, constants = self.graph, [], [], []
        for second in self.active.tolist():
            for third in self._neighbors[second]:
                if third < second:
                    continue
                period, constant = self._torsion_parameters(second, third)
                for first in self._neighbors[second]:
                    if first == third:
                        continue
                    for fourth in self._neighbors[third]:
                        if fourth in (first, second):
                            continue
                        atoms.append((first, second, third, fourth))
                        periods.append(period)
                        constants.append(constant)
                        self._flag(first, fourth, 4)
            if graph.hybrid[second] == SP2 and graph.degree(second) == len(self._neighbors[second]) == 3:
                atoms.append((second, *self._neighbors[second]))
                periods.append(0)
                constants.append(40.0)
        arrays = _terms(atoms, 4, periods, constants)
        return arrays[0], arrays[1].astype(np.int64), arrays[2]

    def _torsion_parameters(self, first: int, second: int) -> tuple[int, float]:
        """Get the period and the constant of the torsions around a bond."""
        graph = self.graph
        hybrids = graph.hybrid[first], graph.hybrid[second]
        if hybrids == (SP3, SP3):
            period, constant = 3, 1.0
        elif hybrids == (SP2, SP2):
            # Including the single bonds of aromatic rings
            single = graph.order[graph.bond_between(first, second)] == 1
            period, constant = -2, 2.0 if single else 15.0
        elif set(hybrids) == {SP2, SP3}:
            hetero = (graph.number[first] in (7, 8) and hybrids[1] == SP2) or (
                graph.number[second] in (7, 8) and hybrids[0] == SP2
            )
            period, constant = -2, 10.0 if hetero else 0.2
        else:
            period, constant = 3, 0.5
        # Both corrections use the hydrogens of the first atom
        for atom in (first, second):
            if graph.number[atom] == 6:
                constant += graph.hydrogens(first) * 0.275
        return period, constant

    def nonbonded_energy(self) -> float:
        """Compute the energy between non-bonded atoms."""
        x = np.array(self.graph.coords, dtype=np.float64)
        return run_kernel("nonbonded_energy", x, self.active, self.radii, self.flags, np.zeros_like(x))

    def _fast_field(self) -> tuple:
        """Get the same terms as `quick.make_field`."""
        count, active = len(self.active), self.active
        width = (count + 7) // 8 * 8
        order = np.full(len(self.graph), -1)
        order[active] = 4 * np.arange(count)
        order[order < 0] = 4 * (width + np.arange(len(order) - count))
        radii, flags = self.radii[active], self.flags[np.ix_(active, active)]
        totals = radii[:, None] + radii
        totals = np.where(flags & 4, totals * 0.75, totals)
        sums = np.zeros((count, width), dtype=np.float32)
        sums[:, :count] = np.triu(np.where(flags & 0xFB, 0.0, totals), 1)
        (torsions, periods, constants), field = self.torsions, []
        parameters = np.where(periods < 0, -constants, constants), constants, np.abs(periods)
        for atoms, *terms in (self.bonds, self.angles, (torsions, *parameters)):
            blocks = np.minimum(np.arange((len(atoms) + 7) // 8 * 8), len(atoms) - 1)
            field += [order[atoms[blocks]].flatten(), _by_blocks(terms)]
        counts = np.array([len(self.bonds[0]), len(self.angles[0]), len(torsions)])
        return *field, counts, sums.flatten()

    def minimize(self, max_iterations: int, jitter: bool = True, fast: bool = False) -> int:
        """Minimize the energy and get the number of iterations.

        :param max_iterations: maximum number of steps
        :param jitter: should atoms be slightly moved first to break the symmetry, always the case in fast mode
        :param fast: should fewer steps be used, see `quick`
        """
        graph = self.graph
        x = np.array(graph.coords, dtype=np.float64).reshape(-1, 3)
        if jitter and not fast:
            random = SubtractiveRandom(JITTER_SEED)
            for atom in self.active.tolist():
                for axis in range(3):
                    x[atom, axis] += random.uniform(-0.0005, 0.0005)
        if fast:
            iterations = run_kernel("settle", x, self.active, self._fast_field(), max_iterations, get_jitter(len(x)))
        else:
            iterations = run_kernel(
                "descend", x, self.active, self.bonds, self.angles, self.torsions, self.radii, self.flags,
                max_iterations, TOLERANCE,
            )
        # Hydrogens left out at first are not updated
        for atom in self.updated.tolist():
            graph.coords[atom] = tuple(x[atom].tolist())
        if len(self.updated) < len(graph):
            update_carbon_hydrogens(graph)
        return iterations


def _by_blocks(terms: Sequence[np.ndarray]) -> np.ndarray:
    """Get the parameters of terms by blocks of 8, null for those added."""
    count = len(terms[0])
    result = np.zeros(((count + 7) // 8 * 8, len(terms)), dtype=np.float32)
    result[:count] = np.column_stack(terms)
    return result.reshape(-1, 8, len(terms)).transpose(0, 2, 1).flatten()


def _terms(atoms: list, size: int, first: list, second: list) -> Terms:
    """Convert terms to arrays."""
    return (
        np.array(atoms, dtype=np.int64).reshape(-1, size),
        np.array(first, dtype=np.float64),
        np.array(second, dtype=np.float64),
    )


def update_carbon_hydrogens(graph: Graph) -> None:
    """Place again the hydrogens left out of the force field."""
    ring_bonds = find_ring_bonds(graph)

    def bulk(atom: int) -> int:
        return 10 * graph.degree(atom) + sum(bond in ring_bonds for bond in graph.bonds[atom])

    for atom in range(len(graph)):
        if graph.number[atom] != 6 or graph.stereo[atom] != NO_STEREO:
            continue
        hydrogens = [nbr for nbr in graph.neighbors(atom) if graph.is_hydrogen(nbr)]
        if hydrogens:
            vectors = valence_vectors(graph, atom, CARBON_HYDROGEN_LENGTH, bulk=bulk)
            for hydrogen, vector in zip(hydrogens, vectors, strict=False):
                graph.coords[hydrogen] = vector


def is_skipped(graph: Graph, atom: int) -> bool:
    """Tell if an atom is a hydrogen left out of the force field."""
    if not graph.is_hydrogen(atom) or graph.degree(atom) != 1:
        return False
    neighbor = graph.neighbors(atom)[0]
    return graph.number[neighbor] == 6 and graph.stereo[neighbor] == 0


def nonbonded_radius(graph: Graph, atom: int) -> float:
    """Get the van der Waals radius of an atom in the force field."""
    number, scale = graph.number[atom], HYBRID_SCALE[graph.hybrid[atom]]
    if number == 6:
        return scale * 1.9 + 0.08 * graph.hydrogens(atom)
    if number in (7, 8, 16):
        return scale * {7: 1.6, 8: 1.5, 16: 1.85}[number]
    return {1: 1.1, 9: 1.6, 15: 1.9, 17: 1.8, 35: 2.0}.get(number) or vdw_radius(number)
