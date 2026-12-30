# -*- coding: utf-8 -*-

"""Lightweight molecular graph keeping the order of atoms and bonds."""

from papyrus_conformers.elements import ELEMENTS, TEMPLATE

SP3, SP2, SP = 1, 2, 3

# Stereo codes of atoms and bonds, relative to the order of the bonds of the atoms
NO_STEREO, EITHER, FIRST, SECOND = 0, 1, 2, 3


class Graph:
    """Atoms and bonds of a molecule, the bonds of each atom being listed in the order they were created.

    :ivar number: atomic numbers
    :ivar charge: formal charges
    :ivar radical: radical codes (0 none, 1 or 3 two electrons, 2 one electron, 4 one electron ignored in rings)
    :ivar isotope: mass numbers, 0 for the natural abundance
    :ivar stereo: stereo codes of the atoms
    :ivar origin: indices of the atoms in the molecule this one derives from
    :ivar hybrid: hybridizations
    :ivar implicit: numbers of implicit hydrogens
    :ivar coords: 3D coordinates
    :ivar ends: atoms of each bond
    :ivar order: bond orders
    :ivar bond_stereo: stereo codes of the bonds
    :ivar aromatic: aromatic flags of the bonds
    :ivar bonds: indices of the bonds of each atom
    """

    ATOM_FIELDS = ("number", "charge", "radical", "isotope", "stereo", "origin", "hybrid", "implicit", "coords")
    BOND_FIELDS = ("order", "bond_stereo", "aromatic")

    number: list[int]
    charge: list[int]
    radical: list[int]
    isotope: list[int]
    stereo: list[int]
    origin: list[int]
    hybrid: list[int]
    implicit: list[int]
    coords: list[tuple[float, float, float]]
    order: list[int]
    bond_stereo: list[int]
    aromatic: list[bool]

    def __init__(self) -> None:
        """Create an empty graph."""
        for field in (*self.ATOM_FIELDS, *self.BOND_FIELDS):
            setattr(self, field, [])
        self.ends: list[tuple[int, int]] = []
        self.bonds: list[list[int]] = []

    def __len__(self) -> int:
        """Get the number of atoms."""
        return len(self.number)

    def add_atom(
        self,
        number: int,
        charge: int = 0,
        radical: int = 0,
        isotope: int = 0,
        stereo: int = NO_STEREO,
        origin: int = -1,
        hybrid: int = SP3,
        implicit: int = 0,
        coords: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        """Add an atom and get its index."""
        values = (number, charge, radical, isotope, stereo, origin, hybrid, implicit, coords)
        for field, value in zip(self.ATOM_FIELDS, values, strict=True):
            getattr(self, field).append(value)
        self.bonds.append([])
        return len(self.number) - 1

    def copy_atom(self, other: "Graph", atom: int) -> int:
        """Add a copy of an atom of another graph."""
        return self.add_atom(*(getattr(other, field)[atom] for field in self.ATOM_FIELDS))

    def add_bond(self, first: int, second: int, order: int, stereo: int = NO_STEREO, aromatic: bool = False) -> int:
        """Add a bond and get its index."""
        self.ends.append((first, second))
        self.order.append(order)
        self.bond_stereo.append(stereo)
        self.aromatic.append(aromatic)
        self.bonds[first].append(len(self.ends) - 1)
        self.bonds[second].append(len(self.ends) - 1)
        return len(self.ends) - 1

    def other(self, bond: int, atom: int) -> int:
        """Get the atom at the other end of a bond."""
        first, second = self.ends[bond]
        return second if first == atom else first

    def neighbors(self, atom: int) -> list[int]:
        """Get the neighbors of an atom, in the order of its bonds."""
        return [self.other(bond, atom) for bond in self.bonds[atom]]

    def bond_between(self, first: int, second: int) -> int:
        """Get the index of the bond between two atoms, -1 if there is none."""
        for bond in self.bonds[first]:
            if self.other(bond, first) == second:
                return bond
        return -1

    def degree(self, atom: int) -> int:
        """Get the number of bonds of an atom."""
        return len(self.bonds[atom])

    def is_hydrogen(self, atom: int) -> bool:
        """Tell if an atom is a hydrogen of natural abundance."""
        return self.number[atom] == 1 and self.isotope[atom] == 0

    def explicit_hydrogens(self, atom: int) -> int:
        """Get the number of hydrogens bonded to an atom."""
        return sum(self.is_hydrogen(nbr) for nbr in self.neighbors(atom))

    def hydrogens(self, atom: int) -> int:
        """Get the total number of hydrogens of an atom."""
        return self.explicit_hydrogens(atom) + self.implicit[atom]

    def sum_bond_order(self, atom: int) -> int:
        """Get the sum of the orders of the bonds of an atom."""
        return sum(self.order[bond] if self.order[bond] in (1, 2, 3) else 1 for bond in self.bonds[atom])

    def is_aromatic(self, atom: int) -> bool:
        """Tell if any bond of an atom is aromatic."""
        return any(self.aromatic[bond] for bond in self.bonds[atom])

    def is_amide_nitrogen(self, atom: int) -> bool:
        """Tell if an atom is a nitrogen bonded to a carbonyl whose carbon has a single terminal oxygen."""
        if self.number[atom] != 7:
            return False
        for carbon in self.neighbors(atom):
            if self.number[carbon] != 6:
                continue
            oxygens = [bond for bond in self.bonds[carbon] if self.number[self.other(bond, carbon)] == 8]
            terminal = [bond for bond in oxygens if self._is_terminal(self.other(bond, carbon))]
            if len(terminal) == 1 and any(self.order[bond] == 2 for bond in oxygens):
                return True
        return False

    def _is_terminal(self, atom: int) -> bool:
        return self.degree(atom) - self.explicit_hydrogens(atom) == 1

    def subgraph(self, atoms: list[int], bonds: list[int]) -> "Graph":
        """Copy atoms and bonds to a new graph, in the given order, with indices in this one as origins."""
        result = Graph()
        index = {}
        for atom in atoms:
            index[atom] = result.copy_atom(self, atom)
            result.origin[-1] = atom
        for bond in bonds:
            first, second = self.ends[bond]
            result.add_bond(
                index[first], index[second], self.order[bond], self.bond_stereo[bond], self.aromatic[bond],
            )
        return result

    def copy(self) -> "Graph":
        """Copy the graph."""
        result = Graph()
        for field in (*self.ATOM_FIELDS, *self.BOND_FIELDS, "ends"):
            setattr(result, field, list(getattr(self, field)))
        result.bonds = [list(bonds) for bonds in self.bonds]
        return result


def valence_type(number: int, charge: int) -> int:
    """Get the atomic number of the element with the same valence electrons as a charged atom."""
    if number == 0 or number >= TEMPLATE or abs(charge) > 8:
        return 0
    return max(number - charge, 0)


def atom_valence(graph: Graph, atom: int, total: int) -> int:
    """Get the smallest valence of an atom that is not below a sum of bond orders, -1 if it has none."""
    valences = ELEMENTS[valence_type(graph.number[atom], graph.charge[atom])][3]
    if not valences:
        return -1
    return next((value for value in valences if value >= total), valences[-1])


def is_metal(number: int) -> bool:
    """Tell if an element is a metal."""
    is_transition = number != 1 and ELEMENTS[number][2] in range(1, 13)
    return is_transition or number in (13, 31, 49, 50, 81, 82, 83) or 57 <= number <= 71


def estimate_implicit_hydrogens(graph: Graph, atom: int) -> int:
    """Estimate the number of implicit hydrogens of an atom from its valence."""
    number, charge = graph.number[atom], graph.charge[atom]
    if number == 0 or number >= TEMPLATE:
        return 0
    if is_metal(number) and not (number == 13 and charge < 0):
        return 0
    total = graph.sum_bond_order(atom)
    if number == 1:
        return max(1 - abs(charge) - total, 0)
    valence = atom_valence(graph, atom, total)
    if valence < 0:
        return 0
    missing = {0: 0, 2: 1, 4: 1, 1: 2, 3: 2}[graph.radical[atom]]
    return max(valence - total - missing, 0)
