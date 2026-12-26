# -*- coding: utf-8 -*-

"""Extended-connectivity values of atoms."""

from papyrus_conformers.graph import Graph, atom_valence


def initial_values(graph: Graph) -> list[int]:
    """Get the initial extended-connectivity values of atoms."""
    values = []
    for atom in range(len(graph)):
        hydrogens = graph.hydrogens(atom)
        total = graph.sum_bond_order(atom) + graph.implicit[atom]
        number, charge, degree = graph.number[atom], graph.charge[atom], graph.degree(atom)
        valence = atom_valence(graph, atom, total)
        if valence == -1 and number == 7 and total == 5 and degree < 5:
            valence = 5
        free = valence - hydrogens
        if number == 7 and graph.is_aromatic(atom) and graph.sum_bond_order(atom) == degree:
            free += 2
        value = (((charge < 0) << 3 | abs(charge)) << 3 | hydrogens) << 1
        value |= (graph.isotope[atom] or 0xFF) << 8
        value |= number << 16
        value |= ((degree - graph.explicit_hydrogens(atom)) << 4 | free & 0xF) << 24
        values.append(value)
    return values
