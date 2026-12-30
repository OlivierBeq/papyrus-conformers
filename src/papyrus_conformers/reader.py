# -*- coding: utf-8 -*-

"""Reading of common RDKit molecules into compiled graphs, others going through `convert`."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdqueries

from papyrus_conformers.conversion import convert
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, Graph
from papyrus_conformers.space import (
    CONFIGURATION,
    DEGREE,
    END,
    HYBRID,
    METALS,
    NUMBER,
    ORDER,
    ORIGIN,
    START,
    add_bond,
    compiled,
    leaf,
    neighbor,
    new_graph,
)

HAS_PARITY = rdqueries.HasPropQueryAtom("molParity")
AROMATIC_ATOM = Chem.MolFromSmarts("a")
TABLE = Chem.GetPeriodicTable()
OUTER = np.array([TABLE.GetNOuterElecs(number) for number in range(104)])
RDKIT_VALENCES = np.array(
    [(list(TABLE.GetValenceList(number)) + [-99] * 8)[:8] for number in range(104)], dtype=np.int64,
)
# First bytes of the binary molecules that can be read, and what separates atoms from bonds
MAGIC, VERSION, BONDS = 0xDEADBEEF, 16, 11


def read_graph(mol: Chem.Mol, has_configurations: bool = True) -> tuple:
    """Convert a molecule to a compiled graph with explicit hydrogens, those that are added coming last.

    :param mol: molecule
    :param has_configurations: should the configurations of double bonds be set
    """
    conformer = mol.GetConformer() if mol.GetNumConformers() else None
    is_simple = not has_configurations or not (conformer or mol.HasProp("_MolFileInfo"))
    if is_simple and not len(mol.GetAtomsMatchingQuery(HAS_PARITY)):
        try:
            mol.UpdatePropertyCache(strict=True)
            if mol.HasSubstructMatch(AROMATIC_ATOM):
                mol = Chem.Mol(mol)
                # Kekulé structures depend on the order in which rings were found
                Chem.SanitizeMol(mol)
                Chem.Kekulize(mol, clearAromaticFlags=True)
            is_read, graph = parse(np.frombuffer(mol.ToBinary(), np.uint8), has_configurations)
            if is_read:
                return graph
        except Chem.MolSanitizeException:
            pass
    return pack_graph(convert(mol))


def pack_graph(graph: Graph) -> tuple:
    """Convert a graph to a compiled one."""
    size, width = (len(graph), len(graph.ends)), 2 * max(map(len, graph.bonds)) + 2
    atoms, links, bonds = np.zeros((size[0], 9), np.int64), np.zeros((size[0], width), np.int64), graph.bonds
    for column, field in enumerate(Graph.ATOM_FIELDS[:-1]):
        atoms[:, column] = getattr(graph, field)
    for atom, near in enumerate(bonds):
        links[atom, :len(near)], atoms[atom, DEGREE] = near, len(near)
    ends = np.array(graph.ends, np.int64).reshape(-1, 2)
    rest = np.array([graph.order, graph.bond_stereo, graph.aromatic], np.int64).T
    coords = np.array(graph.coords, np.float64).reshape(-1, 3)
    return np.array(size, np.int64), atoms, links, np.ascontiguousarray(np.hstack([ends, rest])), coords


@leaf
def read_integer(data, at):
    """Read 4 bytes."""
    return (
        np.int64(data[at]) | np.int64(data[at + 1]) << 8 | np.int64(data[at + 2]) << 16 | np.int64(data[at + 3]) << 24
    )


@leaf
def has_new_radicals(number, charge, valence):
    """Tell if RDKit would give unpaired electrons to an atom whose hydrogens are all explicit."""
    missing = (2 if number <= 2 else 8) - OUTER[number] - valence + charge
    if missing < 0:
        missing = 0
        if RDKIT_VALENCES[number, 1] != -99:
            for value in RDKIT_VALENCES[number]:
                if value != -99 and value - valence + charge >= 0:
                    missing = value - valence + charge
                    break
    if OUTER[number] - valence - charge >= 0:
        missing = min(missing, OUTER[number] - valence - charge)
    return missing != 0


@compiled
def parse(data, has_configurations):
    """Read the binary form of a Kekulé molecule, telling if it could be."""
    nothing = new_graph(1, 1, 1)
    is_valid = len(data) > 30 and read_integer(data, 0) == MAGIC and read_integer(data, 4) == 0
    if not is_valid or read_integer(data, 8) != VERSION or data[28] != 0x80 or data[29] != 1:
        return False, nothing
    n, m = read_integer(data, 20), read_integer(data, 24)
    is_wide = n > 255 or m > 255
    table, at = np.zeros((n, 7), np.int64), 30
    # Atomic number, charge, isotope, stereo, hydrogens, are they all explicit, and explicit ones
    for atom in range(n):
        flags, fields = data[at + 1], read_integer(data, at + 2)
        # Queries, labels, aromatic atoms and radicals
        if flags & 0x5E or fields & ~0x17E or data[at] == 0 or data[at] >= len(OUTER):
            return False, nothing
        table[atom, 0], table[atom, 5] = data[at], flags & 0x20 != 0
        at += 6
        if fields & 0x2:
            table[atom, 1] = np.int64(data[at]) - (256 if data[at] > 127 else 0)
            at += 1
        if fields & 0x4:
            if data[at] > 2:
                return False, nothing
            table[atom, 3] = 0 if data[at] == 0 else FIRST if data[at] == 1 else SECOND
            at += 1
        if fields & 0x8:
            at += 1
        if fields & 0x10:
            table[atom, 4] = table[atom, 6] = data[at]
            at += 1
        if fields & 0x20:
            at += 1
        if fields & 0x40:
            table[atom, 4] += data[at]
            at += 1
        if fields & 0x100:
            table[atom, 2] = read_integer(data, at)
            at += 4
    if data[at] != BONDS:
        return False, nothing
    at += 1
    ends, reference = np.empty((m, 4), np.int64), np.full((m, 2), -1)
    degree, valence, double = table[:, 4].copy(), table[:, 6].copy(), np.zeros(n, np.int64)
    for bond in range(m):
        for end in (START, END):
            ends[bond, end] = read_integer(data, at) if is_wide else data[at]
            at += 4 if is_wide else 1
        flags, order, mark, code = data[at], 1, 0, 0
        at += 1
        # Aromatic bonds and queries
        if flags & 0x51:
            return False, nothing
        if flags & 0x8:
            order = data[at]
            at += 1
            if order not in (2, 3):
                return False, nothing
        if flags & 0x4:
            mark = data[at]
            at += 1
        if flags & 0x2:
            code, count = data[at], data[at + 1]
            at += 2
            for i in range(count):
                if i < 2:
                    reference[bond, i] = read_integer(data, at) if is_wide else data[at]
                at += 4 if is_wide else 1
            if code > 5 or (code > 1 and count != 2):
                return False, nothing
        if mark > 4:
            return False, nothing
        ends[bond, ORDER], ends[bond, CONFIGURATION] = order, code | mark << 4
        for end in (START, END):
            atom = ends[bond, end]
            degree[atom] += 1
            valence[atom] += order
            double[atom] += order == 2
    added = 0
    for atom in range(n):
        number, stereo = table[atom, 0], table[atom, 3]
        if (METALS[number] and degree[atom]) or (number == 15 and double[atom] > 1):
            return False, nothing
        if table[atom, 5] and has_new_radicals(number, table[atom, 1], valence[atom]):
            return False, nothing
        # RDKit clears the configurations of planar atoms
        if stereo and (number != 6 or degree[atom] != 4):
            return False, nothing
        added += table[atom, 4]
    graph = new_graph(n + added, m + added, 2 * degree.max() + 2)
    size, atoms, _, bonds, x = graph
    size[0], atoms[:], x[:] = n + added, 0, 0.0
    for atom in range(n):
        atoms[atom, :5] = table[atom, 0], table[atom, 1], 0, table[atom, 2], table[atom, 3]
    for atom in range(n + added):
        atoms[atom, ORIGIN], atoms[atom, HYBRID] = atom, 1
    for bond in range(m):
        add_bond(graph, ends[bond, START], ends[bond, END], ends[bond, ORDER], NO_STEREO, 0)
    new = n
    for atom in range(n):
        for _ in range(table[atom, 4]):
            atoms[new, NUMBER] = 1
            add_bond(graph, atom, new, 1, NO_STEREO, 0)
            new += 1
    if has_configurations:
        for bond in range(m):
            code = ends[bond, CONFIGURATION] & 0xF
            if ends[bond, ORDER] == 2 and code < 2 and is_marked(graph, bond, ends, m):
                return False, nothing
            if code:
                bonds[bond, CONFIGURATION] = configuration(graph, bond, code, reference[bond])
    return True, graph


@leaf
def is_marked(graph, bond, ends, count):
    """Tell if a double bond has single bonds with directions around it."""
    _, atoms, links, bonds, _ = graph
    for end in (START, END):
        atom = bonds[bond, end]
        for i in range(atoms[atom, DEGREE]):
            near = links[atom, i]
            if near < count and ends[near, CONFIGURATION] >> 4 > 2:
                return True
    return False


@leaf
def configuration(graph, bond, code, reference):
    """Get the stereo code of a bond, relative to the first other neighbor of its atoms, from that of RDKit."""
    if code == 1:
        return EITHER
    result = FIRST if code in (2, 4) else SECOND
    for i in range(2):
        atom, k = graph[3][bond, i], 0
        while neighbor(graph, atom, k) == graph[3][bond, 1 - i]:
            k += 1
        if neighbor(graph, atom, k) != reference[i]:
            result = 5 - result
    return result
