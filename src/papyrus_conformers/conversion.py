# -*- coding: utf-8 -*-

"""Conversion of RDKit molecules to graphs."""

from rdkit import Chem
from rdkit.Geometry import Point3D

from papyrus_conformers.elements import TEMPLATE
from papyrus_conformers.geometry import Point, double_bond_code
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, Graph, estimate_implicit_hydrogens

ATOM_STEREO = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: FIRST, Chem.ChiralType.CHI_TETRAHEDRAL_CCW: SECOND}
BOND_STEREO = {
    Chem.BondStereo.STEREOANY: EITHER,
    Chem.BondStereo.STEREOZ: FIRST,
    Chem.BondStereo.STEREOCIS: FIRST,
    Chem.BondStereo.STEREOE: SECOND,
    Chem.BondStereo.STEREOTRANS: SECOND,
}
BOND_ORDER = {Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
UNKNOWN_PARITY = 3


class ConformerGenerationError(ValueError):
    """Raised when the coordinates of a molecule cannot be generated."""


def check_molecule(mol: Chem.Mol | None) -> None:
    """Raise an error if a molecule has no atoms."""
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot generate the coordinates of an empty molecule")


def set_coordinates(mol: Chem.Mol, coords: list[Point], is_3d: bool = True) -> None:
    """Replace the conformers of a molecule by a single one."""
    mol.RemoveAllConformers()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(is_3d)
    # Added hydrogens come last, hence atoms of the original molecule keep their indices
    for atom in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(atom, Point3D(*coords[atom]))
    mol.AddConformer(conformer, assignId=True)


def convert(mol: Chem.Mol) -> Graph:
    """Convert a molecule to a graph with explicit hydrogens, those that are added coming last."""
    original, mol = mol, Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not sanitize the molecule: {e}") from e
    # Bond orders and charges are kept as they were given, as they change the coordinates
    if any(bond.GetIsAromatic() for bond in original.GetBonds()):
        original = Chem.Mol(mol)
        Chem.Kekulize(original, clearAromaticFlags=True)
    Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
    unknown = {
        info.centeredOn
        for info in Chem.FindPotentialStereo(mol, cleanIt=False)
        if info.type == Chem.StereoType.Atom_Tetrahedral and info.specified == Chem.StereoSpecified.Unknown
    }
    # Or marked as such in a mol block
    unknown.update(atom.GetIdx() for atom in mol.GetAtoms() if _parity(atom) == UNKNOWN_PARITY)
    points = mol.GetConformer().GetPositions().tolist() if mol.GetNumConformers() else []
    mol = Chem.AddHs(mol)
    graph = Graph()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() >= TEMPLATE:
            raise ConformerGenerationError(f"Element {atom.GetSymbol()} is not supported")
        # Two unpaired electrons are described as a triplet
        radical = {0: 0, 1: 2}.get(atom.GetNumRadicalElectrons(), 3)
        index = atom.GetIdx()
        charge = original.GetAtomWithIdx(index).GetFormalCharge() if index < original.GetNumAtoms() else 0
        stereo = EITHER if index in unknown else ATOM_STEREO.get(atom.GetChiralTag(), NO_STEREO)
        graph.add_atom(
            atom.GetAtomicNum(), charge, radical, atom.GetIsotope(), stereo, origin=index,
        )
    for index, bond in enumerate(mol.GetBonds()):
        given = original.GetBondWithIdx(index) if index < original.GetNumBonds() else bond
        graph.add_bond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), BOND_ORDER.get(given.GetBondType(), 1))
    for bond in mol.GetBonds():
        graph.bond_stereo[bond.GetIdx()] = _bond_stereo(graph, bond, points)
    return graph


def _parity(atom: Chem.Atom) -> int:
    """Get the parity of an atom in the mol block it was read from."""
    return atom.GetIntProp("molParity") if atom.HasProp("molParity") else 0


def _bond_stereo(graph: Graph, bond: Chem.Bond, points: list[Point]) -> int:
    """Get the stereo code of a bond, relative to the first other neighbor of its atoms."""
    code = BOND_STEREO.get(bond.GetStereo(), NO_STEREO)
    if code == NO_STEREO and points and _can_be_drawn(graph, bond.GetIdx()):
        # Bonds with identical substituents are kept as they were drawn
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        first = next((nbr for nbr in graph.neighbors(start) if nbr != end), None)
        second = next((nbr for nbr in graph.neighbors(end) if nbr != start), None)
        if first is not None and second is not None and max(first, second) < len(points):
            return double_bond_code(*(points[atom] for atom in (first, start, end, second)))
    if code in (FIRST, SECOND):
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for atom, other, reference in zip((first, second), (second, first), bond.GetStereoAtoms(), strict=True):
            if next(nbr for nbr in graph.neighbors(atom) if nbr != other) != reference:
                code = 5 - code
    return code


def _can_be_drawn(graph: Graph, bond: int) -> bool:
    """Tell if a double bond may have a configuration, unlike those of cumulenes and sulfoximines."""
    return graph.order[bond] == 2 and all(
        graph.degree(atom) < 4
        and graph.stereo[atom] == NO_STEREO
        and all(graph.order[other] == 1 for other in graph.bonds[atom] if other != bond)
        for atom in graph.ends[bond]
    )


def remove_hydrogens(graph: Graph) -> Graph:
    """Get the graph without the hydrogens bonded to a single heavier atom."""
    removed = {
        atom
        for atom in range(len(graph))
        if graph.is_hydrogen(atom)
        and graph.degree(atom) == 1
        and not graph.is_hydrogen(graph.neighbors(atom)[0])
    }
    result = graph.subgraph(
        [atom for atom in range(len(graph)) if atom not in removed],
        [bond for bond, ends in enumerate(graph.ends) if removed.isdisjoint(ends)],
    )
    for atom, origin in enumerate(result.origin):
        nbrs = graph.neighbors(origin)
        if graph.stereo[origin] in (FIRST, SECOND) and _follow_hydrogens(nbrs, removed) % 2:
            result.stereo[atom] = 5 - result.stereo[atom]
        result.implicit[atom] = estimate_implicit_hydrogens(result, atom)
    for bond, (first, second) in enumerate(result.ends):
        if result.bond_stereo[bond] not in (FIRST, SECOND):
            continue
        for atom, other in ((first, second), (second, first)):
            nbrs = [nbr for nbr in graph.neighbors(result.origin[atom]) if nbr != result.origin[other]]
            if nbrs[0] in removed and any(nbr not in removed for nbr in nbrs):
                result.bond_stereo[bond] = 5 - result.bond_stereo[bond]
    return result


def _follow_hydrogens(neighbors: list[int], hydrogens: set[int]) -> int:
    """Count the pairs of neighbors in which a hydrogen comes first."""
    return sum(
        nbr in hydrogens and other not in hydrogens for i, nbr in enumerate(neighbors) for other in neighbors[i:]
    )
