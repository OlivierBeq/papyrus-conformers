# -*- coding: utf-8 -*-

"""Conversion of RDKit molecules to graphs."""

import numpy as np
from rdkit import Chem

from papyrus_conformers.elements import TEMPLATE
from papyrus_conformers.geometry import Point, can_have_configuration, double_bond_code, drawn_bond_code
from papyrus_conformers.graph import EITHER, FIRST, NO_STEREO, SECOND, Graph, estimate_implicit_hydrogens, is_metal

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
# Coordinates of mol blocks are multiples of this
PRECISION = 1e-4


class ConformerGenerationError(ValueError):
    """Raised when the coordinates of a molecule cannot be generated."""


def check_molecule(mol: Chem.Mol | None) -> None:
    """Raise an error if this is not a molecule with atoms."""
    if mol is not None and not isinstance(mol, Chem.Mol):
        raise TypeError(f"Expected an RDKit molecule, not {type(mol).__name__}")
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot generate the coordinates of an empty molecule")


def check_coordinates(coords: np.ndarray) -> None:
    """Raise an error if coordinates are not finite."""
    if not np.isfinite(coords).all():
        raise ConformerGenerationError("Coordinates are not finite")


def set_coordinates(mol: Chem.Mol, coords: np.ndarray, is_3d: bool = True) -> None:
    """Replace the conformers of a molecule by a single one."""
    mol.RemoveAllConformers()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(is_3d)
    # Added hydrogens come last, hence atoms of the original molecule keep their indices
    conformer.SetPositions(coords[: mol.GetNumAtoms()])
    mol.AddConformer(conformer, assignId=True)


def get_positions(mol: Chem.Mol) -> np.ndarray:
    """Get the coordinates of a molecule, rounded as in mol blocks if they come from one."""
    if not mol.GetNumConformers():
        return np.empty((0, 3))
    points = mol.GetConformer().GetPositions()
    restored = np.rint(points / PRECISION) * PRECISION
    return np.where(np.abs(restored - points) < 1e-9, restored, points)


def get_coordinates(mol: Chem.Mol) -> list[Point]:
    """Get the same coordinates as `get_positions`, as tuples."""
    return list(map(tuple, get_positions(mol).tolist()))


def convert(mol: Chem.Mol) -> Graph:
    """Convert a molecule to a graph with explicit hydrogens, those that are added coming last."""
    original, mol = mol, _sanitize(mol)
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
    points = get_coordinates(mol)
    if not any(value for point in points for value in point):
        # Mol block without coordinates
        points = []
    mol = Chem.AddHs(mol)
    graph = Graph()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() >= TEMPLATE:
            raise ConformerGenerationError(f"Element {atom.GetSymbol()} is not supported")
        # Two unpaired electrons are described as a triplet, single ones only change rings if read from a mol block
        radical = {0: 0, 1: 2 if mol.HasProp("_MolFileInfo") else 4}.get(atom.GetNumRadicalElectrons(), 3)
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


def _sanitize(mol: Chem.Mol) -> Chem.Mol:
    """Get a sanitized copy of a molecule, whatever the valence of its metals."""
    problems = Chem.DetectChemistryProblems(mol)
    has_metals = problems and all(
        problem.GetType() == "AtomValenceException"
        and is_metal(mol.GetAtomWithIdx(problem.GetAtomIdx()).GetAtomicNum())
        for problem in problems
    )
    flags = Chem.SanitizeFlags.SANITIZE_ALL
    mol = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol, flags ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES if has_metals else flags)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not sanitize the molecule: {e}") from e
    return mol


def _parity(atom: Chem.Atom) -> int:
    """Get the parity of an atom in the mol block it was read from."""
    return atom.GetIntProp("molParity") if atom.HasProp("molParity") else 0


def _bond_stereo(graph: Graph, bond: Chem.Bond, points: list[Point]) -> int:
    """Get the stereo code of a bond, relative to the first other neighbor of its atoms."""
    if _is_crossed(bond):
        return EITHER
    code, ends = BOND_STEREO.get(bond.GetStereo(), NO_STEREO), graph.ends[bond.GetIdx()]
    is_2d = bool(points) and not bond.GetOwningMol().GetConformer().Is3D()
    # Bonds of 2D mol blocks, and those with identical substituents, are kept as they were drawn
    if points and (code == NO_STEREO or (is_2d and bond.HasProp("_MolFileBondType"))):
        neighbors = [
            [nbr for nbr in graph.neighbors(atom) if nbr != other and nbr < len(points)]
            for atom, other in (ends, ends[::-1])
        ]
        if not can_have_configuration(graph, bond.GetIdx(), neighbors):
            return NO_STEREO
        if is_2d:
            return drawn_bond_code(points, ends, neighbors)
        return double_bond_code(*(points[atom] for atom in (neighbors[0][0], *ends, neighbors[1][0])))
    if code in (FIRST, SECOND):
        for atom, other, reference in zip(ends, ends[::-1], bond.GetStereoAtoms(), strict=True):
            if next(nbr for nbr in graph.neighbors(atom) if nbr != other) != reference:
                code = 5 - code
    return code


def _is_crossed(bond: Chem.Bond) -> bool:
    """Tell if a double bond is drawn crossed, which RDKit only keeps as a property of the mol block."""
    marks = (("_MolFileBondStereo", 3), ("_MolFileBondCfg", 2))
    return bond.GetBondType() == Chem.BondType.DOUBLE and (
        bond.GetBondDir() == Chem.BondDir.EITHERDOUBLE
        or any(bond.HasProp(name) and bond.GetIntProp(name) == value for name, value in marks)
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
