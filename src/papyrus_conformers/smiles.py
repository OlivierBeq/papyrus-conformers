# -*- coding: utf-8 -*-

"""Reading of SMILES with the order of bonds and the Kekulé structure they are written with."""

import re

from rdkit import Chem

from papyrus_conformers.conversion import ConformerGenerationError

# Atoms, ring closures and branches
TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|[A-Za-z*])|(%\(\d+\)|%\d\d|\d)|([().])")
TETRAHEDRAL = (Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_TETRAHEDRAL_CW)
DIRECTIONS = (Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT)
FLAGS = Chem.SanitizeFlags
SANITIZE = FLAGS.SANITIZE_ALL ^ FLAGS.SANITIZE_SETAROMATICITY ^ FLAGS.SANITIZE_CLEANUP ^ FLAGS.SANITIZE_PROPERTIES


def read_smiles(smiles: str) -> Chem.Mol:
    """Read a SMILES, keeping what RDKit changes and coordinates depend on.

    Bonds are in the order of the SMILES, Kekulé structures are kept, and so are the configurations of double bonds
    with identical substituents.

    :param smiles: SMILES of the molecule
    :return: the molecule, without aromaticity unless atoms are in lowercase
    :raises ConformerGenerationError: if the SMILES is not valid
    """
    params = Chem.SmilesParserParams()
    params.sanitize = params.removeHs = params.parseName = params.allowCXSMILES = False
    parsed = Chem.MolFromSmiles(smiles.strip(), params)
    if parsed is None:
        raise ConformerGenerationError(f"Could not read the SMILES: {smiles}")
    mol = Chem.RWMol()
    for atom in parsed.GetAtoms():
        mol.AddAtom(atom)
    bonds, centers = _parse(smiles)
    for begin, end in bonds:
        mol.AddBond(begin, end, parsed.GetBondBetweenAtoms(begin, end).GetBondType())
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() in TETRAHEDRAL:
            atom.SetChiralTag(_chiral_tag(atom, *centers[atom.GetIdx()]))
    mol = mol.GetMol()
    try:
        Chem.SanitizeMol(mol, SANITIZE)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not sanitize the molecule: {e}") from e
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            _set_configuration(bond, parsed)
    return mol


def _parse(smiles: str) -> tuple[list[tuple[int, int]], list[tuple[str, bool, list[int]]]]:
    """Get the bonds of a SMILES in order, those closing rings coming with their last atom, and its atoms.

    Atoms are given by their text, if they start a fragment, and their neighbors in the order they are written.
    """
    bonds, atoms, branches, rings = [], [], [], {}
    previous = None
    for atom, ring, branch in TOKEN.findall(smiles.strip()):
        if atom:
            index = len(atoms)
            atoms.append((atom, previous is None, []))
            if previous is not None:
                bonds.append((previous, index))
                atoms[previous][2].append(index)
                atoms[index][2].append(previous)
            previous = index
        elif ring:
            ring, nbrs = int(ring.strip("%()")), atoms[previous][2]
            if ring in rings:
                other, position = rings.pop(ring)
                bonds.append((previous, other))
                nbrs.append(other)
                atoms[other][2][position] = previous
            else:
                rings[ring] = previous, len(nbrs)
                nbrs.append(-1)
        elif branch == "(":
            branches.append(previous)
        else:
            previous = branches.pop() if branch == ")" else None
    return bonds, atoms


def _chiral_tag(atom: Chem.Atom, text: str, is_first: bool, written: list[int]) -> Chem.ChiralType:
    """Get the configuration of an atom from its SMILES, RDKit being wrong for some sulfoniums."""
    ranks = [written.index(bond.GetOtherAtomIdx(atom.GetIdx())) for bond in atom.GetBonds()]
    swaps = sum(rank > other for i, rank in enumerate(ranks) for other in ranks[i:])
    # The hydrogen or lone pair comes before the neighbors of the first atom, and after the first one of others
    swaps += is_first and len(written) == 3
    return TETRAHEDRAL[(swaps + ("@@" in text or "TH2" in text)) % 2]


def _set_configuration(bond: Chem.Bond, parsed: Chem.Mol) -> None:
    """Set the configuration of a double bond from the directions of its neighbors."""
    ends = []
    for atom in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()):
        for other in parsed.GetAtomWithIdx(atom).GetBonds():
            if other.GetBondDir() in DIRECTIONS:
                is_up = (other.GetBondDir() == DIRECTIONS[0]) == (other.GetBeginAtomIdx() == atom)
                ends.append((other.GetOtherAtomIdx(atom), is_up))
                break
    if len(ends) == 2:
        (first, is_first_up), (second, is_second_up) = ends
        bond.SetStereoAtoms(first, second)
        is_cis = is_first_up == is_second_up
        bond.SetStereo(Chem.BondStereo.STEREOCIS if is_cis else Chem.BondStereo.STEREOTRANS)
