# -*- coding: utf-8 -*-

"""Reading of SMILES with the order of bonds and the Kekulé structure they are written with."""

import re

from rdkit import Chem

from papyrus_conformers.conversion import ConformerGenerationError

# Atoms, ring closures and branches
TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|[A-Za-z*])|(%\(\d+\)|%\d\d|\d)|([().])")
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
    for begin, end in _bond_order(smiles):
        mol.AddBond(begin, end, parsed.GetBondBetweenAtoms(begin, end).GetBondType())
    for atom in parsed.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and _is_reordered(atom, mol):
            mol.GetAtomWithIdx(atom.GetIdx()).InvertChirality()
    mol = mol.GetMol()
    try:
        Chem.SanitizeMol(mol, SANITIZE)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not sanitize the molecule: {e}") from e
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            _set_configuration(bond, parsed)
    return mol


def _bond_order(smiles: str) -> list[tuple[int, int]]:
    """Get the atoms of bonds in the order of a SMILES, those closing rings coming with their last atom."""
    bonds, branches, rings = [], [], {}
    previous, count = None, 0
    for atom, ring, branch in TOKEN.findall(smiles.strip()):
        if atom:
            if previous is not None:
                bonds.append((previous, count))
            previous, count = count, count + 1
        elif ring:
            ring = int(ring.strip("%()"))
            if ring in rings:
                bonds.append((previous, rings.pop(ring)))
            else:
                rings[ring] = previous
        elif branch == "(":
            branches.append(previous)
        else:
            previous = branches.pop() if branch == ")" else None
    return bonds


def _is_reordered(atom: Chem.Atom, mol: Chem.Mol) -> bool:
    """Tell if an odd number of swaps separates the neighbors of an atom in two molecules."""
    before = [bond.GetOtherAtomIdx(atom.GetIdx()) for bond in atom.GetBonds()]
    after = [bond.GetOtherAtomIdx(atom.GetIdx()) for bond in mol.GetAtomWithIdx(atom.GetIdx()).GetBonds()]
    ranks = [before.index(nbr) for nbr in after]
    return sum(rank > other for i, rank in enumerate(ranks) for other in ranks[i:]) % 2 == 1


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
