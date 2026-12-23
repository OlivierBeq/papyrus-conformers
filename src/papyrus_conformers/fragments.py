# -*- coding: utf-8 -*-

"""Division of molecules into chains and ring systems, and coordinates of these fragments."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolTransforms

# Elements kept as they are when capping a fragment, others become carbons
CAP_ELEMENTS = {5, 6, 7, 8, 14, 15, 16, 34}

# Conformers sampled for non-aromatic ring systems, the most stable one is kept
RING_CONFORMERS = 8


class ConformerGenerationError(ValueError):
    """Raised when no 3D coordinates can be generated for a molecule."""


@dataclass
class Fragment:
    """Chain or ring system of a molecule.

    :param mol: fragment capped with its neighboring atoms
    :param atoms: atom indices of the fragment in the parent molecule
    :param index: map of parent atom indices, neighbors included, to fragment atom indices
    :param is_ring: is the fragment a ring system
    :param coords: 3D coordinates of the atoms of the capped fragment
    """

    mol: Chem.Mol
    atoms: list[int]
    index: dict[int, int]
    is_ring: bool
    coords: np.ndarray | None = None


def ring_system_atoms(mol: Chem.Mol) -> set[int]:
    """Get the atoms in rings or linked to rings by anything but single bonds."""
    atoms = {atom.GetIdx() for atom in mol.GetAtoms() if atom.IsInRing()}
    stack = list(atoms)
    while stack:
        for bond in mol.GetAtomWithIdx(stack.pop()).GetBonds():
            if bond.GetBondType() == Chem.BondType.SINGLE:
                continue
            for idx in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()):
                if idx not in atoms:
                    atoms.add(idx)
                    stack.append(idx)
    return atoms


def find_cut_bonds(mol: Chem.Mol) -> list[tuple[int, int]]:
    """Get the bonds separating ring systems from chains and from each other.

    Terminal atoms (e.g. halogens, methyls) stay with the ring system they are attached to.
    """
    ring_atoms = ring_system_atoms(mol)
    cuts = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        if begin.GetIdx() not in ring_atoms and end.GetIdx() not in ring_atoms:
            continue
        if all(sum(nbr.GetAtomicNum() > 1 for nbr in atom.GetNeighbors()) > 1 for atom in (begin, end)):
            cuts.append((begin.GetIdx(), end.GetIdx()))
    return cuts


def split_molecule(mol: Chem.Mol) -> tuple[list[Fragment], list[tuple[int, int]]]:
    """Divide a molecule into chains and ring systems.

    :param mol: sanitized molecule with explicit hydrogens
    :return: the fragments and the bonds (pairs of atom indices) joining them
    """
    cuts = find_cut_bonds(mol)
    neighbors = defaultdict(list)
    for begin, end in cuts:
        neighbors[begin].append(end)
        neighbors[end].append(begin)
    pieces = Chem.RWMol(mol)
    for begin, end in cuts:
        pieces.RemoveBond(begin, end)
    fragments = []
    for atoms in Chem.GetMolFrags(pieces):
        caps = [cap for atom in atoms for cap in neighbors[atom]]
        fragments.append(_extract_fragment(mol, list(atoms), caps))
    return fragments, cuts


def _extract_fragment(mol: Chem.Mol, atoms: list[int], caps: list[int]) -> Fragment:
    """Copy atoms and their capping neighbors to a new molecule."""
    frag = Chem.RWMol()
    index = {}
    for idx in atoms:
        atom = Chem.Atom(mol.GetAtomWithIdx(idx))
        atom.SetNoImplicit(True)
        index[idx] = frag.AddAtom(atom)
    for idx in caps:
        number = mol.GetAtomWithIdx(idx).GetAtomicNum()
        index[idx] = frag.AddAtom(Chem.Atom(number if number in CAP_ELEMENTS else 6))
    core = set(atoms)
    stereo = []
    # Bonds are added in their original order for chiral tags to remain valid
    for bond in _ordered_bonds(mol, core):
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        frag.AddBond(index[begin], index[end], bond.GetBondType())
        new_bond = frag.GetBondBetweenAtoms(index[begin], index[end])
        new_bond.SetIsAromatic(bond.GetIsAromatic())
        is_trans = double_bond_is_trans(bond)
        if is_trans is not None:
            stereo.append((index[begin], index[end], [index[i] for i in bond.GetStereoAtoms()], is_trans))
    for begin, end, stereo_atoms, is_trans in stereo:
        new_bond = frag.GetBondBetweenAtoms(begin, end)
        new_bond.SetStereoAtoms(*stereo_atoms)
        new_bond.SetStereo(Chem.BondStereo.STEREOTRANS if is_trans else Chem.BondStereo.STEREOCIS)
    tags = [atom.GetChiralTag() for atom in frag.GetAtoms()]
    try:
        Chem.SanitizeMol(frag)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not process a fragment: {e}") from e
    for atom, tag in zip(frag.GetAtoms(), tags, strict=True):
        atom.SetChiralTag(tag)
    is_ring = any(mol.GetAtomWithIdx(idx).IsInRing() for idx in atoms)
    return Fragment(Chem.AddHs(frag), atoms, index, is_ring)


def _ordered_bonds(mol: Chem.Mol, core: set[int]) -> list[Chem.Bond]:
    """Get the bonds involving core atoms, by increasing index."""
    return [bond for bond in mol.GetBonds() if bond.GetBeginAtomIdx() in core or bond.GetEndAtomIdx() in core]


def double_bond_is_trans(bond: Chem.Bond) -> bool | None:
    """Tell if the stereo atoms of a double bond are trans, None if its stereo is not specified."""
    if len(bond.GetStereoAtoms()) != 2:
        return None
    if bond.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
        return True
    if bond.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
        return False
    return None


def embed_fragment(fragment: Fragment, seed: int) -> None:
    """Generate the 3D coordinates of a fragment.

    :param fragment: fragment to set the coordinates of
    :param seed: random seed
    """
    mol = fragment.mol
    flexible = fragment.is_ring and any(atom.IsInRing() and not atom.GetIsAromatic() for atom in mol.GetAtoms())
    count = RING_CONFORMERS if flexible else 1
    # ETDG does not force rings to be flat, which some fused and caged ones cannot be
    for params, random_coords in ((rdDistGeom.ETKDGv3(), False), (rdDistGeom.ETDG(), False), (rdDistGeom.ETDG(), True)):
        params.randomSeed = seed
        params.useSmallRingTorsions = True
        params.useRandomCoords = random_coords
        params.maxIterations = 30
        conf_ids = list(rdDistGeom.EmbedMultipleConfs(mol, count, params))
        if conf_ids:
            break
    else:
        raise ConformerGenerationError(f"Could not generate coordinates for fragment {Chem.MolToSmiles(mol)}")
    conf_id = conf_ids[0]
    if len(conf_ids) > 1:
        energies = minimize(mol, max_iterations=200)
        if energies is not None:
            conf_id = min(zip(energies, conf_ids, strict=True))[1]
    conformer = mol.GetConformer(conf_id)
    if not fragment.is_ring:
        _extend_chain(mol, conformer)
    fragment.coords = conformer.GetPositions()


def _extend_chain(mol: Chem.Mol, conformer: Chem.Conformer) -> None:
    """Set the torsions along unbranched saturated parts of a chain to 180 degrees."""
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        ends = []
        for atom, other in ((bond.GetBeginAtom(), bond.GetEndAtom()), (bond.GetEndAtom(), bond.GetBeginAtom())):
            heavy = [
                nbr.GetIdx() for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() > 1 and nbr.GetIdx() != other.GetIdx()
            ]
            if atom.GetHybridization() == Chem.HybridizationType.SP3 and len(heavy) == 1:
                ends.append((heavy[0], atom.GetIdx()))
        if len(ends) == 2:
            (i, j), (m, k) = ends
            rdMolTransforms.SetDihedralDeg(conformer, i, j, k, m, 180.0)


def minimize(mol: Chem.Mol, max_iterations: int) -> list[float] | None:
    """Minimize the energy of all conformers of a molecule with MMFF94s, or UFF if atom types are missing.

    :param mol: molecule with explicit hydrogens, modified in place
    :param max_iterations: maximum number of minimization cycles
    :return: the energies, or None if neither force field supports the molecule
    """
    if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
        results = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(mol, maxIters=max_iterations, mmffVariant="MMFF94s")
    elif rdForceFieldHelpers.UFFHasAllMoleculeParams(mol):
        results = rdForceFieldHelpers.UFFOptimizeMoleculeConfs(mol, maxIters=max_iterations)
    else:
        return None
    return [energy for _, energy in results]
