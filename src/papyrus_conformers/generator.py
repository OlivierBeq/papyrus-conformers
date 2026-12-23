# -*- coding: utf-8 -*-

"""Generation of the 3D coordinates of molecules."""

import logging

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from rdkit.Geometry import Point3D

from papyrus_conformers.assembly import assemble, count_stretched_bonds, separate_components
from papyrus_conformers.fragments import (
    ConformerGenerationError,
    double_bond_is_trans,
    embed_fragment,
    minimize,
    split_molecule,
)

logger = logging.getLogger(__name__)

CHIRAL_TAGS = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)


def generate_3d(
    mol: Chem.Mol,
    add_hs: bool = False,
    max_iterations: int = 200,
    seed: int = 42,
    max_attempts: int = 5,
) -> Chem.Mol:
    """Calculate the 3D coordinates of a molecule, discarding any existing 2D or 3D coordinates.

    The molecule is divided into chains and ring systems, 3D coordinates are generated for each of these fragments
    and put together, then a few cycles of energy minimization remove bumps.

    Specified stereocenters and double bonds are respected, unspecified ones get an arbitrary configuration.

    :param mol: molecule to generate the coordinates of, left untouched
    :param add_hs: should the hydrogens added for the calculation be kept in the returned molecule
    :param max_iterations: maximum number of energy minimization cycles, 0 to skip the minimization
    :param seed: random seed, the same seed always gives the same coordinates
    :param max_attempts: number of seeds to try before giving up
    :return: a copy of the molecule with a single 3D conformer
    :raises ConformerGenerationError: if no coordinates respecting the stereochemistry can be generated
    """
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot generate the coordinates of an empty molecule")
    if max_iterations < 0 or max_attempts < 1 or seed < 0:
        raise ValueError("max_iterations and seed must be positive or null, and max_attempts at least 1")
    work = _prepare(mol)
    coords, fewest, error = None, np.inf, None
    for attempt in range(max_attempts):
        try:
            candidate = _build(work, max_iterations, seed + attempt)
        except ConformerGenerationError as e:
            logger.debug("Attempt %d failed: %s", attempt + 1, e)
            error = e
            continue
        stretched = count_stretched_bonds(work, candidate)
        if stretched < fewest:
            coords, fewest = candidate, stretched
        if stretched == 0:
            break
    if coords is None:
        raise ConformerGenerationError(f"No valid coordinates after {max_attempts} attempts: {error}") from error
    result = Chem.AddHs(mol) if add_hs else Chem.Mol(mol)
    result.RemoveAllConformers()
    # Added hydrogens come last, hence atoms of the original molecule keep their indices
    result.AddConformer(_make_conformer(coords[: result.GetNumAtoms()]), assignId=True)
    return result


def _prepare(mol: Chem.Mol) -> Chem.Mol:
    """Get a sanitized copy of a molecule with explicit hydrogens and no coordinates."""
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    try:
        Chem.SanitizeMol(work)
    except Chem.MolSanitizeException as e:
        raise ConformerGenerationError(f"Could not sanitize the molecule: {e}") from e
    Chem.AssignStereochemistry(work, cleanIt=True, force=True)
    return Chem.AddHs(work)


def _build(work: Chem.Mol, max_iterations: int, seed: int) -> np.ndarray:
    """Generate, assemble and minimize the coordinates of all atoms."""
    fragments, cuts = split_molecule(work)
    for fragment in fragments:
        embed_fragment(fragment, seed)
    coords = assemble(work, fragments, cuts)
    built = Chem.Mol(work)
    built.AddConformer(_make_conformer(coords), assignId=True)
    if max_iterations > 0 and minimize(built, max_iterations) is None:
        logger.warning("No force field parameters for %s, skipping minimization", Chem.MolToSmiles(work))
    coords = built.GetConformer().GetPositions()
    if not np.isfinite(coords).all():
        raise ConformerGenerationError("Coordinates are not finite")
    if not _has_same_stereo(work, built):
        raise ConformerGenerationError("Stereochemistry was not preserved")
    return separate_components(work, coords)


def _make_conformer(coords: np.ndarray) -> Chem.Conformer:
    """Create a 3D conformer from coordinates."""
    conformer = Chem.Conformer(len(coords))
    conformer.Set3D(True)
    for i, (x, y, z) in enumerate(coords.tolist()):
        conformer.SetAtomPosition(i, Point3D(x, y, z))
    return conformer


def _has_same_stereo(expected: Chem.Mol, built: Chem.Mol) -> bool:
    """Check the coordinates against the specified stereocenters and double bonds."""
    observed = Chem.Mol(built)
    Chem.AssignAtomChiralTagsFromStructure(observed, replaceExistingTags=True)
    for atom, other in zip(expected.GetAtoms(), observed.GetAtoms(), strict=True):
        if atom.GetChiralTag() in CHIRAL_TAGS and atom.GetChiralTag() != other.GetChiralTag():
            return False
    conformer = built.GetConformer()
    for bond in expected.GetBonds():
        is_trans = double_bond_is_trans(bond)
        if is_trans is None:
            continue
        first, last = bond.GetStereoAtoms()
        angle = rdMolTransforms.GetDihedralDeg(conformer, first, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), last)
        if (abs(angle) > 90) != is_trans:
            return False
    return True
