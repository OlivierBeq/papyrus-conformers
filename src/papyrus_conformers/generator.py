# -*- coding: utf-8 -*-

"""Generation of the 3D coordinates of molecules."""

import math

from rdkit import Chem
from rdkit.Geometry import Point3D

from papyrus_conformers.builder import Builder
from papyrus_conformers.conversion import ConformerGenerationError, convert, remove_hydrogens
from papyrus_conformers.finishing import finish
from papyrus_conformers.graph import Graph
from papyrus_conformers.perception import Perception, smallest_ring_sizes
from papyrus_conformers.rng import SubtractiveRandom


def generate_3d(mol: Chem.Mol, add_hs: bool = False, random: SubtractiveRandom | None = None) -> Chem.Mol:
    """Calculate the 3D coordinates of a molecule, discarding any existing 2D or 3D coordinates.

    The molecule is divided into chains and ring systems, 3D coordinates are generated for each of these fragments
    and put together, then a few cycles of energy minimization remove bumps.

    The same molecule, with the same order of atoms and bonds, always gets the same coordinates.

    :param mol: molecule to generate the coordinates of, left untouched
    :param add_hs: should the hydrogens added for the calculation be kept in the returned molecule
    :param random: generator to share between molecules, only used by atoms with more than 4 neighbors, a new one by
        default
    :return: a copy of the molecule with a single 3D conformer
    :raises ConformerGenerationError: if the molecule is not valid or its coordinates cannot be generated
    """
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot generate the coordinates of an empty molecule")
    graph = convert(mol)
    build_coordinates(graph, random)
    if not all(math.isfinite(value) for point in graph.coords for value in point):
        raise ConformerGenerationError("Coordinates are not finite")
    result = Chem.Mol(mol)
    if add_hs:
        result.UpdatePropertyCache(strict=False)
        result = Chem.AddHs(result)
    result.RemoveAllConformers()
    conformer = Chem.Conformer(result.GetNumAtoms())
    conformer.Set3D(True)
    # Added hydrogens come last, hence atoms of the original molecule keep their indices
    for atom in range(result.GetNumAtoms()):
        conformer.SetAtomPosition(atom, Point3D(*graph.coords[atom]))
    result.AddConformer(conformer, assignId=True)
    return result


def build_coordinates(graph: Graph, random: SubtractiveRandom | None = None) -> None:
    """Set the coordinates of a graph with explicit hydrogens."""
    random = random or SubtractiveRandom()
    heavy = remove_hydrogens(graph)
    Builder(heavy, random).build()
    sizes = smallest_ring_sizes(graph, Perception(graph).rings)
    for atom, origin in enumerate(heavy.origin):
        graph.coords[origin] = heavy.coords[atom]
        graph.hybrid[origin] = heavy.hybrid[atom]
    finish(graph, sizes, random)
