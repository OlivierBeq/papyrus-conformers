# -*- coding: utf-8 -*-

"""Generation of the 3D coordinates of molecules."""

import numpy as np
from rdkit import Chem

from papyrus_conformers.builder import Builder
from papyrus_conformers.conversion import (
    ConformerGenerationError,
    check_molecule,
    remove_hydrogens,
    set_coordinates,
)
from papyrus_conformers.engine import generate, relax
from papyrus_conformers.finishing import finish
from papyrus_conformers.graph import Graph
from papyrus_conformers.hydrogens import locate_hydrogens
from papyrus_conformers.perception import Perception, smallest_ring_sizes
from papyrus_conformers.reader import read_graph
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.tables import get_jitter, get_memory, get_polygons, pack_random, unpack_random


def generate_3d(
    mol: Chem.Mol, add_hs: bool = False, random: SubtractiveRandom | None = None, use_hs: bool = False,
) -> Chem.Mol:
    """Calculate the 3D coordinates of a molecule, discarding any existing 2D or 3D coordinates.

    The molecule is divided into chains and ring systems, 3D coordinates are generated for each of these fragments
    and put together, then a few cycles of energy minimization remove bumps.

    The same molecule, with the same order of atoms and bonds, always gets the same coordinates.

    :param mol: molecule to generate the coordinates of, left untouched
    :param add_hs: should the hydrogens added for the calculation be kept in the returned molecule
    :param random: generator to share between molecules, only used by atoms with more than 4 neighbors, a new one by
        default
    :param use_hs: should hydrogens start from their positions in the input, those missing being placed around it;
        the orientation of some groups, such as N-methylamines, depends on them
    :return: a copy of the molecule with a single 3D conformer
    :raises ConformerGenerationError: if the molecule is not valid or its coordinates cannot be generated
    """
    check_molecule(mol)
    graph = read_graph(mol)
    if use_hs:
        locate_hydrogens(graph, mol)
    state, jitter, memory = pack_random(random), get_jitter(len(graph[1])), get_memory()
    missing = generate(graph, get_polygons(), jitter, state, memory)
    while missing:
        missing = generate(graph, get_polygons(missing), jitter, state, memory)
    if random is not None:
        unpack_random(state, random)
    coords = graph[4]
    if not np.isfinite(coords).all():
        raise ConformerGenerationError("Coordinates are not finite")
    result = Chem.Mol(mol)
    if add_hs:
        result.UpdatePropertyCache(strict=False)
        result = Chem.AddHs(result)
    set_coordinates(result, coords)
    return result


def minimize(mol: Chem.Mol, max_iterations: int = 1000) -> Chem.Mol:
    """Minimize the energy of a molecule from its 3D coordinates.

    Atoms are first slightly moved to break the symmetry, even without any iteration.

    :param mol: molecule with 3D coordinates and explicit hydrogens, left untouched
    :param max_iterations: maximum number of steps
    :return: a copy of the molecule with a single 3D conformer
    :raises ConformerGenerationError: if the molecule is not valid
    """
    check_molecule(mol)
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        raise ValueError("Cannot minimize a molecule without 3D coordinates")
    graph = read_graph(mol, has_configurations=False)
    locate_hydrogens(graph, mol)
    relax(graph, max_iterations, get_jitter(len(graph[1])))
    result = Chem.Mol(mol)
    set_coordinates(result, graph[4])
    return result


def build_coordinates(graph: Graph, random: SubtractiveRandom | None = None) -> None:
    """Set the coordinates of a graph with explicit hydrogens, as `engine.generate` does on compiled ones."""
    random = random or SubtractiveRandom()
    heavy = remove_hydrogens(graph)
    Builder(heavy, random).build()
    sizes = smallest_ring_sizes(graph, Perception(graph).rings)
    for atom, origin in enumerate(heavy.origin):
        graph.coords[origin] = heavy.coords[atom]
    finish(graph, sizes, random)
