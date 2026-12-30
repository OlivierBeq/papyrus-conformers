# -*- coding: utf-8 -*-

"""Generation of the 3D coordinates of molecules."""

from collections.abc import Iterable

import numpy as np
from rdkit import Chem

from papyrus_conformers.builder import Builder
from papyrus_conformers.compilation import process
from papyrus_conformers.conversion import (
    ConformerGenerationError,
    check_coordinates,
    check_molecule,
    convert,
    remove_hydrogens,
    set_coordinates,
)
from papyrus_conformers.engine import generate, relax
from papyrus_conformers.finishing import finish
from papyrus_conformers.forcefield import ForceField
from papyrus_conformers.graph import Graph
from papyrus_conformers.hydrogens import locate_hydrogens
from papyrus_conformers.perception import Perception, smallest_ring_sizes
from papyrus_conformers.reader import read_graph
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.tables import get_jitter, get_memory, get_polygons, pack_random, unpack_random


def generate_3d(
    mol: Chem.Mol | Iterable[Chem.Mol], add_hs: bool = False, random: SubtractiveRandom | None = None,
    use_hs: bool = False, fast: bool = False,
) -> Chem.Mol | list[Chem.Mol | None]:
    """Calculate the 3D coordinates of a molecule, discarding any existing 2D or 3D coordinates.

    The molecule is divided into chains and ring systems, 3D coordinates are generated for each of these fragments
    and put together, then a few cycles of energy minimization remove bumps.

    The same molecule, with the same order of atoms and bonds, always gets the same coordinates.

    :param mol: molecule to generate the coordinates of, left untouched, or several ones
    :param add_hs: should the hydrogens added for the calculation be kept in the returned molecule
    :param random: generator to share between molecules, only used by atoms with more than 4 neighbors, a new one by
        default
    :param use_hs: should hydrogens start from their positions in the input, those missing being placed around it;
        the orientation of some groups, such as N-methylamines, depends on them
    :param fast: should energies be minimized in fewer steps, for other coordinates of the same quality
    :return: a copy of the molecule with a single 3D conformer, or a list of them with None for those that failed
    :raises ConformerGenerationError: if the only molecule is not valid or its coordinates cannot be generated
    """
    return process(
        mol, ["read", "generate", "locate"] if use_hs else ["read", "generate"],
        lambda item, is_compiled: _generate_3d(item, add_hs, random, use_hs, fast, is_compiled),
    )


def _generate_3d(
    mol: Chem.Mol, add_hs: bool, random: SubtractiveRandom | None, use_hs: bool, fast: bool, is_compiled: bool,
) -> Chem.Mol:
    check_molecule(mol)
    graph = read_graph(mol) if is_compiled else convert(mol)
    if use_hs:
        locate_hydrogens(graph, mol)
    if isinstance(graph, tuple):
        coords = _run_engine(graph, random, fast)
    else:
        try:
            build_coordinates(graph, random, fast)
        except (ArithmeticError, ValueError) as e:
            raise ConformerGenerationError("Coordinates are not finite") from e
        coords = np.array(graph.coords)
    check_coordinates(coords)
    result = Chem.Mol(mol)
    if add_hs:
        result.UpdatePropertyCache(strict=False)
        result = Chem.AddHs(result)
    set_coordinates(result, coords)
    return result


def _run_engine(graph: tuple, random: SubtractiveRandom | None, fast: bool) -> np.ndarray:
    """Set the coordinates of a compiled graph."""
    state, jitter, memory = pack_random(random), get_jitter(len(graph[1])), get_memory(fast)
    sizes: tuple[int, ...] = ()
    while missing := generate(graph, get_polygons(*sizes), jitter, state, memory, fast):
        sizes += (missing,)
    if random is not None:
        unpack_random(state, random)
    return graph[4]


def minimize(
    mol: Chem.Mol | Iterable[Chem.Mol], max_iterations: int = 1000, fast: bool = False,
) -> Chem.Mol | list[Chem.Mol | None]:
    """Minimize the energy of a molecule from its 3D coordinates.

    Atoms are first slightly moved to break the symmetry, even without any iteration.

    :param mol: molecule with 3D coordinates and explicit hydrogens, left untouched, or several ones
    :param max_iterations: maximum number of steps
    :param fast: should fewer steps be used, for other coordinates of similar energy
    :return: a copy of the molecule with a single 3D conformer, or a list of them with None for those that failed
    :raises ConformerGenerationError: if the only molecule is not valid or its coordinates are not finite
    """
    return process(
        mol, ["read", "locate", "relax"],
        lambda item, is_compiled: _minimize(item, max_iterations, fast, is_compiled),
    )


def _minimize(mol: Chem.Mol, max_iterations: int, fast: bool, is_compiled: bool) -> Chem.Mol:
    check_molecule(mol)
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        raise ValueError("Cannot minimize a molecule without 3D coordinates")
    graph = read_graph(mol, has_configurations=False) if is_compiled else convert(mol)
    locate_hydrogens(graph, mol)
    if isinstance(graph, tuple):
        relax(graph, max_iterations, get_jitter(len(graph[1])), fast)
        coords = graph[4]
    else:
        try:
            ForceField(graph).minimize(max_iterations, fast=fast)
        except (ArithmeticError, ValueError) as e:
            raise ConformerGenerationError("Coordinates are not finite") from e
        coords = np.array(graph.coords)
    check_coordinates(coords)
    result = Chem.Mol(mol)
    set_coordinates(result, coords)
    return result


def build_coordinates(graph: Graph, random: SubtractiveRandom | None = None, fast: bool = False) -> None:
    """Set the coordinates of a graph with explicit hydrogens, as `engine.generate` does on compiled ones."""
    random = random or SubtractiveRandom()
    heavy = remove_hydrogens(graph)
    Builder(heavy, random, fast).build()
    sizes = smallest_ring_sizes(graph, Perception(graph).rings)
    for atom, origin in enumerate(heavy.origin):
        graph.coords[origin] = heavy.coords[atom]
    finish(graph, sizes, random, fast)
