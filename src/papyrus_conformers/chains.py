# -*- coding: utf-8 -*-

"""Division of the acyclic parts of molecules into chains."""

from papyrus_conformers.graph import Graph
from papyrus_conformers.perception import Perception, connected_bonds
from papyrus_conformers.symmetry import initial_values


def find_chain_assemblies(graph: Graph, perception: Perception) -> list[list[list[int]]]:
    """Get the chains of each group of connected acyclic bonds, as lists of consecutive atoms."""
    ring_atoms = {atom for bond in perception.ring_bonds for atom in graph.ends[bond]}
    acyclic = set(range(len(graph.ends))) - perception.ring_bonds
    values = initial_values(graph)
    assemblies = [find_chains(graph, bonds, ring_atoms, values) for bonds in connected_bonds(graph, acyclic)]
    assemblies += [[[atom]] for atom in range(len(graph)) if not graph.bonds[atom]]
    return assemblies


def find_chains(graph: Graph, bonds: frozenset[int], ring_atoms: set[int], values: list[int]) -> list[list[int]]:
    """Peel the longest chains off a group of connected acyclic bonds, until all bonds are used."""
    remaining = set(bonds)
    used: set[int] = set()
    chains = []
    while remaining:
        barriers = ring_atoms | used
        reached = _reachable_bonds(graph, remaining, barriers)
        path = list(graph.ends[min(reached)])
        if len(reached) > 1:
            # The farthest atom from any other is an end of the longest chain
            for _ in range(2):
                path = _farthest_path(graph, path[-1], reached, ring_atoms, barriers, values)
        if path[0] > path[-1]:
            path.reverse()
        chains.append(path)
        used.update(path)
        remaining.difference_update(_path_bonds(graph, path))
    return chains


def _path_bonds(graph: Graph, path: list[int]) -> list[int]:
    return [graph.bond_between(first, second) for first, second in zip(path, path[1:], strict=False)]


def _reachable_bonds(graph: Graph, bonds: set[int], barriers: set[int]) -> set[int]:
    """Get the bonds connected to the first one without going through barriers."""
    reached = {min(bonds)}
    queue = list(reached)
    while queue:
        for atom in graph.ends[queue.pop()]:
            if atom not in barriers:
                new = [bond for bond in graph.bonds[atom] if bond in bonds and bond not in reached]
                reached.update(new)
                queue += new
    return reached


def _farthest_path(
    graph: Graph, start: int, bonds: set[int], ring_atoms: set[int], barriers: set[int], values: list[int],
) -> list[int]:
    """Get the path from an atom to the farthest end, those in rings coming first."""
    paths = {start: [start]}
    queue = [start]
    ends = []
    for atom in queue:
        if atom != start and (atom in barriers or sum(bond in bonds for bond in graph.bonds[atom]) == 1):
            ends.append(atom)
            continue
        for bond in graph.bonds[atom]:
            nbr = graph.other(bond, atom)
            if bond in bonds and nbr not in paths:
                paths[nbr] = [*paths[atom], nbr]
                queue.append(nbr)
    return paths[max(ends, key=lambda atom: (atom in ring_atoms, len(paths[atom]), values[atom]))]
