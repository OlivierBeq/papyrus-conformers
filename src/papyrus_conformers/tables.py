# -*- coding: utf-8 -*-

"""Tables and memory given to compiled code."""

import math
from functools import cache

import numpy as np

from papyrus_conformers.builder import RING_LENGTH, RING_TURN
from papyrus_conformers.forcefield import JITTER_SEED
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.trigonometry import cos_sin

LARGEST_RING = 30
# Number of 8-byte words to store minimized fragments in, and of fragments
WORDS = 1 << 22
FRAGMENTS = 1 << 16


@cache
def get_polygons(largest: int = LARGEST_RING) -> np.ndarray:
    """Get the 2D coordinates of regular polygons by number of vertices, up to one that may be beyond the usual ones."""
    result = np.full((largest + 1, largest + 1, 2), np.nan)
    for size in {*range(3, min(largest, LARGEST_RING) + 1), largest}:
        turn = RING_TURN / size
        radius = RING_LENGTH / math.sqrt((1.0 - cos_sin(turn)[0]) * 2.0)
        angle = turn + turn
        for i in range(size):
            cosine, sine = cos_sin(angle)
            result[size, i] = sine * radius, cosine * radius
            angle += turn
    return result


@cache
def _draw_jitter(atoms: int) -> np.ndarray:
    random = SubtractiveRandom(JITTER_SEED)
    return np.array([random.uniform(-0.0005, 0.0005) for _ in range(3 * atoms)])


def get_jitter(atoms: int) -> np.ndarray:
    """Get small displacements for at least some number of atoms."""
    return _draw_jitter(max(512, 1 << atoms.bit_length()))


@cache
def get_memory(is_fast: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Get the memory of the fragments minimized in one of the modes, see `engine.remember`."""
    slots = np.zeros(FRAGMENTS + 1, np.int64)
    slots[-1] = 1
    return slots, np.zeros(WORDS, np.int64)


@cache
def _first_state() -> np.ndarray:
    return pack_random(SubtractiveRandom())


def pack_random(random: SubtractiveRandom | None = None) -> np.ndarray:
    """Get the state of a random generator, a new one by default."""
    if random is None:
        return _first_state().copy()
    return np.array([*random._state, random._first, random._second], np.int64)


def unpack_random(state: np.ndarray, random: SubtractiveRandom) -> None:
    """Set the state of a random generator."""
    *random._state, random._first, random._second = state.tolist()
