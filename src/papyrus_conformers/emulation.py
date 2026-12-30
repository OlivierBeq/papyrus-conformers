# -*- coding: utf-8 -*-

"""Functions of `vector` on NumPy arrays of 8 numbers in single precision, with the same roundings."""

import numpy as np

AXES = np.arange(3)


def fill_wide(x: float) -> np.float32:
    """Get a number that applies to a whole vector."""
    return np.float32(x)


def pack_wide(*values: float) -> np.ndarray:
    """Make a vector of 8 numbers."""
    return np.array(values, dtype=np.float32)


def load(array: np.ndarray, index: int) -> np.ndarray:
    """Read consecutive numbers of an array."""
    return array[index:index + 8].copy()


def store(array: np.ndarray, index: int, value: np.ndarray) -> None:
    """Write consecutive numbers of an array."""
    array[index:index + 8] = value


def unpack(a: np.ndarray) -> np.ndarray:
    """Get the numbers of a vector."""
    return np.broadcast_to(a, 8)


def largest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Get the largest numbers."""
    return np.where(a > b, a, b)


def smallest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Get the smallest numbers."""
    return np.where(a < b, a, b)


def where_less(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Take the first of two numbers where a is below b, else the second one."""
    return np.where(a < b, x, y)


def is_null(a: np.ndarray) -> bool:
    """Tell if all numbers are null."""
    return not a.any()


def add_up(a: np.ndarray) -> np.float32:
    """Get the sum of the numbers of a vector, added in the same order."""
    a = np.broadcast_to(a, 8)
    a = a[:4] + a[4:]
    a = a[:2] + a[2:]
    return a[0] + a[1]


def _rows(index: np.ndarray, at: int, step: int) -> np.ndarray:
    return index[at:at + 8 * step:step, None] + AXES


def gather(array: np.ndarray, index: np.ndarray, at: int, step: int) -> np.ndarray:
    """Read the first 3 numbers of 8 rows of 4, as 3 vectors."""
    return array[_rows(index, at, step)].T


def scatter(array: np.ndarray, index: np.ndarray, at: int, step: int, *values: np.ndarray) -> None:
    """Write 3 vectors to 8 rows of 4 numbers."""
    array[_rows(index, at, step)] = np.stack(values, axis=1)


def scatter_add(array: np.ndarray, index: np.ndarray, at: int, step: int, *values: np.ndarray) -> None:
    """Add 3 vectors to 8 rows of 4 numbers, one row after the other as some may be the same."""
    np.add.at(array, _rows(index, at, step), np.stack(values, axis=1))


FUNCTIONS = {
    function.__name__: function
    for function in (
        add_up, fill_wide, gather, is_null, largest, load, pack_wide, scatter, scatter_add, smallest, store, unpack,
        where_less,
    )
} | {"square_root": np.sqrt}
