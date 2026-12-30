# -*- coding: utf-8 -*-

"""Choice between compiled and Python code, compiling only when it takes less time than it saves."""

import time
from collections.abc import Callable, Iterable
from functools import cache
from types import FunctionType, ModuleType

import numpy as np
from numba import typeof, types
from numba.core.registry import cpu_target
from rdkit import Chem

from papyrus_conformers import engine, kernels, reader, trigonometry

# Number of molecules from which compiling the whole calculation, or only the kernels, is worth it
BATCH = 10_000
SMALL_BATCH = 8
# Time in seconds to compile the kernels
KERNEL_TIME = 1.5


def _array(kind: types.Type, dimensions: int, **options) -> types.Array:
    return types.Array(kind, dimensions, "C", **options)


INTEGERS, FLOATS = _array(types.int64, 1), _array(types.float64, 1)
TABLE = _array(types.int64, 2)
GRAPH = types.Tuple((INTEGERS, TABLE, TABLE, TABLE, _array(types.float64, 2)))
MEMORY = types.UniTuple(INTEGERS, 2)
ENTRIES = {
    "read": (reader.parse, (_array(types.uint8, 1, readonly=True), types.boolean)),
    "generate": (engine.generate, (GRAPH, _array(types.float64, 3), FLOATS, INTEGERS, MEMORY, types.boolean)),
    "locate": (engine.locate_hydrogens, (GRAPH, types.int64, types.boolean, INTEGERS)),
    "relax": (engine.relax, (GRAPH, types.int64, FLOATS, types.boolean)),
}

_interpreted_time = 0.0


@cache
def _is_cached(function: Callable, signature: tuple) -> bool:
    """Tell if a function was compiled by another process."""
    try:
        return function._cache.load_overload(signature, cpu_target.target_context) is not None
    except AttributeError:
        return False


def _is_ready(function: Callable, signature: tuple) -> bool:
    return bool(function.overloads) or _is_cached(function, signature)


def process(mol: Chem.Mol | Iterable[Chem.Mol | None], names: Iterable[str], function: Callable) -> Chem.Mol | list:
    """Apply a function to a molecule, or to many with None for those that fail.

    :param mol: molecule or molecules
    :param names: entries needed by the function if it is compiled
    :param function: takes a molecule and whether to use compiled code
    """
    global _interpreted_time
    is_compiled = all(_is_ready(*ENTRIES[name]) for name in names)
    if mol is None or isinstance(mol, Chem.Mol):
        return function(mol, is_compiled)
    mols, results = list(mol), []
    if len(mols) >= SMALL_BATCH:
        _interpreted_time = KERNEL_TIME
    for item in mols:
        try:
            results.append(function(item, is_compiled or len(mols) >= BATCH))
        except ValueError:
            results.append(None)
    return results


def _interpret(module: ModuleType) -> dict:
    """Get the content of a module with its functions not compiled."""
    content = dict(vars(module))
    for name, value in vars(module).items():
        if hasattr(value, "py_func"):
            content[name] = FunctionType(value.py_func.__code__, content)
    return content


@cache
def _interpreted_kernels() -> dict:
    content, functions = _interpret(kernels), _interpret(trigonometry)
    for name in ("sine", "arccosine"):
        content[name] = trigonometry.get_intel(name) or functions[f"rounded_{name}"]
    return content


def run_kernel(name: str, *args) -> float | int:
    """Run a function of `kernels`, compiled once it would have taken less time than was spent without."""
    global _interpreted_time
    function = getattr(kernels, name)
    if _interpreted_time >= KERNEL_TIME or _is_ready(function, tuple(map(typeof, args))):
        return function(*args)
    start = time.perf_counter()
    with np.errstate(all="ignore"):
        result = _interpreted_kernels()[name](*args)
    _interpreted_time += time.perf_counter() - start
    return result
