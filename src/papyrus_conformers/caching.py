# -*- coding: utf-8 -*-

"""Compiled functions whose cache is renewed when any module of the package changes."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numba
import rdkit


def get_stamp(folder: Path) -> str:
    """Hash the modules of a folder and the version of RDKit, whose tables are part of compiled code."""
    digest = hashlib.sha256(rdkit.__version__.encode())
    for path in sorted(folder.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


STAMP = get_stamp(Path(__file__).parent)


def cached_njit(**options: Any) -> Callable:
    """Compile functions with Numba, which only checks the module they are in before using its cache."""

    def decorate(function: Callable) -> Callable:
        result = numba.njit(cache=True, **options)(function)
        result._cache._cache_file._source_stamp = STAMP
        return result

    return decorate
