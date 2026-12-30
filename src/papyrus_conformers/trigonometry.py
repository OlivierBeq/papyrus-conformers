# -*- coding: utf-8 -*-

"""Trigonometry, as the last bit of angles changes the coordinates of flexible rings."""

import ctypes
import math
from collections.abc import Callable
from decimal import Decimal, localcontext
from importlib.metadata import PackageNotFoundError, files
from pathlib import Path
from typing import Any

import llvmlite.binding
import numba
import numpy as np

from papyrus_conformers.caching import cached_njit

# Later versions of the library do not have the same rounding errors
INTEL_PACKAGE = "icc_rt"
INTEL_LIBRARIES = "libmmd.dll", "libimf.so"
STEPS = 64
SPLITTER = 134217729.0
SIGNATURE = numba.float64(numba.float64)


def _series(angle: Decimal, start: int) -> Decimal:
    """Sum the Taylor series of the cosine (starting at 0) or sine (starting at 1)."""
    term = value = angle if start else Decimal(1)
    n = start
    while abs(term) > Decimal(10) ** -45:
        term = -term * angle * angle / ((n + 1) * (n + 2))
        n += 2
        value += term
    return value


def _table() -> np.ndarray:
    """Tabulate the cosine and sine of multiples of 1/64 up to pi, each as the sum of two numbers."""
    rows = []
    with localcontext() as context:
        context.prec = 50
        for k in range(math.ceil(math.pi * STEPS) + 1):
            values = [_series(Decimal(k) / STEPS, start) for start in (0, 1)]
            rows.append([part for value in values for part in (float(value), float(value - Decimal(float(value))))])
    return np.array(rows)


TABLE = _table()


@cached_njit()
def _product(a, b):
    """Multiply two numbers and get the rounding error."""
    p = a * b
    t = SPLITTER * a
    ah = t - (t - a)
    al = a - ah
    t = SPLITTER * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@cached_njit()
def _add(a, b):
    """Add two numbers and get the rounding error."""
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


@cached_njit()
def _reduce(x):
    """Get the closest tabulated angle and small terms of the series around it."""
    k = int(x * STEPS + 0.5)
    r = x - k / STEPS
    r2 = r * r
    return k, r, r2 * (-0.5 + r2 * (1.0 / 24.0 - r2 / 720.0)), r * r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 - r2 / 5040.0))


@cached_njit()
def rounded_sine(x):
    """Get the correctly rounded sine of an angle between 0 and pi."""
    if x < 0.05 or x > 3.09:
        return math.sin(x)
    k, r, dc, ds = _reduce(x)
    c, cl, s, sl = TABLE[k]
    p, e = _product(c, r)
    h, f = _add(s, p)
    return h + (f + (e + sl + cl * r + s * dc + c * ds))


@cached_njit()
def rounded_arccosine(x):
    """Get the correctly rounded angle between 0 and pi of a cosine."""
    y = math.acos(x)
    if y < 0.05 or y > 3.09:
        return y
    k, r, dc, ds = _reduce(y)
    c, cl, s, sl = TABLE[k]
    p, e = _product(-s, r)
    h, f = _add(c, -x)
    h, g = _add(h, p)
    return y + (h + (f + g + e + cl - sl * r + c * dc - s * ds)) / math.sin(y)


def load_intel() -> ctypes.CDLL | None:
    """Load the maths library of Intel, None if it is not installed."""
    try:
        paths = [path for path in files(INTEL_PACKAGE) or [] if path.name in INTEL_LIBRARIES]
        return ctypes.CDLL(str(Path(paths[0].locate()).resolve())) if paths else None
    except (PackageNotFoundError, OSError):
        return None


INTEL = load_intel()


def cos_sin(angle: float) -> tuple[float, float]:
    """Get the cosine and sine of an angle, correctly rounded without the library of Intel."""
    if INTEL is None:
        with localcontext() as context:
            context.prec = 50
            return float(_series(Decimal(angle), 0)), float(_series(Decimal(angle), 1))
    # Its errors are not those of its separate functions
    sine, cosine = ctypes.c_double(), ctypes.c_double()
    INTEL.sincos(ctypes.c_double(angle), ctypes.byref(sine), ctypes.byref(cosine))
    return cosine.value, sine.value


INTEL_FUNCTIONS = {"sine": "sin", "arccosine": "acos"}
_callbacks: dict[str, Any] = {}


def get_intel(name: str) -> Callable[[float], float] | None:
    """Get a function of the library of Intel, None if it is not installed."""
    if INTEL is None:
        return None
    return ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)((INTEL_FUNCTIONS[name], INTEL))


def _register(symbol: str, name: str, rounded) -> numba.types.ExternalFunction:
    """Give a fixed name to a function, so that compiled code can be cached whichever library is used."""
    if INTEL is None:
        _callbacks[symbol] = numba.cfunc(SIGNATURE, cache=True)(rounded.py_func)
        address = _callbacks[symbol].address
    else:
        address = ctypes.cast(getattr(INTEL, INTEL_FUNCTIONS[name]), ctypes.c_void_p).value
    llvmlite.binding.add_symbol(symbol, address)
    return numba.types.ExternalFunction(symbol, SIGNATURE)


_sine = _register("papyrus_conformers_sine", "sine", rounded_sine)
_arccosine = _register("papyrus_conformers_arccosine", "arccosine", rounded_arccosine)


@cached_njit()
def sine(x):
    """Get the sine of an angle between 0 and pi."""
    return _sine(x)


@cached_njit()
def arccosine(x):
    """Get the angle between 0 and pi of a cosine."""
    return _arccosine(x)
