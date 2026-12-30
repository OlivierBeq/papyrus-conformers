# -*- coding: utf-8 -*-

"""Generation of 3D coordinates for molecules."""

from papyrus_conformers.compilation import precompile
from papyrus_conformers.conversion import ConformerGenerationError
from papyrus_conformers.generator import generate_3d, minimize
from papyrus_conformers.hydrogens import add_hydrogens
from papyrus_conformers.rng import SubtractiveRandom
from papyrus_conformers.smiles import read_smiles

__version__ = "0.1.0"

__all__ = [
    "ConformerGenerationError",
    "SubtractiveRandom",
    "add_hydrogens",
    "generate_3d",
    "minimize",
    "precompile",
    "read_smiles",
]
