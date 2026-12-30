<div align="center">

  # 🧊 papyrus-conformers

  [![PyPI version](https://img.shields.io/pypi/v/papyrus-conformers.svg)](https://pypi.org/project/papyrus-conformers/)
  [![Supported Python versions](https://img.shields.io/pypi/pyversions/papyrus-conformers.svg)](https://pypi.org/project/papyrus-conformers/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Tests](https://github.com/OlivierBeq/papyrus-conformers/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierBeq/papyrus-conformers/actions/workflows/ci.yml)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
</div>

Calculate the three-dimensional coordinates of [RDKit](https://www.rdkit.org/) molecules.

Each molecule is divided into chains and ring systems, 3D coordinates are generated for each fragment and put together, and a few cycles of energy minimization clean up the structure. Any original coordinates, either 2D or 3D, are discarded.

## ✨ Features

- 🧩 **Built from fragments**: chains and ring systems are laid out separately, then superposed onto one another.
- 🔁 **Deterministic**: the same molecule always gets the same coordinates, if its atoms and bonds are in the same order.
- 🧬 **Stereo aware**: the configurations of double bonds and tetrahedral stereocenters are corrected at the end.
- 💧 **Hydrogens**: they can be placed around existing 2D or 3D coordinates, with or without calculating new ones.
- 🔧 **Minimization**: any 3D structure can be minimized with the same force field.

## 📦 Installation

```bash
pip install papyrus-conformers
```

## 🛠 Requirements

- Python 3.11+
- [RDKit](https://www.rdkit.org/docs/Install.html)
- [NumPy](https://numpy.org/)
- [Numba](https://numba.pydata.org/)

They are installed automatically, and so is the maths library of Intel (proprietary, but free of charge) on 64-bit x86 Windows and Linux.

## 💡 Usage

### Quickstart

```python
from rdkit import Chem
from papyrus_conformers import generate_3d

mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
mol_3d = generate_3d(mol)

print(Chem.MolToMolBlock(mol_3d))
```

The first calculation takes a few seconds, as the energy functions are compiled. Following ones take milliseconds.

The input molecule is left untouched: a copy with a single 3D conformer is returned, with the same atoms in the same order.

### Hydrogens

Hydrogens are always considered in the calculation, but those that are implicit in the input are not returned. To keep them:

```python
mol_3d = generate_3d(mol, add_hs=True)
```

If the input has 2D or 3D coordinates, hydrogens can start from their positions in it, those that are missing being placed around it first. The orientation of some groups, such as N-methylamines, depends on them:

```python
mol_3d = generate_3d(mol, add_hs=True, use_hs=True)
```

Hydrogens can also be placed without calculating 3D coordinates:

```python
from papyrus_conformers import add_hydrogens

mol_hs = add_hydrogens(mol)
```

### SMILES

RDKit reorders the bonds of SMILES and changes their Kekulé structures, on which coordinates depend. To keep them as they are written:

```python
from papyrus_conformers import read_smiles

mol_3d = generate_3d(read_smiles("CC(=O)OC1C(C(=O)O)=CC=CC=1"), add_hs=True)
```

### Minimization

```python
from papyrus_conformers import minimize

mol_min = minimize(mol_3d)
```

### Many molecules

Molecules that cannot be processed raise a `ConformerGenerationError`:

```python
from papyrus_conformers import ConformerGenerationError

with Chem.SDMolSupplier("input.sdf") as supplier, Chem.SDWriter("output.sdf") as writer:
    for mol in supplier:
        if mol is None:
            continue
        try:
            writer.write(generate_3d(mol))
        except ConformerGenerationError as e:
            print(f"Skipped: {e}")
```

Atoms with more than 4 neighbors, e.g. in hexafluorophosphates, get random directions. Each molecule gets its own by default, whatever the ones processed before. To draw them one after the other for a whole file, share a generator:

```python
from papyrus_conformers import SubtractiveRandom

random = SubtractiveRandom()
mols_3d = [generate_3d(mol, random=random) for mol in mols]
```

## 📖 API

### `generate_3d(mol, add_hs=False, random=None, use_hs=False)`

| Parameter | Description |
|---|---|
| `mol` | RDKit molecule, with or without coordinates. |
| `add_hs` | Keep the hydrogens added for the calculation in the returned molecule. |
| `random` | `SubtractiveRandom` generator to share between molecules, a new one by default. |
| `use_hs` | Start from the hydrogens of the input, those that are missing being placed around its coordinates. Without coordinates, it changes nothing. |

Returns a copy of the molecule with a single 3D conformer.

Raises `ConformerGenerationError` (a `ValueError`) if the molecule cannot be sanitized, contains elements beyond lawrencium or if its coordinates cannot be generated, and `ValueError` for empty molecules.

### `read_smiles(smiles)`

Returns the molecule with its bonds in the order of the SMILES, its Kekulé structure, and the configurations of all double bonds with `/` and `\`, even those with identical substituents. Its aromaticity is not perceived: call `Chem.SanitizeMol` on the result for that. Raises `ConformerGenerationError` if the SMILES is not valid.

### `minimize(mol, max_iterations=1000)`

Returns a copy of the molecule, whose energy was minimized from its 3D coordinates. It needs explicit hydrogens. Atoms are first moved by at most 0.0005 angstroms along each axis, even with `max_iterations=0`. Raises `ValueError` without 3D coordinates.

### `add_hydrogens(mol)`

Returns a copy of the molecule with explicit hydrogens, placed around its 2D or 3D coordinates if it has any. Raises the same errors for invalid and empty molecules.

In 2D, hydrogens are 1 angstrom away from their atom, in a direction that depends on its other neighbors:

| Neighbors | Direction of hydrogens |
|---|---|
| None | To the right, then 120 degrees apart. |
| 1 | 120 degrees apart, the first one trans to the next atom, or straight opposite for linear atoms. |
| 2 | Opposite to both neighbors. In rings, two hydrogens are each opposite to one neighbor. |
| 3 | Between the two smallest neighbors, or between the two outer bonds of fused rings. |
| 4 or more | Random. |

In 3D, they are placed along the free directions of the atom, at the sum of the covalent radii. Hydrogens that are already explicit only move if others are added to the same atom.

## 🔬 How it works

1. **Preparation**: coordinates are discarded and hydrogens are set aside. Rings, aromaticity and hybridizations are perceived.
2. **Division**: the molecule is divided into ring systems, and the bonds outside of rings into chains, starting with those between two rings, then the longest.
3. **Fragment coordinates**: rings are laid out as regular polygons and chains as zigzags, both flat with bonds of 1.5 angstroms, and rings are minimized.
4. **Assembly**: fragments are superposed onto one another through their common atoms, first within each ring system and each group of chains, which are then minimized, then around the largest ring system. Missing neighbors are represented by placeholders.
5. **Hydrogens**: they are placed along the free directions around each atom.
6. **Cleaning**: if atoms are too close, the energy is minimized by at most 200 steps of steepest descent. Double bonds and stereocenters with the wrong configuration are then corrected, and the surroundings of the latter are minimized.

The force field has terms for bonds, angles, torsions, planarity and non-bonded atoms. Hydrogens of carbons that are not stereocenters are left out of it, and placed again at the end.

The components of salts and mixtures are laid side by side.

## 🚧 Limitations

- One conformer is generated, which is neither the global minimum nor a bioactive conformation.
- Stereochemistry is read from the molecule, not from its coordinates. RDKit's file parsers already assign it from the coordinates; otherwise call `Chem.AssignStereochemistryFrom3D` first. Only double bonds of 2D mol blocks, and those without stereochemistry, are kept as they were drawn, which may differ from RDKit if both substituents of an atom are on the same side of the bond.
- Another order of atoms or bonds, or another Kekulé structure, may give another conformer. To keep the bond orders of a file, read it with `sanitize=False`.
- Coordinates may differ without the maths library of Intel, e.g. on macOS, as the minimization is sensitive to rounding errors.
- Mol blocks without coordinates do not tell the configurations of double bonds. To keep them, start from the SMILES or set the stereo of the bonds.
- The configurations of some phosphorus and sulfur stereocenters are not reliable: those of acids, such as `P(=O)(O)`, and of sulfoniums.
- Unspecified stereocenters and double bonds get an arbitrary configuration.
- Configurations are not guaranteed in strained ring systems.
- Bonds may be stretched in cages such as cubane, and in some spiro and fused rings of macrocycles.
- The configuration of atropisomers and of non-tetrahedral metal centers is not enforced.

## 📚 Learn more

- [papyrus-tautomers](https://github.com/OlivierBeq/papyrus-tautomers), to enumerate and canonicalize tautomers.
- [Papyrus-scripts](https://github.com/OlivierBeq/Papyrus-scripts), to work with the Papyrus bioactivity dataset.

## 🤝 Contributing

See [CONTRIBUTING.md](https://github.com/OlivierBeq/papyrus-conformers/blob/HEAD/CONTRIBUTING.md).

## 📄 License

This project is licensed under the [MIT License](https://github.com/OlivierBeq/papyrus-conformers/blob/HEAD/LICENSE).
