<div align="center">

  <img src="https://raw.githubusercontent.com/OlivierBeq/papyrus-conformers/HEAD/figures/papyrus-conformers-logo.png" alt="papyrus-conformers logo" width="231">

  # 🧊 papyrus-conformers

  **Fast, deterministic generation of 3D coordinates of molecules with [RDKit](https://www.rdkit.org/)**

  [![PyPI version](https://img.shields.io/pypi/v/papyrus-conformers.svg)](https://pypi.org/project/papyrus-conformers/)
  [![Supported Python versions](https://img.shields.io/pypi/pyversions/papyrus-conformers.svg)](https://pypi.org/project/papyrus-conformers/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Tests](https://github.com/OlivierBeq/papyrus-conformers/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierBeq/papyrus-conformers/actions/workflows/ci.yml)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

  [Quickstart](#-quickstart) • [Usage](#-usage) • [Performance](#-performance) • [Limitations](#-limitations) • [API](#-api) • [How it works](#-how-it-works)
</div>

## ✨ Features

- 🧩 **One 3D structure per molecule**, built from its rings and chains, then cleaned up with a force field.
- 🔁 **Deterministic**: the same input always gives the same coordinates.
- 🧬 **Stereo aware**: double bonds and tetrahedral stereocenters get the right configuration.
- 💧 **Hydrogens** can be added to existing 2D or 3D structures.
- 🔧 **Minimization** of any 3D structure.
- ⚡ **Fast**: less than 1 ms per molecule in large batches, and even less in fast mode.

## 📦 Installation

```bash
pip install papyrus-conformers
```

Python 3.11 or later is required. The dependencies are installed automatically: [RDKit](https://www.rdkit.org/docs/Install.html), [NumPy](https://numpy.org/), [Numba](https://numba.pydata.org/) and, on 64-bit x86 Windows and Linux, the maths library of Intel (proprietary, but free of charge).

## 🚀 Quickstart

```python
from rdkit import Chem
from papyrus_conformers import generate_3d

mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
mol_3d = generate_3d(mol)

Chem.MolToMolFile(mol_3d, "aspirin.mol")
```

The input is left untouched: you get a copy with the same atoms in the same order, and a single 3D conformer. Coordinates that the input already had are ignored.

## 💡 Usage

| I want to... | Use |
|---|---|
| Generate 3D coordinates | `generate_3d(mol)` |
| Keep the hydrogens | [`generate_3d(mol, add_hs=True)`](#hydrogens) |
| Process many molecules | [`generate_3d(mols)`](#many-molecules) |
| Go faster | [`generate_3d(mols, fast=True)`](#fast-mode) |
| Clean up an existing 3D structure | [`minimize(mol_3d)`](#minimization) |
| Only add hydrogens to a structure | [`add_hydrogens(mol)`](#hydrogens) |
| Keep the bonds of a SMILES as written | [`read_smiles(smiles)`](#smiles) |
| Compile everything beforehand | [`precompile()`](#precompile) |

### Hydrogens

Hydrogens always take part in the calculation, but those that are implicit in the input are only returned with `add_hs=True`:

```python
mol_3d = generate_3d(mol, add_hs=True)
```

To place hydrogens around the current 2D or 3D coordinates, without calculating new ones:

```python
from papyrus_conformers import add_hydrogens

mol_hs = add_hydrogens(mol_3d)
```

<details>
<summary><b>Start from the hydrogens of the input</b></summary>

The orientation of some groups, such as N-methylamines, depends on where hydrogens are at the start. If the input has 2D or 3D coordinates, its hydrogens can be used, those that are missing being placed around it first:

```python
mol_3d = generate_3d(mol, add_hs=True, use_hs=True)
```

</details>

### Many molecules

All functions but `read_smiles` also take several molecules. They then return a list, with `None` for those that cannot be processed:

```python
smiles = ["CCO", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1"]
mols = [Chem.MolFromSmiles(s) for s in smiles]
mols_3d = generate_3d(mols)
```

Prefer lists to loops, as [large ones are much faster](#-performance). Read large files in chunks of at least 10,000 molecules:

```python
from itertools import islice

with Chem.ForwardSDMolSupplier("input.sdf") as supplier, Chem.SDWriter("output.sdf") as writer:
    while chunk := list(islice(supplier, 10_000)):
        for mol_3d in generate_3d(chunk, fast=True):
            if mol_3d is not None:
                writer.write(mol_3d)
```

### Fast mode

```python
mol_3d = generate_3d(mol, add_hs=True, fast=True)
```

Energies are minimized in about 10 times fewer steps. Structures have similar energies and the same configurations as in the default mode, but not the same coordinates. Use the same mode throughout a project to compare them.

### Minimization

Any 3D structure can be minimized, if its hydrogens are explicit:

```python
from papyrus_conformers import minimize

mol_min = minimize(mol_3d)
```

The [force field](#-how-it-works) is fast and approximate, and gives reasonable geometries to drug-sized molecules.

### SMILES

Coordinates depend on the order of the bonds and on the Kekulé structure, which RDKit changes when it reads a SMILES. To keep them as they are written:

```python
from papyrus_conformers import read_smiles

mol_3d = generate_3d(read_smiles("CC(=O)OC1C(C(=O)O)=CC=CC=1"))
```

### Errors

A single molecule that cannot be processed raises a `ConformerGenerationError`:

```python
from papyrus_conformers import ConformerGenerationError

try:
    mol_3d = generate_3d(mol)
except ConformerGenerationError as e:
    print(f"Skipped: {e}")
```

## ⚡ Performance

Average times per molecule on one core of an Intel Core i9-13950HX, for 1,000 drug-like molecules of 50 atoms, hydrogens included:

| Function | Default | `fast=True` |
|---|---|---|
| `generate_3d` | 0.7 ms | 0.35 ms |
| `minimize` | 0.9 ms | 0.18 ms |
| `add_hydrogens` | 0.1 ms | |
| `read_smiles` | 0.09 ms | |

These times are reached once the calculation is compiled. This takes about a minute, once per installation, so it is only done for large batches:

| Molecules given at once | What is compiled | Time per molecule |
|---|---|---|
| Less than 8, or 30 with `fast=True` | Nothing | About 0.2 s |
| Up to 9,999 | Energy functions, in 2 s, or 6 s with `fast=True` | 2 to 6 ms |
| 10,000 or more | Everything, in about a minute | See above |

- **Coordinates are the same** whatever is compiled.
- **Compiled code is kept**: once it is there, even a single molecule benefits from it.
- **`read_smiles`** is compiled on its own, in 3 s, after about 10,000 SMILES. Until then, it takes 0.3 ms.
- **Loops never trigger the long compilation**, however many molecules are given one by one, nor do smaller batches. Call [`precompile()`](#precompile) once to compile everything.
- **Memory**: fragments are kept to be used again in other molecules, in up to about 32 MB for each mode.

## 🚧 Limitations

**Conformers**

- Only one is generated, which is neither the global minimum nor a bioactive conformation.
- Bonds may be stretched in cages such as cubane, and in some spiro and fused rings of macrocycles.

**Reproducibility**

- Another order of atoms or bonds, or another Kekulé structure, may give another conformer. Read SMILES with [`read_smiles`](#smiles) and files with `sanitize=False` to keep them.
- Coordinates may differ without the maths library of Intel, e.g. on macOS, as the minimization is sensitive to rounding errors.

**Stereochemistry**

- Unspecified stereocenters and double bonds get an arbitrary configuration.
- Configurations are not guaranteed in strained ring systems, nor for sulfoniums and phosphorus and sulfur acids, such as `P(=O)(O)`.
- Atropisomers and non-tetrahedral metal centers are not enforced.

<details>
<summary><b>Where stereochemistry is read from</b></summary>

- It is read from the molecule, not from its coordinates. RDKit's file parsers already assign it from the coordinates; otherwise call `Chem.AssignStereochemistryFrom3D` first.
- Only double bonds of 2D mol blocks, and those without stereochemistry, are kept as they were drawn. This may differ from RDKit if both substituents of an atom are on the same side of the bond.
- Mol blocks without coordinates do not tell the configurations of double bonds. To keep them, start from the SMILES or set the stereo of the bonds.

</details>

## 📖 API

### `generate_3d`

```python
generate_3d(mol, add_hs=False, random=None, use_hs=False, fast=False)
```

| Parameter | Description |
|---|---|
| `mol` | RDKit molecule, with or without coordinates, or several ones. |
| `add_hs` | Return the hydrogens added for the calculation. |
| `random` | `SubtractiveRandom` generator to [share between molecules](#more-than-4-neighbors), a new one by default. |
| `use_hs` | Start from the hydrogens of the input. Without coordinates, it changes nothing. |
| `fast` | Minimize energies in fewer steps, for other coordinates of the same quality. |

**Returns** a copy of the molecule with a single 3D conformer.

**Raises** `ConformerGenerationError` if the molecule cannot be sanitized, contains elements beyond lawrencium or if its coordinates cannot be generated, and `ValueError` if it is empty.

### `minimize`

```python
minimize(mol, max_iterations=1000, fast=False)
```

| Parameter | Description |
|---|---|
| `mol` | RDKit molecule with 3D coordinates and explicit hydrogens, or several ones. |
| `max_iterations` | Largest number of steps. |
| `fast` | Use fewer steps, for other coordinates of similar energy. |

**Returns** a copy of the molecule with minimized coordinates. Atoms are slightly moved first, even with `max_iterations=0`.

**Raises** `ValueError` without 3D coordinates, and `ConformerGenerationError` if they are or become infinite.

### `add_hydrogens`

```python
add_hydrogens(mol)
```

**Returns** a copy of the molecule with explicit hydrogens, [placed around its coordinates](#-how-it-works) if it has any. Those that are already explicit only move if others are added to the same atom.

**Raises** the same errors as `generate_3d` for invalid and empty molecules.

### `read_smiles`

```python
read_smiles(smiles)
```

**Returns** a molecule with the bonds in the order of the SMILES, its Kekulé structure, and the configurations of all double bonds with `/` and `\`, even those with identical substituents. Its aromaticity is not perceived: call `Chem.SanitizeMol` on the result for that.

**Raises** `ConformerGenerationError` if the SMILES is not valid.

### `precompile`

```python
precompile()
```

Compiles everything, which takes one to two minutes the first time. All functions are then at their fastest for any number of molecules, in later sessions too, until the package, RDKit, Numba or the processor changes.

### `ConformerGenerationError`

A `ValueError`, raised for single molecules only: lists contain `None` instead.

### More than 4 neighbors

Atoms with more than 4 neighbors, e.g. in hexafluorophosphates, get random directions. Each molecule gets its own by default, whatever the ones processed before. To draw them one after the other for a whole file, share a generator:

```python
from papyrus_conformers import SubtractiveRandom

random = SubtractiveRandom()
mols_3d = [generate_3d(mol, random=random) for mol in mols]
```

## 🔬 How it works

1. **Prepare**: set coordinates and hydrogens aside, and perceive rings, aromaticity and hybridizations.
2. **Divide** the molecule into ring systems and chains.
3. **Build** each fragment: rings as regular polygons, chains as zigzags.
4. **Assemble** the fragments by superposing the atoms they share.
5. **Add hydrogens** along the free directions around each atom.
6. **Clean up**: minimize the energy if atoms are too close, then correct wrong configurations.

The components of salts and mixtures are laid side by side.

<details>
<summary><b>Steps in detail</b></summary>

- **Division**: bonds outside of rings are divided into chains, starting with those between two rings, then the longest.
- **Fragments**: they are flat, with bonds of 1.5 Å. Rings are then minimized.
- **Assembly**: fragments are first superposed within each ring system and each group of chains, which are then minimized, then around the largest ring system. Missing neighbors are represented by placeholders.
- **Cleaning**: the energy is minimized in at most 200 steps. The surroundings of corrected stereocenters are minimized again.

</details>

<details>
<summary><b>Force field</b></summary>

It is a variant of Clean, described by [Hahn (1995)](https://doi.org/10.1021/jm00012a007). It has no atom types: its parameters only depend on elements, hybridizations and bond types.

| Term | Energy | Parameters |
|---|---|---|
| Bonds | *K*(*r* − *r*₀)² | *r*₀ is the sum of the covalent radii, scaled by hybridization (sp² 0.95, sp 0.90) and bond type (double 0.91, aromatic 0.95, triple 0.87). *K* is 100, 300, 500 and 600 for single, double, aromatic and triple bonds. |
| Angles | *K*(*θ* − *θ*₀)² | *θ*₀ is 109.5° for sp³ (*K* = 60), 120° for sp² (70) and 180° for sp atoms (80). It is 80° and 100° for sp³ atoms of 3- and 4-membered rings. |
| Torsions | *K*(1 ± cos *Nφ*) | Staggered between sp³ atoms (*N* = 3, *K* = 1), planar between sp² atoms (*N* = 2, *K* = 15, or 2 for single bonds) and between sp² and sp³ atoms (*N* = 2, *K* = 0.2, or 10 next to some N and O). Hydrogens of carbons increase *K*. |
| Out of plane | ½*Kφ*² | *K* is 40, for sp² atoms with three neighbors. |
| Van der Waals | *K*((*R*/*r*)¹² − 2(*R*/*r*)⁶) | *R* is the sum of the van der Waals radii, scaled by 0.75 for atoms three bonds apart. *K* is 0.1 for all pairs up to 7 Å. |

Hydrogens of carbons that are not stereocenters are not atoms of the force field: they increase the radius of their carbon by 0.08 Å each, and are placed again at the end.

Compared to the publication, there is no electrostatic term, angles and out-of-plane terms are harmonic in the angle itself, the van der Waals cutoff is 7 Å without switching function instead of 8, and some constants and radii differ.

</details>

<details>
<summary><b>Minimization</b></summary>

| | Default | `fast=True` |
|---|---|---|
| Method | Steepest descent | L-BFGS in single precision |
| First move of atoms, along each axis | At most 0.0005 Å | At most 0.005 Å |

It stops when the energy converges or after `max_iterations` steps. By default, the step grows while the energy decreases and is halved otherwise, and atoms move by at most 0.4 Å at a time.

</details>

<details>
<summary><b>Placement of hydrogens around existing coordinates</b></summary>

In 3D, they are placed along the free directions of the atom, at the sum of the covalent radii.

In 2D, they are 1 Å away from their atom, in a direction that depends on its other neighbors:

| Neighbors | Direction of hydrogens |
|---|---|
| None | To the right, then 120 degrees apart. |
| 1 | 120 degrees apart, the first one trans to the next atom, or straight opposite for linear atoms. |
| 2 | Opposite to both neighbors. In rings, two hydrogens are each opposite to one neighbor. |
| 3 | Between the two smallest neighbors, or between the two outer bonds of fused rings. |
| 4 or more | Random. |

</details>

## 📚 Learn more

- M. Hahn, *Receptor Surface Models. 1. Definition and Construction*, J. Med. Chem. 1995, 38 (12), 2080-2090. [DOI: 10.1021/jm00012a007](https://doi.org/10.1021/jm00012a007). The force field is described in its appendix.
- [papyrus-tautomers](https://github.com/OlivierBeq/papyrus-tautomers), to enumerate and canonicalize tautomers.
- [Papyrus-scripts](https://github.com/OlivierBeq/Papyrus-scripts), to work with the Papyrus bioactivity dataset.

## 🤝 Contributing

See [CONTRIBUTING.md](https://github.com/OlivierBeq/papyrus-conformers/blob/HEAD/CONTRIBUTING.md).

## 📄 License

This project is licensed under the [MIT License](https://github.com/OlivierBeq/papyrus-conformers/blob/HEAD/LICENSE).
