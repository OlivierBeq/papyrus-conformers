<div align="center">

  # Papyrus conformers

  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Tests](https://github.com/OlivierBeq/Papyrus_conformers/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierBeq/Papyrus_conformers/actions/workflows/ci.yml)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
</div>

Calculate the three-dimensional coordinates of molecules, built on [RDKit](https://www.rdkit.org/).

Each molecule is divided into chains and ring systems, 3D coordinates are generated for each fragment and put together, and a few cycles of energy minimization clean up the structure. Any original coordinates, either 2D or 3D, are discarded.

## 📦 Installation

```bash
pip install git+https://github.com/OlivierBeq/Papyrus_conformers.git
```

Or from a local copy:

```bash
pip install ./Papyrus_conformers
```

Python 3.11 or above is required. RDKit and NumPy are installed automatically.

## Usage

```python
from rdkit import Chem
from papyrus_conformers import generate_3d

mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
mol_3d = generate_3d(mol)

print(Chem.MolToMolBlock(mol_3d))
```

The input molecule is left untouched: a copy with a single 3D conformer is returned, with the same atoms in the same order.

### Hydrogens

Hydrogens are always considered in the calculation, but those that are implicit in the input are not returned. To keep them:

```python
mol_3d = generate_3d(mol, add_hs=True)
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

## API

### `generate_3d(mol, add_hs=False, max_iterations=200, seed=42, max_attempts=5)`

| Parameter | Description |
|---|---|
| `mol` | RDKit molecule, with or without coordinates. |
| `add_hs` | Keep the hydrogens added for the calculation in the returned molecule. |
| `max_iterations` | Maximum number of energy minimization cycles, `0` to skip the minimization. |
| `seed` | Random seed. The same seed gives the same coordinates with the same version of RDKit. |
| `max_attempts` | Number of seeds to try before giving up. |

Returns a copy of the molecule with a single 3D conformer.

Raises `ConformerGenerationError` (a `ValueError`) if the molecule cannot be sanitized or if no coordinates respecting its stereochemistry can be generated, and `ValueError` for empty molecules and invalid parameters.

## How it works

1. **Preparation**: coordinates are discarded and hydrogens are added to a copy of the molecule.
2. **Division**: single bonds between ring systems and chains, or between two ring systems, are cut. Fused, spiro and bridged rings form one ring system, which includes atoms linked to it by double bonds and terminal atoms such as halogens and methyls.
3. **Fragment coordinates**: each fragment, capped with its neighboring atoms, is embedded with RDKit's distance geometry (ETKDGv3, or ETDG if it fails). The most stable of 8 conformers is kept for non-aromatic ring systems, and unbranched saturated chains are extended.
4. **Assembly**: starting from the largest fragment, the others are attached one after the other. The torsion of each joint is scanned every 10 degrees to avoid bumps, keep conjugated bonds planar and saturated bonds staggered. All joints are then revisited until none changes.
5. **Minimization**: the energy is minimized with MMFF94s, or UFF if atoms are not supported by MMFF94s.
6. **Verification**: stereocenters and double bonds are compared to those of the input, and bonds that are far too long reveal threaded rings. In both cases another seed is tried.

Salts and mixtures are supported: components are laid side by side, 3 angstroms apart.

## Limitations

- One low-energy conformer is generated, which is neither the global minimum nor a bioactive conformation.
- Stereochemistry is read from the molecule, not from its coordinates. RDKit's file parsers already assign it from the coordinates; otherwise call `Chem.AssignStereochemistryFrom3D` first.
- Unspecified stereocenters and double bonds get an arbitrary configuration.
- The configuration of atropisomers and of non-tetrahedral metal centers is not enforced.
- Molecules supported by neither force field (e.g. some metal complexes, or molecules with dummy atoms) are not minimized, and a warning is logged.

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

[MIT](LICENSE)
