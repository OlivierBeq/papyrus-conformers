# Contributing to this repository

## Getting started
- Before contributing, make sure you have a working developping environment set up.
```bash
    pip install tox
```
Few *tox* environments are defined for easier linting and testing.

We enforce strict coding rules. :
 - To make sure you comply with coding rules use the following command:
```bash
    tox -e ruff
```
 - Types are checked with
```bash
    tox -e mypy
```
 - Pyroma checks if the installation information is sufficient
 ```bash
    tox -e pyroma
```

For the entire workflow of linting and testing
```
    tox
```
