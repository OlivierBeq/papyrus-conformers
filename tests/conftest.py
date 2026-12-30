# -*- coding: utf-8 -*-

import pytest

from papyrus_conformers import precompile


@pytest.fixture(scope="session", autouse=True)
def compiled():
    """Compile the whole calculation, which few molecules would not trigger."""
    precompile()
