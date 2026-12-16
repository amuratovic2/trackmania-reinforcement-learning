from pathlib import Path

import pytest


@pytest.fixture
def a01_directory():
    return Path(__file__).resolve().parents[1] / "data" / "tracks" / "A01"
