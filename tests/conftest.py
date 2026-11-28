import pytest

from kavach.lab.build import build_lab


@pytest.fixture(scope="session")
def lab(tmp_path_factory):
    """Build the attack lab once per test session (deterministic, seed 7)."""
    out = tmp_path_factory.mktemp("lab") / "lab_data"
    truth = build_lab(str(out), seed=7, quiet=True)
    return str(out), truth
