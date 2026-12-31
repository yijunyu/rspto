"""The Python wheel that puts `rspto` on PATH.

The wheel exists for one reason: PyPTO's `@pl.jit.pto` can take a `.tile`
kernel, and converting one needs this binary. Without the wheel every such
user installs a Rust toolchain, clones this repository, builds it and sets
`RSPTO_ROOT`; with it, `pip install` is the whole setup and PyPTO's own
discovery finds the binary on PATH.

These checks are metadata-only -- building the wheel takes minutes and needs
cargo, which this suite does not assume. What they protect is the pairing
between `pyproject.toml` and the crate it ships: a version or a binary name
that drifts produces a wheel that installs the wrong thing, or nothing.
"""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CRATE = ROOT / "crates" / "rspto" / "Cargo.toml"


def _pyproject() -> dict:
    with open(PYPROJECT, "rb") as handle:
        return tomllib.load(handle)


def _crate() -> dict:
    with open(CRATE, "rb") as handle:
        return tomllib.load(handle)


def test_the_wheel_exists_and_declares_the_binary():
    data = _pyproject()
    bins = data["tool"]["setuptools-rust"]["bins"]
    assert len(bins) == 1, "one binary, one wheel"
    assert bins[0]["target"] == "rspto"
    assert (ROOT / bins[0]["path"]).is_file(), "the manifest it points at must exist"


def test_the_wheel_version_matches_the_crate():
    """Two files state the version; they must not drift.

    A wheel claiming a version the crate does not build is worse than no
    wheel: `pip install rspto==X` would succeed and deliver something else.
    """
    assert _pyproject()["project"]["version"] == _crate()["package"]["version"]


def test_the_wheel_name_matches_the_binary_it_ships():
    """`pip install rspto` must put `rspto` on PATH, not some other name.

    PyPTO's discovery calls `shutil.which("rspto")` with no configuration --
    that is the whole point of shipping a wheel -- so the installed command
    name is load-bearing, not cosmetic.
    """
    data = _pyproject()
    assert data["project"]["name"] == data["tool"]["setuptools-rust"]["bins"][0]["target"]


def test_the_wheel_is_built_in_release():
    """A distribution artefact must not carry debug assertions.

    A debug build is slower and can behave differently from the maintainer's,
    which makes a user's conversion unreproducible against ours.
    """
    assert _pyproject()["tool"]["setuptools-rust"]["bins"][0]["debug"] is False


def test_the_wheel_ships_no_python_package():
    """The payload is the binary and nothing else.

    An importable `rspto` module would invite callers past the CLI contract --
    the exit codes and `--version` -- which is the only interface this tool
    promises.
    """
    assert _pyproject()["tool"]["setuptools"]["packages"] == []


def test_the_declared_licence_matches_the_repository():
    """The dual licence, as an SPDX expression.

    This asserted `license = { text = ... }` until setuptools deprecated that
    table in favour of a plain SPDX string and started warning on every wheel
    build. The licence itself did not change -- only how it is spelled -- so
    the assertion follows the spelling rather than pinning a deprecated one.
    """
    project = _pyproject()["project"]
    assert project["license"] == "MIT OR Apache-2.0"
    assert sorted(project["license-files"]) == ["LICENSE-APACHE", "LICENSE-MIT"]
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        assert (ROOT / name).is_file()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
