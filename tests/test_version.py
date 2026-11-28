"""One version, ``MAJOR.MINOR.GEN.REV`` (the ``VERSION`` file; AGENTS.md "Versioning"), for the package, the native
module, pyproject.toml, uv.lock's entry for the project and the Cargo workspace (``MAJOR.MINOR.GEN``).  It is
provenance: whether a model loads is decided by its checkpoint's schemas (tests/test_registry.py), never by a
version."""

import tomllib
from pathlib import Path

import triforce
from triforce import _native

ROOT = Path(__file__).resolve().parent.parent


def test_every_version_follows_the_version_file():
    version = (ROOT / 'VERSION').read_text(encoding='utf-8').strip()
    fields = version.split('.')
    assert len(fields) == 4 and all(field.isdigit() for field in fields)
    assert triforce.__version__ == version
    assert _native.VERSION == version
    assert tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version'] == version
    cargo = tomllib.loads((ROOT / 'Cargo.toml').read_text(encoding='utf-8'))
    assert cargo['workspace']['package']['version'] == '.'.join(fields[:3])
    # uv rewrites the lock's own entry whenever pyproject.toml's version moves (`uv run` in the owner's checkout), so a
    # bump that leaves it behind shows up there as an uncommitted uv.lock (Nov 28): a bump updates it too.
    lock = tomllib.loads((ROOT / 'uv.lock').read_text(encoding='utf-8'))
    assert [p['version'] for p in lock['package'] if p['name'] == 'triforce'] == [version]
