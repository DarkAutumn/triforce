"""The Python libraries a checkout runs on, and whether they are the ones ``uv.lock`` names.

Two versions of torch or numpy give probabilities that differ in their last bits, so two checkouts compare only when
both run the lock's.  Until Dec 26 ``triforce job setup`` installed the newest of everything and the lock was only the
main checkout's: main played on torch 2.15.0 while every worktree trained on 2.16.0, and no run said which.  Now setup
installs the lock (``sync_command``) and refuses a stale one (``lock_problem``), a run's manifest records the libraries
that compute its numbers (``computing``), and ``triforce job doctor`` and every job start compare a checkout's venv
with its lock (``differences``).

Standard library only (``triforce job`` works before the first build)."""

import re
import subprocess
import tempfile
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Optional

LOCK = 'uv.lock'
# What computes a network's numbers: torch, numpy and the CUDA libraries torch loads (cuBLAS, cuDNN, the runtime, ...).
COMPUTING = re.compile(r'(numpy|torch|nvidia-.*)\Z')


def sync_command(frozen: bool = False) -> list[str]:
    """uv's install of the lock's exact versions into the project's ``.venv``: refused by uv when ``uv.lock`` is not
    ``pyproject.toml``'s (``frozen``: installed as it stands).  The project itself is left out, since ``triforce job
    build`` builds and installs it, and what the lock doesn't name stays (maturin, the project's own modules)."""
    return ['uv', 'sync', '--frozen' if frozen else '--locked', '--inexact', '--no-install-project', '--extra', 'dev']


def lock_problem(repo: Path, commit: str) -> Optional[str]:
    """Why ``commit``'s lock cannot be installed as its ``pyproject.toml``'s, by ``uv lock --check`` on the two files
    alone (None: it can)."""
    with tempfile.TemporaryDirectory(prefix='triforce-lock-') as folder:
        for name in ('pyproject.toml', LOCK):
            shown = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{name}'], capture_output=True,
                                   check=False)
            if shown.returncode:
                return f"{commit} has no {name} ({shown.stderr.decode(errors='replace').strip()})"
            (Path(folder) / name).write_bytes(shown.stdout)
        check = subprocess.run(['uv', 'lock', '--check'], cwd=folder, capture_output=True, text=True, check=False)
    if check.returncode == 0:
        return None
    said = check.stderr.strip().splitlines() or ['failed']
    said = next((line for line in said if line.startswith('error:')), said[-1])
    return f"{commit}'s {LOCK} is not its pyproject.toml's (uv lock --check: {said.removeprefix('error: ')})"


def _name(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def installed(site_packages: Optional[Path] = None) -> dict[str, str]:
    """The version of every library in ``site_packages`` (default: those this process imports)."""
    where = {} if site_packages is None else {'path': [str(site_packages)]}
    found: dict[str, str] = {}
    for library in metadata.distributions(**where):
        found.setdefault(_name(library.metadata['Name']), library.version)         # the first on the path is imported
    return found


def computing(versions: dict) -> dict:
    """Those of ``versions`` that compute a network's numbers (``COMPUTING``), by name."""
    return {name: versions[name] for name in sorted(versions) if COMPUTING.match(name)}


def locked(root: Path) -> dict[str, str]:
    """The version ``uv.lock`` at ``root`` names for every library (the project itself left out)."""
    lock = tomllib.loads((Path(root) / LOCK).read_text(encoding='utf-8'))
    return {_name(p['name']): p['version'] for p in lock.get('package', ()) if 'registry' in p.get('source', {})}


def differences(root: Path) -> Optional[dict[str, tuple]]:
    """``{library: (installed, locked)}`` where the venv of the checkout at ``root`` is not its lock's: every library
    both name, and one that computes missing from the venv (None there).  None without a venv or a lock.  Raises
    ``ValueError`` for a lock that can't be read."""
    folder = next(iter(sorted((Path(root) / '.venv' / 'lib').glob('python3*/site-packages'))), None)
    if folder is None or not (Path(root) / LOCK).is_file():
        return None
    have, want = installed(folder), locked(root)
    return {name: (have.get(name), want[name]) for name in sorted(want)
            if have.get(name) != want[name] and (name in have or COMPUTING.match(name))}


def described(different: dict) -> str:
    """``differences`` on one line, those that compute first."""
    names = sorted(different, key=lambda name: (not COMPUTING.match(name), name))
    return ', '.join(f"{name} {different[name][0] or 'missing'} (lock {different[name][1]})" for name in names)
