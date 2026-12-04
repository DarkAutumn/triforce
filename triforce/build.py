"""Which sources a built module was built from (round 40: a run of Python code over a module built from older Rust
is a recipe nobody wrote down, and nothing checked it).

A checkout builds two modules: ``triforce._native`` (``NATIVE``, every tool) and the video's ``trivideo._video``
(``VIDEO``: ``video/``'s tools and zelda-map's room pictures; Dec 4: main's venv never had it and the map drew no
rooms).  ``triforce job build`` (and every verb that builds: ``test --build``, ``setup``) builds each and writes its
stamp (``triforce/_native.build.json``, ``video/py/trivideo/_video.build.json``) after a successful build: the
fingerprint of the sources the module is built from (``fingerprint``: the git index entries of the module's
``sources``, the working tree's changes to them, and their untracked files), the module file's SHA-1 and the time.
``problem`` compares it with the checkout as it is now: no module, no stamp (built by hand or by ``uv run``), or
sources that changed since, each is a problem.  The queued tools refuse to start on one of ``_native``
(``jobs.announce``); trivideo warns at its import and every job start notes one (``job.checkout_flags``).  A module
rebuilt from the same sources (``uv run`` after a landing) is no problem.

Standard library only (it runs before the first build)."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import NamedTuple, Optional

PACKAGE = Path(__file__).resolve().parent


class Module(NamedTuple):
    """A built extension module of the checkout: ``project`` (the folder ``maturin develop`` builds in, relative to
    the checkout's root), ``package`` (the folder the module lands in), ``pattern`` (its file there), ``stamp`` (its
    stamp's name there), ``sources`` (what it is built from, relative to the root)."""
    name: str
    project: str
    package: str
    pattern: str
    stamp: str
    sources: tuple


NATIVE = Module('triforce._native', '.', 'triforce', '_native*.so', '_native.build.json',
                ('crates', 'Cargo.toml', 'Cargo.lock', 'pyproject.toml'))
# video-py builds on video-render and the workspace's crates (zelda, zcore, replay, paths).
VIDEO = Module('trivideo._video', 'video/py', 'video/py/trivideo', '_video*.so', '_video.build.json',
               ('crates', 'video/crates', 'Cargo.toml', 'Cargo.lock', 'video/py/pyproject.toml'))


def builds(root: Path, module: Module) -> bool:
    """Whether the checkout at ``root`` has ``module``'s project (an older tree has no ``video/py``)."""
    return (Path(root) / module.project / 'pyproject.toml').is_file()


def module_path(root: Path, module: Module = NATIVE) -> Optional[Path]:
    """The built ``module`` of the checkout at ``root`` (``triforce/_native*.so``), None before a build."""
    found = sorted((Path(root) / module.package).glob(module.pattern))
    return found[0] if found else None


def stamp_path(root: Path, module: Module = NATIVE) -> Path:
    return Path(root) / module.package / module.stamp


def _git(root: Path, *args) -> bytes:
    return subprocess.run(['git', '-C', str(root), *args], capture_output=True, check=True, timeout=60).stdout


def fingerprint(root: Path, module: Module = NATIVE) -> str:
    """SHA-256 of what ``module`` is built from at ``root``: the index entries of its ``sources``, the working
    tree's diff against the index, and the untracked files there (name and content)."""
    digest = hashlib.sha256()
    digest.update(_git(root, 'ls-files', '-s', '--', *module.sources))
    digest.update(_git(root, 'diff', '--binary', '--', *module.sources))
    for name in sorted(_git(root, 'ls-files', '-z', '--others', '--exclude-standard', '--',
                            *module.sources).split(b'\0')):
        if name:
            digest.update(name)
            digest.update((Path(root) / name.decode()).read_bytes())
    return digest.hexdigest()


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_stamp(root: Path, module: Module = NATIVE) -> int:
    """After a successful build of ``module`` at ``root``: records its sources' fingerprint and the module's SHA-1 (a
    job step: 0, or 1 with the reason on stderr when there is no module to stamp)."""
    built = module_path(root, module)
    if built is None:
        print(f"triforce job: no built module in {Path(root) / module.package} to stamp", flush=True)
        return 1
    stamp = {'sources': fingerprint(root, module), 'module': built.name, 'module_sha1': file_sha1(built),
             'built': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    path = stamp_path(root, module)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(stamp, indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)
    return 0


def read_stamp(root: Path, module: Module = NATIVE) -> Optional[dict]:
    try:
        return json.loads(stamp_path(root, module).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def problem(root: Path = PACKAGE.parent, module: Module = NATIVE) -> Optional[str]:
    """Why ``module`` at ``root`` may not be the build of its sources (None: it is)."""
    if module_path(root, module) is None:
        return f"no built module in {Path(root) / module.package}"
    stamp = read_stamp(root, module)
    if stamp is None:
        return (f"{stamp_path(root, module)} is missing: the module was not built by `triforce job build`, so which "
                f"sources it holds is unknown")
    try:
        now = fingerprint(root, module)
    except (OSError, subprocess.SubprocessError) as error:
        return f"the sources of {root} can't be read ({error})"
    if now != stamp.get('sources'):
        return f"{', '.join(module.sources)} changed since the module was built ({stamp.get('built')})"
    return None
