"""The network that plays a run, for the video (video/DESIGN.md "The network"): what it saw, thought and chose at
each decision of a replay (`capture`), and its weights as a picture (`weights`).

Both run the checkout's own Python (`<checkout>/.venv`: torch and `triforce`, which the video's own environment
lacks), on `network_capture.py` and `network_weights.py`. A capture plays the run again under the code that played
it: the replay's commit, exported (`git archive`, no worktree) and its native module built once under
`video/assets/network/code-<commit>/` (cargo offline, a few minutes the first time). Each result is kept under
`video/assets/network/` by what made it: the replay (or the checkpoint) and its script."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from trivideo import _video

VIDEO = Path(__file__).resolve().parents[2]
REPO = VIDEO.parent
CAPTURE = Path(__file__).with_name("network_capture.py")
WEIGHTS = Path(__file__).with_name("network_weights.py")
EXPORTED = ("crates", "triforce", "specialists", "Cargo.toml", "Cargo.lock", "pyproject.toml", "VERSION")


class NetworkError(RuntimeError):
    pass


def _root() -> Path:
    return Path(_video.assets_dir()) / "network"


def _python() -> Path:
    python = REPO / ".venv" / "bin" / "python"
    if not python.is_file():
        raise NetworkError(f"{python} is missing: the network is read with the checkout's own Python (torch)")
    return python


def _code(script: Path) -> str:
    """What a result made by `script` is kept by: its code's hash."""
    return hashlib.sha1(script.read_bytes()).hexdigest()[:16]


def _run(command: list, note, env=None, cwd=None):
    """A command, its lines passed to `note` as they come; NetworkError with its last lines when it fails."""
    lines: list[str] = []
    with subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          env=env, cwd=cwd) as process:
        for line in process.stdout:
            lines.append(line.rstrip())
            note(lines[-1])
    if process.returncode != 0:
        raise NetworkError(f"{command[0]} failed ({process.returncode}): " + " | ".join(lines[-6:]))


def _meta(replay: Path) -> dict:
    """The replay's META (the commit that played it, the networks)."""
    return json.loads(_video.replay_meta(str(replay)))


def code_for(commit: str, note=print) -> Path:
    """The code that played a run at `commit`, exported and its native module built (made once, kept)."""
    out = _root() / f"code-{commit[:12]}"
    if (out / "triforce" / "_native.abi3.so").is_file():
        return out
    note(f"building the code of commit {commit[:12]} (once)")
    _root().mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"code-{commit[:12]}-", dir=_root()))
    try:
        archive = subprocess.run(["git", "-C", str(REPO), "archive", commit, *EXPORTED], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(work)], input=archive, check=True)
        env = {**os.environ, "CARGO_NET_OFFLINE": "true"}
        maturin = REPO / ".venv" / "bin" / "maturin"
        _run([maturin, "build", "--release", "--auditwheel", "skip", "--out", work / "wheels"], note, env=env,
             cwd=work)
        wheel = next((work / "wheels").glob("*.whl"))
        with zipfile.ZipFile(wheel) as z:
            name = next(n for n in z.namelist() if n.startswith("triforce/_native") and n.endswith(".so"))
            (work / "triforce" / "_native.abi3.so").write_bytes(z.read(name))
        shutil.rmtree(work / "wheels")
        shutil.rmtree(work / "target", ignore_errors=True)
        if out.exists():
            shutil.rmtree(out)
        work.rename(out)
    finally:
        if work.exists():
            shutil.rmtree(work)
    return out


def capture(replay: Path, note=print) -> Path:
    """The capture of `replay`'s run (`network_capture.py`'s file), made once and kept."""
    data = replay.read_bytes()
    sha1 = hashlib.sha1(data).hexdigest()
    out = _root() / sha1 / f"capture-{_code(CAPTURE)}.bin"
    if out.is_file():
        return out
    meta = _meta(replay)
    code = code_for(meta["commit"], note)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    env = {**os.environ, "PYTHONPATH": str(code), "TRIFORCE_NO_WAIT": "1"}
    note(f"playing {replay.name} again under its own code to see the network decide (once)")
    try:
        _run([_python(), CAPTURE, replay.resolve(), part], note, env=env, cwd=code)
        part.rename(out)
    finally:
        part.unlink(missing_ok=True)
    return out


def checkpoint_of(replay: Path) -> tuple[str, str, str]:
    """The (family, run, checkpoint SHA-1) of the one network that plays `replay`."""
    models = _meta(replay)["models"]
    shas = {m["checkpoint_sha1"] for m in models}
    if len(shas) != 1:
        raise NetworkError(f"{replay.name} is played by {len(shas)} networks; one network is shown")
    return models[0]["family"], models[0]["run"], models[0]["checkpoint_sha1"]


def weights(replay: Path, note=print) -> Path:
    """The picture of the weights of the network that plays `replay` (`network_weights.py`), made once."""
    family, run, sha1 = checkpoint_of(replay)
    out = _root() / f"weights-{sha1[:12]}-{_code(WEIGHTS)}.bin"
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    note(f"drawing the weights of {family}/{run} (once)")
    try:
        _run([_python(), WEIGHTS, family, run, sha1, part], note, cwd=REPO)
        part.rename(out)
    finally:
        part.unlink(missing_ok=True)
    return out
