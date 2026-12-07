"""The pseudo-C of zelda-asm/c and its proof (scripts/asmc).

Without the ROM: every citation in the C folder resolves to its label, bank and address; ram.h is current; every
global label of the tree has an address in scripts/asmc/labels.tsv (else labels.py must run after a rename).
With the ROM: the C compiles into the harness. With the ROM and target/release/tf: a small proof (20 recorded calls
per routine from 40 start states) agrees on every case.
"""

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from .conftest import require_rom

ROOT = Path(__file__).resolve().parents[1]
ASMC = ROOT / "scripts/asmc"


def load(name):
    spec = importlib.util.spec_from_file_location(f"asmc_{name}", ASMC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_citations_resolve_and_every_routine_is_found():
    prove = load("prove")
    labels = prove.Labels()
    translated, inlined, externals, tables, problems = prove.read_c(labels)
    assert not problems
    assert {"Walker_Move", "Obj_MoveByQSpeed", "Goriya_Update", "Walker_SetInputDirAndTryThrowBoomerang",
            "Mode_Update", "Input_ReadControllers", "Shooter_ShootIfWanted"} <= set(translated)
    assert "Shooter_ReturnDidNotShoot" in inlined
    assert "Walker_CheckTileCollision" in externals and "Dir_ReverseIndexToDir" in tables


def test_a_wrong_address_is_reported(tmp_path, monkeypatch):
    prove = load("prove")
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir)
    path = cdir / "bank7/walker-move.c"
    path.write_text(path.read_text().replace("Walker_Move  bank 7 $EFD0", "Walker_Move  bank 7 $EFD1"))
    monkeypatch.setattr(prove, "CDIR", cdir)
    monkeypatch.setattr(prove, "ROOT", tmp_path)
    problems = prove.read_c(prove.Labels())[-1]
    assert len(problems) == 1 and "Walker_Move bank 7 $EFD1 does not match the label (bank 7 $EFD0)" in problems[0]


def test_ram_h_is_current():
    assert (ROOT / "zelda-asm/c/ram.h").read_text() == load("ram_h").render()


def test_every_label_has_an_address():
    prove = load("prove")
    labels = prove.Labels()
    rows = [line.split("\t") for line in (ROOT / "zelda-asm/index/symbols.tsv").read_text().split("\n")[1:] if line]
    names = [row[0] for row in rows if row[1] != "var"]
    missing = [n for n in names if (tuple(n.split("@")) not in labels.cheap if "@" in n else n not in labels.globals)]
    assert not missing, f"run scripts/asmc/labels.py: {missing[:10]}"


def test_the_c_builds_into_the_harness(tmp_path):
    require_rom()
    prove = load("prove")
    labels = prove.Labels()
    translated, _, externals, tables, _ = prove.read_c(labels)
    prove.write_generated(tmp_path, labels, translated, externals, tables, sorted(translated))
    prove.build(tmp_path, os.environ.get("CC", "cc"))
    assert (tmp_path / "harness").is_file()


def test_a_small_proof_agrees(tmp_path):
    require_rom()
    tf = ROOT / "target/release/tf"
    if not tf.is_file():
        pytest.skip("target/release/tf is not built (cargo build --release -p triforce-tools)")
    prove = load("prove")
    assert prove.main(["--cases", "20", "--states", "120", "--out", str(tmp_path), "--tf", str(tf)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    # 20 sampled calls, and more that each ran an instruction no earlier case had run.
    assert summary["Walker_Move"]["agree"] == summary["Walker_Move"]["cases"] >= 20
