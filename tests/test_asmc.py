"""The pseudo-C of zelda-asm/c and its proof (scripts/asmc).

Without the ROM: the prover finds the translated routines and the external prototypes; mutants are made of a
C file; the generated prototypes are current (protos.py --check). With the ROM: the C compiles into the harness
and a C change that alters behaviour fails a recorded case. With the ROM and target/release/tf: a small proof
of every tier (played, swept, forced) agrees on every case.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import require_rom

ROOT = Path(__file__).resolve().parents[1]
ASMC = ROOT / "scripts/asmc"
TF = ROOT / "target/release/tf"


def load(name):
    spec = importlib.util.spec_from_file_location(f"asmc_{name}", ASMC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_prover_reads_the_c():
    prove = load("prove")
    translated, inlined, externals = prove.read_c()
    assert {"Walker_Move", "Obj_MoveByQSpeed", "Goriya_Update", "Walker_SetInputDirAndTryThrowBoomerang",
            "Mode_Update", "Input_ReadControllers", "Shooter_ShootIfWanted", "Obj_AddQSpeedToPosFrac",
            "Transfer_WriteBuf", "Math_AddToInt16At0"} <= set(translated)
    assert "Shooter_ReturnDidNotShoot" in inlined
    assert "Walker_CheckTileCollision" in externals
    assert prove.params("u8 goriya_index /*X*/, bool carry_in /*C*/, u8 *slot /*Y*/") == [
        ("X", False), ("C", False), ("Y", True)]


def test_mutants_swap_comparisons_and_step_numbers():
    prove = load("prove")
    ids = [mid for mid, _ in prove.mutants(prove.CDIR / "bank4/goriya.c")]
    assert any("< -> <=" in mid for mid in ids) and any(">= -> >" in mid for mid in ids)
    assert any("0x51 -> 0x52" in mid for mid in ids)
    assert not any("ASL" in mid for mid in ids)        # comments are not mutated
    # Named by the line's text, not its number: unique, and the same after lines are added above.
    assert len(set(ids)) == len(ids) and all(mid.startswith("bank4/goriya.c: `") for mid in ids)
    path = prove.CDIR / "bank4/goriya.c"
    assert [mid for mid, _ in prove.mutants(path, "/* a line added */\n\n" + path.read_text())] == ids


def test_generated_prototypes_are_current():
    result = subprocess.run([sys.executable, str(ASMC / "protos.py"), "--check"], capture_output=True, text=True)
    if "ROM not found" in result.stdout + result.stderr:
        require_rom()
    assert result.returncode == 0, result.stdout + result.stderr


def build_harness(prove, out):
    labels = prove.Labels()
    translated, _, externals = prove.read_c()
    prove.write_generated(out, labels, translated, externals, sorted(translated))
    prove.build(out, os.environ.get("CC", "cc"))


def test_the_c_builds_into_the_harness(tmp_path):
    require_rom()
    prove = load("prove")
    build_harness(prove, tmp_path)
    assert (tmp_path / "harness").is_file()


def test_a_small_proof_agrees_and_catches_a_change(tmp_path, monkeypatch):
    require_rom()
    if not TF.is_file():
        pytest.skip("target/release/tf is not built (cargo build --release -p triforce-tools)")
    prove = load("prove")
    out = tmp_path / "out"
    assert prove.main(["--only", "walker-move.c", "--cases", "20", "--states", "60", "--sweep", "1",
                       "--forced", "10", "--out", str(out), "--tf", str(TF)]) in (0, 1)
    summary = json.loads((out / "summary.json").read_text())
    moves = summary["Walker_Move"]
    assert moves["mismatch"] == 0 and moves["played"] >= 20 and moves["swept"] > 0 and moves["forced"] > 0

    # The same cases fail a C whose grid cell for Link is off by one.
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir)
    path = cdir / "bank7/walker-move.c"
    path.write_text(path.read_text().replace("#define LinkGridCell    0x08", "#define LinkGridCell    0x07"))
    monkeypatch.setattr(prove, "CDIR", cdir)
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    assert prove.run_harness(out, out / "cases.bin", first_fail=True).returncode == 1
