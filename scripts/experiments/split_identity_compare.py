"""The split swing's play-identity proof (docs/split-swing-design.md 5.5): today's networks play the same with the split
off. Compares two `triforce eval-chain` outputs of the same team, seeds and act mode, one from the reference build
(r44-int before the split) and one from this branch, and a second run of the reference against the first, which
measures the machine's own run-to-run noise:

- every replay's INPUTS (every button of every frame), MASKS, TARGETS, REWARDS, STATES, EDITS and CHEATS byte for byte;
- every decision's chosen action and its room and frame, from `tf replay targets --decisions` with the numbers
  (probabilities, values) left out;
- every per-run JSON line field for field, but the decisions' float summaries (`surprisal`, `act_entropy`) and the
  DECISIONS and EVENTS bytes, which hold the network's floats: those may differ only as much as the reference differs
  from its own second run.

Usage: python scripts/experiments/split_identity_compare.py DIR TF
DIR holds ref.jsonl, ref-replays/, ref2.jsonl, ref2-replays/, new.jsonl, new-replays/; TF is the `tf` binary.
Exit 1 on any difference beyond the reference's own.
"""

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

HEADER_LEN = 48
ENTRY_LEN = 32
NAMES = {1: 'META', 2: 'SOURCE', 3: 'INPUTS', 4: 'EDITS', 5: 'CHEATS', 6: 'STATES', 7: 'EVENTS', 8: 'REWARDS',
         9: 'DECISIONS', 10: 'TARGETS', 11: 'MASKS', 12: 'INPUTS2'}
# The sections that hold the network's floats (values, distributions, entropies): run-to-run noise.
FLOAT_SECTIONS = {'DECISIONS', 'EVENTS'}
FLOAT_FIELDS = {'surprisal', 'act_entropy'}
NUMBER = re.compile(r'-?\d+\.\d+')


def sections(path: Path) -> dict:
    """A TFREPLAY file's sections by name (crates/replay/src/reader.rs `read_table`)."""
    data = path.read_bytes()
    count = struct.unpack_from('<H', data, 18)[0]
    out = {'frames': struct.unpack_from('<I', data, 12)[0]}
    for i in range(count):
        entry = HEADER_LEN + i * ENTRY_LEN
        kind = struct.unpack_from('<H', data, entry)[0]
        offset, length = struct.unpack_from('<QQ', data, entry + 16)
        out[NAMES.get(kind, str(kind))] = data[offset:offset + length]
    return out


def decisions(tf: str, path: Path) -> str:
    """The chosen actions, rooms and frames of every decision, the numbers masked."""
    text = subprocess.run([tf, 'replay', 'targets', '--decisions', str(path)], capture_output=True, text=True,
                          check=True).stdout
    return NUMBER.sub('#', text)


def runs(path: Path) -> dict:
    return {r['seed']: r for r in map(json.loads, path.read_text().splitlines())}


def strip(record: dict) -> dict:
    """A run record without the decisions' float summaries."""
    out = json.loads(json.dumps(record))
    for room in out.get('rooms', []):
        for key in FLOAT_FIELDS:
            room.get('decisions', {}).pop(key, None)
    return out


def compare(base: Path, other: str, tf: str) -> tuple[list, set, int]:
    """Problems of run `other` against `ref` beyond the floats, the float sections that differ, the frames compared."""
    a, b = runs(base / 'ref.jsonl'), runs(base / f'{other}.jsonl')
    problems = [f"seeds differ: {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
    problems += [f"seed {s}: run record differs" for s in sorted(set(a) & set(b)) if strip(a[s]) != strip(b[s])]
    floats, frames = set(), 0
    ref_files = sorted((base / 'ref-replays').glob('*.tfreplay'))
    for path in ref_files:
        twin = base / f'{other}-replays' / path.name
        if not twin.exists():
            problems.append(f"{path.name}: missing in {other}")
            continue
        x, y = sections(path), sections(twin)
        for key in sorted((set(x) | set(y)) - {'META'}):
            if x.get(key) != y.get(key):
                (floats.add(key) if key in FLOAT_SECTIONS else problems.append(f"{path.name}: {key} differs"))
        if decisions(tf, path) != decisions(tf, twin):
            problems.append(f"{path.name}: the decisions' actions differ")
        frames += x['frames']
    return problems, floats, frames


def main(directory: str, tf: str) -> int:
    base = Path(directory)
    noise_problems, noise, _ = compare(base, 'ref2', tf)
    problems, floats, frames = compare(base, 'new', tf)
    print(f"reference against its own second run: {len(noise_problems)} differences beyond floats; float sections "
          f"differing: {sorted(noise)}")
    for p in noise_problems + problems:
        print(p)
    extra = floats - noise
    if extra:
        print(f"float sections differing beyond the reference's own noise: {sorted(extra)}")
    ok = not problems and not extra and not noise_problems
    print(f"{len(runs(base / 'ref.jsonl'))} runs, {frames} frames: {'IDENTICAL' if ok else 'DIFFERENT'} (inputs, masks, "
          f"targets, rewards, states, every chosen action; the network's floats as the reference's own run-to-run)")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
