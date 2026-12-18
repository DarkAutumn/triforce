"""PPOPrep205: a family's harvested pool for an arm's --select (ppo_tasks.py: the absolute paths of the state files,
one a line): some doors' arrivals only within a band of bombs on arrival, the family's other doors as they are.

    python select_arrivals.py HARVEST_FAMILY_DIR CHAIN.jsonl --door 5_24e:0-3 --door 7_1cw --door 7_39s
                              [--same-as OTHER_FAMILY_DIR] --out LIST.txt

A ``DOOR:LO-HI`` door keeps the arrivals entered with LO to HI bombs (inclusive); a bare ``DOOR`` keeps every arrival,
or, with --same-as, exactly the arrivals OTHER_FAMILY_DIR holds at that door (a twin arm's pool: the same states as
the arm it is a twin of, which drew them from the same games at most 300 a door). Every door of the family must be
named: a door left out would get no harvested start (lab.train's ``harvested.gaps``; the draw picks a door first,
then a state). The bombs come from the chain records the harvest's replays were played with: a state
``d3first_<door>_h<seed>_<index>.state`` is run ``seed``'s room record ``index`` (``arrivals.run_arrivals``'s record
index), whose ``bombs_in`` it reads; the record's room is checked against the door.

Prints each door's arrivals by bombs on arrival and how many were kept."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('folder', type=Path, help="a harvest's family folder (HARVEST/boss-digdogger)")
p.add_argument('chain', help="the whole-game chain jsonl the harvest's replays were recorded with")
p.add_argument('--door', action='append', required=True, help="DOOR[:LO-HI], a door as the states name it (5_24e)")
p.add_argument('--same-as', type=Path, default=None)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
runs = {r['seed']: r['rooms'] for r in map(json.loads, open(a.chain, encoding='utf-8'))}
name = re.compile(r'^d3first_(\d)_([0-9a-f]{2})([a-z]+(?:_v\d+)?)_h(\d+)_(\d+)$')
states = defaultdict(list)
for state in sorted(a.folder.glob('d3first_*.state')):
    m = name.match(state.stem)
    assert m, f"{state.name}: not a harvested arrival's name"
    states[f'{m[1]}_{m[2]}{m[3]}'].append((state, m))
doors = dict(d.partition(':')[::2] for d in a.door)
assert set(doors) == set(states), f"name every door of {a.folder}: named {sorted(doors)}, it holds {sorted(states)}"
chosen = []
for door, band in doors.items():
    by_bombs, kept = Counter(), []
    lo, hi = (int(x) for x in band.split('-')) if band else (None, None)
    same = {p.name for p in a.same_as.glob(f'd3first_{door}_h*.state')} if a.same_as and not band else None
    for state, m in states[door]:
        rooms = runs.get(int(m[4]))
        index = int(m[5])
        record = rooms[index] if rooms is not None and index < len(rooms) else None
        assert record is not None and (record['level'], int(record['room'], 16)) == (int(m[1]), int(m[2], 16)), \
            f"{state.name}: no matching room record in {a.chain}"
        by_bombs[record['bombs_in']] += 1
        if (band and lo <= record['bombs_in'] <= hi) or (not band and (same is None or state.name in same)):
            kept.append(str(state.resolve()))
    assert kept, f"{door}: nothing kept"
    if same is not None:
        assert len(kept) == len(same), f"{door}: {len(same)} states in {a.same_as}, {len(kept)} of them here"
    chosen += kept
    print(f"{door}: {sum(by_bombs.values())} arrivals, by bombs on arrival {dict(sorted(by_bombs.items()))}; "
          f"kept {len(kept)}" + (f" with {band} bombs" if band else ' (as --same-as)' if same is not None else ''))
a.out.write_text(''.join(f'{s}\n' for s in chosen))
print(f"{len(chosen)} states -> {a.out}")
