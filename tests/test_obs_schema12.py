"""Observation schema 12 (2.0.3.0, docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)"): the owner's rulings on the
hidden-knowledge audit (Dec 3). The game-side tests are Rust's (``crates/env/tests/hidden.rs``, on the walked states);
here the layout a network is built from, and **Ganon's room pinned**.

History: 2.0.3.0 pinned his room against schema 11 (the owner, Dec 3: nothing that changes Ganon's fight), a
fixture recorded on the schema 11 code (``ea0045af``) by Stage78 and, for schema 13's fireball pair, by Obs13 (Dec 8).
2.0.4.0 changes his fight on purpose (the owner, Dec 9: GanonScout's MASK arm goes in, ``specialists/d3first/
ganon.yaml`` ``obs: {ganon_masked: true}``): while he is invisible his row's heading, velocity and forecasts read as
any hidden object's and his target is the spot the watch's predictor names; the route's opening macro
(``routes.yaml`` ``ganon_opening``) makes the first decision SWORD W alone; the efficacy mask takes BOOMERANG and BOMB
out of his room; the target while a hit shows him is the corner camp (``zelda::objectives::ganon_tiles``).

So the fixture is recorded on 2.0.4.0's code (this module's ``--write``; GanonScout, Dec 9;
again by NoPickup on Dec 14, with the lead's word, from the new walk's state, 1x44 crossed without the boomerang)
from the walked ``d3first_9_42s_0`` with the generation's own task (``specialists/d3first/ganon.yaml``) less
its curriculum and reset draw (Link as the walk saved him: no red ring, 14 containers): an episode in which Link walks
down the target's wavefront and swings at it (seed 22: 105 decisions, Ganon blue for 48, shown after a hit for 18,
brown for 39; recorded twice, byte for byte the same), every observation hashed whole, key by key. The test replays the
recorded actions and must hash every observation the same. Never re-record to make it pass without the lead's word: a
difference is a change to Ganon's fight or to what the network sees of it.

2.0.6.0 (schema 14, docs/bomb-proximity.md, the lead's word, Dec 19): ``tests/fixtures/ganon_schema14.json`` replaces
``ganon_schema13.json``. The two wider blocks change every hash; with the new columns (``entity_features``' 41st,
``link``'s last 8) taken off, all 106 observations hashed as the schema 13 record did, and the new columns were 0 in
every one (no bomb in his room): his fight reads as it did.

Since 2.1.0.0 the episode starts from 2.0.6.1's door, kept beside the record (``tests/fixtures/ganon/``): a new walk's
door is another game and says nothing of what the network sees.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import triforce
from triforce import _native

RECORD = Path(__file__).parent / 'fixtures' / 'ganon_schema14.json'
STATES_DIR = Path(__file__).parent / 'fixtures' / 'ganon'
TASK = Path(triforce.__file__).parent.parent / 'specialists' / 'd3first' / 'ganon.yaml'
STATE = 'd3first_9_42s_0'
SEED = 22
STEPS = 260
KINDS, DIRECTIONS, DURATIONS = len(_native.ACTION_KINDS), 8, 4
MOVE, SWORD = _native.ACTION_KINDS.index('MOVE'), _native.ACTION_KINDS.index('SWORD')
# asm:ObjType, asm:ObjState, asm:ObjTimer of Ganon's slot (1): his phase, for the record's coverage note.
GANON, OBJ_TYPE, OBJ_STATE, OBJ_TIMER = 0x3E, 0x34F + 1, 0xAC + 1, 0x28 + 1


def _env():
    # The door's state itself, every time: no curriculum track (trajectories are not in the repository) and
    # no reset draw (no hearts or bombs table, no drop state: Link as that walk saved him), so the record hangs on no
    # table.
    config = _native.SpecialistConfig.load(str(TASK)).replace(curriculum={'enabled': False}, ram_randomization={})
    return _native.Env(config, start_state=STATE, states_dir=str(STATES_DIR), seed=SEED, strict_actions=False)


def _legal(mask, kind: int, direction: int, duration: int | None) -> bool:
    base = KINDS + KINDS * DIRECTIONS
    return bool(mask[kind] and mask[KINDS + kind * DIRECTIONS + direction]
                and (duration is None or mask[base + kind * DURATIONS + duration]))


def _action(obs: dict, step: int, rng) -> list:
    """Down the target's wavefront (MOVE 8 frames), a SWORD that way every third step; else a legal action drawn by
    ``rng`` (the scene, where Link is held, the opening's SWORD W, and wherever the wavefront gives no step)."""
    mask, target = np.asarray(obs['action_mask']), np.asarray(obs['target'])
    if target[:4].max() > 0:
        direction = int(target[:4].argmax())
        if step % 3 == 2 and _legal(mask, SWORD, direction, None):
            return [SWORD, direction, 0]
        if _legal(mask, MOVE, direction, 1):
            return [MOVE, direction, 1]
    kind = int(rng.choice(np.flatnonzero(mask[:KINDS])))
    dirs = np.flatnonzero(mask[KINDS + kind * DIRECTIONS:KINDS + (kind + 1) * DIRECTIONS])
    base = KINDS + KINDS * DIRECTIONS
    durs = np.flatnonzero(mask[base + kind * DURATIONS:base + (kind + 1) * DURATIONS])
    return [kind, int(rng.choice(dirs)) if len(dirs) else 0, int(rng.choice(durs)) if len(durs) else 0]


def _digest(obs: dict) -> str:
    sha = hashlib.sha256()
    for key in sorted(obs):
        value = np.ascontiguousarray(obs[key])
        sha.update(key.encode())
        sha.update(str(value.dtype).encode())
        sha.update(value.tobytes())
    return sha.hexdigest()


def _phase(ram) -> str:
    if ram[OBJ_TYPE] != GANON:
        return 'none'
    return 'brown' if ram[OBJ_STATE] else 'shown' if ram[OBJ_TIMER] else 'blue'


def _ram(env):
    return np.frombuffer(env.state.ram, dtype=np.uint8)


def record() -> dict:
    """The episode on the code that runs this: the actions taken, a hash a step, Ganon's phases."""
    env, rng = _env(), np.random.default_rng(SEED)
    obs, _ = env.reset(seed=SEED)
    actions, hashes, phases = [], [_digest(obs)], {}
    for step in range(STEPS):
        ram = _ram(env)
        phases[_phase(ram)] = phases.get(_phase(ram), 0) + 1
        action = _action(obs, step, rng)
        obs, _, terminated, truncated, _ = env.step(action)
        actions.append(action)
        hashes.append(_digest(obs))
        if terminated or truncated:
            break
    return {'obs_schema_version': _native.OBS_SCHEMA_VERSION, 'state': STATE, 'seed': SEED, 'actions': actions,
            'hashes': hashes, 'ganon_phases': phases}


def test_the_layout_is_schema_14s():
    """`ringleader` is no entity column; `frame_phase_*` stay where they were, the watched beat after them, then the
    Wallmasters' flush pixel (schema 13); the bomb proximity at the entities' end and the bomb block at `link`'s
    (schema 14, docs/bomb-proximity.md)."""
    assert _native.OBS_SCHEMA_VERSION == 14 and _native.OLDEST_OBS_SCHEMA == 14
    entity, room = list(_native.ENTITY_FEATURES), list(_native.ROOM_STATE_FEATURES)
    link = list(_native.LINK_FEATURES)
    assert 'ringleader' not in entity and entity[-2:] == ['in_line', 'bomb_proximity']
    assert 'trigger_ringleader' in room, 'the room is still known as a ringleader room'
    assert room[-7:] == ['frame_phase_32', 'frame_phase_64', 'wallmaster_cooldown', 'wallmaster_lure',
                         'shot_beat_known', 'shot_beat_time', 'wallmaster_flush']
    assert link[-9:] == ['shove_frames', *(f'bomb_{b}_{c}' for b in ('fuse', 'blast')
                                           for c in ('live', 'dx', 'dy', 'frames'))]
    assert tuple(_native.OBS_SPEC['entity_features']['shape']) == (12, len(entity)) == (12, 41)
    assert tuple(_native.OBS_SPEC['room_state']['shape']) == (len(room),) == (92,)
    assert tuple(_native.OBS_SPEC['link']['shape']) == (len(link),) == (104,)


def test_ganons_room_reads_as_recorded():
    recorded = json.loads(RECORD.read_text(encoding='utf-8'))
    assert recorded['obs_schema_version'] == _native.OBS_SCHEMA_VERSION, 'the record is this schema\'s'
    phases = recorded['ganon_phases']
    assert phases['blue'] > 40 and phases['shown'] > 10 and phases['brown'] > 10, 'the record covers his phases'
    assert _native.SpecialistConfig.load(str(TASK)).to_dict()['obs']['ganon_masked'], 'the generation hides him'
    env = _env()
    obs, _ = env.reset(seed=recorded['seed'])
    for step, want in enumerate(recorded['hashes']):
        assert _digest(obs) == want, f'step {step}: Ganon\'s room no longer reads as recorded'
        if step < len(recorded['actions']):
            obs, _, _, _, _ = env.step(recorded['actions'][step])


def main(argv=None) -> int:
    """``--write PATH``: record the episode (the module docstring: only with the lead's word)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', type=Path, required=True)
    args = parser.parse_args(argv)
    recorded = record()
    args.write.write_text(json.dumps(recorded, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f"{args.write}: {len(recorded['hashes'])} observations, Ganon's phases {recorded['ganon_phases']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
