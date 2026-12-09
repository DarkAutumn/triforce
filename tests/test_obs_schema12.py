"""Observation schema 12 (2.0.3.0, docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)"): the owner's rulings on the
hidden-knowledge audit (Dec 3). The game-side tests are Rust's (``crates/env/tests/hidden.rs``, on the walked states);
here the layout a network is built from, and **Ganon's room pinned against schema 11**.

The owner, Dec 3: nothing that changes Ganon's fight ("it's a big problem but that fight is going to be so annoying
without it"). ``tests/fixtures/ganon_schema11.json`` was recorded on the schema 11 code (a worktree at ``ea0045af``)
with this module's ``--write``, re-recorded by Stage78 (Dec 4) from 2.0.3.0's walked
``d3first_9_42s_0`` (no red ring, 14 containers; its machine alone, as a version 6 file, for that code): an episode
of the ``ganon`` task with no reset draw (Link as the walk saved him; the first record drew from the old chain
table's 9:0x42 hearts) in which Link walks down the target's wavefront and swings at it (seed 22: 140 decisions,
Ganon blue for 59 of them, the scene and the fight invisible, shown after a hit for 16, brown for 65, an arrow shot
at him; without the ring his touch kills the script on seeds 0, 1, 3, 4), every observation hashed step by step over
every schema 11 column but ``ringleader`` (0 in his room: its secret trigger is the last boss's). The test replays
the recorded actions on this code and hashes the same columns by name: in his room the frame phase, his row, heading
and forecasts, the target and everything else read bit for bit as schema 11 read them; the columns schema 12 added
are 0 there. The episode's last observation is no longer his room (after the kill Link walks out north into
9:0x32): there schema 12 reads the frame counter no more (0, as in every room but his), and with schema 11's formula
put back from RAM's counter and schema 11's target (none: that code's route is the red ring's, where this Link is
off the route) it hashes as recorded. Never re-record on this code to make the test pass: a difference is a change
to Ganon's fight.

Schema 13 (2.0.4.0; the lead, Dec 8: the pin's rule was 2.0.3.0's, and reading fireballs right is the point of O2,
docs/observation-2.0.4.0.md §2): a fireball's velocity and touch forecasts are now its own pair after its hold, his
`$56` fireballs included, so the rows of the slots holding a fireball (`$55`/`$56`) in `entity_contact` and
`entity_threat` are left out of the hash on both sides (`_fireballs_out`); everything else in his room stays pinned
bit for bit. Obs13 re-recorded the fixture on the schema 11 code (``ea0045af``) with that mask (Dec 8; the same state's
machine alone, its watch section dropped, as a version 6 file): the same actions and phases, and the 94 of 141 hashes
whose observation holds no fireball as before. GanonScout's ruling on hiding his position while he is invisible may
change this pin again.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import triforce
from triforce import _native

RECORD = Path(__file__).parent / 'fixtures' / 'ganon_schema11.json'
STATES_DIR = Path(triforce.__file__).parent / 'states'
STATE = 'd3first_9_42s_0'
SEED = 22
STEPS = 260
KINDS, DIRECTIONS, DURATIONS = len(_native.ACTION_KINDS), 8, 4
MOVE, SWORD = _native.ACTION_KINDS.index('MOVE'), _native.ACTION_KINDS.index('SWORD')
# The vector keys whose columns are named; schema 12 removed one of `entity_features` and added two to `room_state`.
NAMED = {'entity_features': 'ENTITY_FEATURES', 'room_state': 'ROOM_STATE_FEATURES'}
REMOVED = {'entity_features': ('ringleader',)}
ADDED = {'room_state': ('shot_beat_known', 'shot_beat_time', 'wallmaster_flush')}
# Schema 13 (O2): the fireballs' rows of these keys are not hashed (the module docstring).
FIREBALLS, FIREBALL_KEYS = (0x55, 0x56), ('entity_contact', 'entity_threat')
# asm:ObjType, asm:ObjState, asm:ObjTimer of Ganon's slot (1): his phase, for the record's coverage note.
GANON, OBJ_TYPE, OBJ_STATE, OBJ_TIMER = 0x3E, 0x34F + 1, 0xAC + 1, 0x28 + 1
# asm:CurLevel, asm:RoomId, asm:FrameCounter: Ganon's room is 9:0x42, the only room whose frame phase is read.
LEVEL, ROOM_ID, FRAME_COUNTER, GANONS_ROOM = 0x10, 0xEB, 0x15, (9, 0x42)
PHASES = ('frame_phase_32', 'frame_phase_64')


def _env():
    # The walked pre-entry state itself, every time: no curriculum track (trajectories are not in the repository) and
    # no reset draw (no hearts or bombs table, no drop state: Link as the walk saved him), so the record hangs on no
    # table either code reads. 2.0.4.0's efficacy mask (`items.efficacy`, O4) takes BOOMERANG out of his room from the
    # first decision on, a mask change the schema 11 code could not record; with the switch off this episode is
    # schema 11's bit for bit (EffMask's step-by-step comparison against the pre-mask build, Dec 8: with it on, the
    # first and only kind of difference is BOOMERANG's mask bits, no observation column).
    config = _native.SpecialistConfig.load('ganon').replace(curriculum={'enabled': False}, ram_randomization={})
    config = config.replace(items={**config.to_dict()['items'], 'efficacy': False})
    return _native.Env(config, start_state=STATE, states_dir=str(STATES_DIR), seed=SEED, strict_actions=False)


def _legal(mask, kind: int, direction: int, duration: int | None) -> bool:
    base = KINDS + KINDS * DIRECTIONS
    return bool(mask[kind] and mask[KINDS + kind * DIRECTIONS + direction]
                and (duration is None or mask[base + kind * DURATIONS + duration]))


def _action(obs: dict, step: int, rng) -> list:
    """Down the target's wavefront (MOVE 8 frames), a SWORD that way every third step; else a legal action drawn by
    ``rng`` (the scene, where Link is held, and wherever the wavefront gives no step)."""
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


def _columns(obs: dict, columns: dict, ram) -> dict:
    """``obs`` with each named key cut to the recorded columns, by name, and the fireballs out (`_fireballs_out`)."""
    cut = {}
    for key, value in obs.items():
        value = np.asarray(value)
        if key in columns:
            names = list(getattr(_native, NAMED[key]))
            value = value[..., [names.index(name) for name in columns[key]]]
        cut[key] = value
    return _fireballs_out(cut, ram)


def _fireballs_out(cut: dict, ram) -> dict:
    """``cut`` with the rows of observation slots whose RAM object slot (`i + 1`) holds a fireball zeroed in
    `FIREBALL_KEYS`: schema 13 reads them by their own pair (O2)."""
    rows = [i for i in range(11) if int(ram[0x34F + i + 1]) in FIREBALLS]
    for key in FIREBALL_KEYS:
        if key in cut and rows:
            cut[key] = np.array(cut[key], copy=True)
            cut[key][rows] = 0
    return cut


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
    """The episode on the code that runs this: the columns hashed, the actions taken, a hash a step."""
    columns = {key: [name for name in getattr(_native, attr) if name not in REMOVED.get(key, ())]
               for key, attr in NAMED.items()}
    env, rng = _env(), np.random.default_rng(SEED)
    obs, _ = env.reset(seed=SEED)
    actions, hashes, phases = [], [_digest(_columns(obs, columns, _ram(env)))], {}
    for step in range(STEPS):
        ram = _ram(env)
        phases[_phase(ram)] = phases.get(_phase(ram), 0) + 1
        action = _action(obs, step, rng)
        obs, _, terminated, truncated, _ = env.step(action)
        actions.append(action)
        hashes.append(_digest(_columns(obs, columns, _ram(env))))
        if terminated or truncated:
            break
    return {'obs_schema_version': _native.OBS_SCHEMA_VERSION, 'state': STATE, 'seed': SEED, 'columns': columns,
            'actions': actions, 'hashes': hashes, 'ganon_phases': phases}


def test_the_layout_is_schema_13s():
    """`ringleader` is no entity column; `frame_phase_*` stay where they were, the watched beat after them, then the
    Wallmasters' flush pixel (schema 13)."""
    assert _native.OBS_SCHEMA_VERSION == 13 and _native.OLDEST_OBS_SCHEMA == 13
    entity, room = list(_native.ENTITY_FEATURES), list(_native.ROOM_STATE_FEATURES)
    assert 'ringleader' not in entity and entity[-1] == 'in_line'
    assert 'trigger_ringleader' in room, 'the room is still known as a ringleader room'
    assert room[-7:] == ['frame_phase_32', 'frame_phase_64', 'wallmaster_cooldown', 'wallmaster_lure',
                         'shot_beat_known', 'shot_beat_time', 'wallmaster_flush']
    assert tuple(_native.OBS_SPEC['entity_features']['shape']) == (12, len(entity)) == (12, 40)
    assert tuple(_native.OBS_SPEC['room_state']['shape']) == (len(room),) == (92,)


# GanonScout (Dec 8, a scouting branch, never landed as it is): the scout changes Ganon's fight on purpose, in both of
# its arms: BOOMERANG never offered in 9x42 (game.yaml `no_boomerang`: the mask), the opening walk-stab the engine
# plays (routes.yaml `macros: {ganon_opening: true}`: the first decision's mask is SWORD W alone) and the corner camp
# as the target while a hit shows him (zelda::objectives::ganon_tiles). Ganon's room cannot read as schema 11 read it;
# a landing of the scout records his room again on its own code (the module docstring's rule is about the observation
# code, which the scout leaves as it was where `obs.ganon_masked` is off).
@pytest.mark.xfail(strict=True, reason="GanonScout changes Ganon's fight on purpose: mask, opening, camp target")
def test_ganons_room_reads_as_schema_11_read_it():
    recorded = json.loads(RECORD.read_text(encoding='utf-8'))
    assert recorded['obs_schema_version'] == 11, 'the record is schema 11 code\'s'
    phases = recorded['ganon_phases']
    assert phases['blue'] > 50 and phases['shown'] > 10 and phases['brown'] > 10, 'the record covers his phases'
    columns = recorded['columns']
    for key, attr in NAMED.items():
        want = [name for name in getattr(_native, attr) if name not in ADDED.get(key, ())]
        assert columns[key] == want, f'{key}: schema 12 holds every other schema 11 column, in order'
    added = [list(_native.ROOM_STATE_FEATURES).index(name) for name in ADDED['room_state']]
    phase = [columns['room_state'].index(name) for name in PHASES]
    env = _env()
    obs, _ = env.reset(seed=recorded['seed'])
    outside = []
    for step, want in enumerate(recorded['hashes']):
        ram = np.frombuffer(env.state.ram, dtype=np.uint8)
        cut = _columns(obs, columns, ram)
        if (int(ram[LEVEL]), int(ram[ROOM_ID])) != GANONS_ROOM:
            # Outside his room the counter is not read; schema 11 read it everywhere.
            outside.append(step)
            assert not cut['room_state'][phase].any(), f'step {step}: the frame phase outside Ganon\'s room'
            counter = int(ram[FRAME_COUNTER])
            cut['room_state'][phase] = [(counter & 0x1F) / 32.0, (counter & 0x3F) / 64.0]
            # Schema 11's code holds the red ring's route, where this walk's Link (14 containers, no ring) is off the
            # route: 9:0x32 had no target there (`target_features` without a wavefront). On 2.0.3.0's route it is
            # the route's last step, Zelda the target.
            target = np.asarray(cut['target'])
            assert target[:4].any(), f'step {step}: 9:0x32 is the route\'s, a wavefront to Zelda'
            cut['target'] = np.eye(len(target), dtype=target.dtype)[4]
        assert _digest(cut) == want, f'step {step}: Ganon\'s room no longer reads as schema 11 did'
        assert not np.asarray(obs['room_state'])[added].any(), f'step {step}: no Blue Wizzrobe, no watched beat'
        if step < len(recorded['actions']):
            obs, _, _, _, _ = env.step(recorded['actions'][step])
    assert outside == [len(recorded['hashes']) - 1], 'only the last observation, Link out north, leaves his room'


def main(argv=None) -> int:
    """``--write PATH``: record the episode. On schema 11 code only (the module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', type=Path, required=True)
    args = parser.parse_args(argv)
    if _native.OBS_SCHEMA_VERSION != 11:
        parser.error(f'this code is schema {_native.OBS_SCHEMA_VERSION}: the record is schema 11 code\'s')
    recorded = record()
    args.write.write_text(json.dumps(recorded, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f"{args.write}: {len(recorded['hashes'])} observations, Ganon's phases {recorded['ganon_phases']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
