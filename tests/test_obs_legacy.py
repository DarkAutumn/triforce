"""The schema 5 columns keep computing what they did (decisions 2026-11-16, docs/architecture.md "Observation"): every
schema 5 column (`convert.old_names`: the current names without the ones later schemas added), over every recorded
family's start states and 50 seeded steps each, hashes as `tests/fixtures/obs_schema5.json` holds.

The record began on the schema 5 code (1.5.0.0) and has since moved only where a change was shown, by a step-by-step
comparison of the same seeds with the test's own procedure, to move nothing but what it meant to: the route vocabulary
(round 26), the bomb rules, the rooms that left the route (round 31: their 21 states are gone from the traces), the
weapon rooms and the heart encoding (2.0.0.15-16), round 40's closing frame, item targets and line, the doorway band
(Rooms49), the Like-Like hold (Wizz50), shoves and catch poses (Noops52, FableNoops), rupee counts (Inspect817), bombs
offered on demand instead of written in on entering a `requires_bombs` room (Econ58, 2.0.2.0: the bomb columns),
action schema 4 (Act58, 2.0.2.0: WAIT's direction and lengths, the off-grid MOVE rule and the target walked from the
press point; every trace first differs in the mask, or the mask and the target, and the seeded draws follow),
observation schema 12 (Hidden65, 2.0.3.0: a Leever under ground and the Zora before its mound are shown where they
were last drawn, without a facing; 108 of the 592 traces moved, in 1,291 values, each a position, velocity or facing
column of a Leever or Zora that is not drawn or the velocity of one on its first drawn observation after; the actions
drawn, the game and every other key and column were equal step by step), the wavefront's one vertical rule (M28,
2.0.3.0, target85: 3 traces moved, in 13 `target` values of 7 observations: ow-moblin `0_4dw_2` blank to S, ow-octorok
`0_78w_1` E to N on three steps, ow-peahat `0_1fn_2` a distance of 23 to 21 on three; the actions, the RAM and every
other key were equal step by step), the cheated bomb selected on B (R4, 2.0.4.0, BombMenu: 1 trace of 592 moved,
boss-manhandla `3_4dw_2`; it first differs at step 30, the on-demand BOMB S with an empty bag and B on slot 0, which
spends 0 item-screen frames instead of 124 and leaves every key and column equal, the RAM differing only where the
paused frames run on (the frame counter, the random numbers `$18-$24`, timers, sound, the sprite buffer, monster
counters the draws drive); the monsters move apart from step 31 and the seeded draws from step 43), 2.0.4.0's
masks (EffMask, Dec 8: O4's efficacy mask and W7's BEAMS where the game makes no shot; 117 of the 592 traces moved,
each first in the mask alone, against the pre-mask build step by step: 41 BOOMERANG taken away where nothing it hurts
or stuns lives (Darknuts, Manhandla, Aquamentus, Gleeok, Pols Voice, Dodongo, the big Digdogger; R4's `3_4dw_2`
among them, from its step 1), 3 BOMB taken away (no monster spawned yet, a wall no route bombs), 1 BOMB added (5:0x24,
the big Digdogger in his spawn cloud), 72 BEAMS W or E made SWORD where the shot is deleted (the overworld's edges, a
dungeon's W column); with BOMB's bits the `link` column `bomb_usable` alone moved with them), and 2.0.4.0's ladder
path map (LadderStuck, Dec 9: the target takes no first step onto a ladder that leads nowhere, and a tile Link stands
on only on such a ladder is never closer than the bank it is laid from; 6 of the 592 traces moved, in 103 `target`
values of 47 observations, against r44-int without it step by step: ow-zora `0_5fe_0`, `0_5fe_1` (after 0x5F's wrap
landing the first step S or N onto wide water became W, the ladder clip or back onto the heart's platform),
`0_5fs_0` (N onto a half-water tile, now 19 from its bank, became W), vire `4_31e_2` (4:0x31, N onto the water strip
became W, or no step where only that one was lower), zol `5_57w_1` and gibdo `5_26e_0` (Link on a dead-end ladder
tile: no step or no distance became the step back off it); the actions, the RAM and every other key were equal), and
1:0x44 crossed without its fight (NoPickup, Dec 13, the owner: the boomerang is never taken; `treasure: refuse,
clear: false` on every route): goriya's `1_44w_0`, `1_44w_1`, `1_44w_2` moved, in `objective` and `target` alone on
every step (the fight's objective became the walk to the E door: 51, 7 and 51 steps, 327 and 389 values), against the
same build with the old routes.yaml step by step; the actions, the RAM, the mask and every other key were equal, and
no ladder clip off the screen (Dec 27: CLIP E from 0x5F's platform ended in the water at its E edge): ow-zora's
`0_5fe_0` and `0_5fe_1` moved, first in CLIP E's bits of the mask and `link`'s `clip_usable_E` alone (steps 3 and 20); the
actions and the RAM were equal until a draw from the smaller mask fell out otherwise (steps 17 and 22).
Each change's comparison is in the commit that recorded it. Before 2.0.2.0 they were kept as layers of per-change
hashes over the first record; the fixture now holds the current hashes alone.
Never re-record (`--write`) to make this test pass: re-record only after such a comparison, and say what moved.

A family's trace order (a state's seed is its place in the sorted list of the first record, `order`, so states added
or deleted since shift nothing) and its clips share (`RECORDED_OFF_SHARE`) are the first record's; the traces are
`d2first`'s states (phase X: a family's `d3first_*` states are another route's, drawn with its own tables)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from triforce import _native, convert
from triforce.specialist import list_specialists

from .conftest import REPO_STATES_DIR

RECORD = Path(__file__).parent / 'fixtures' / 'obs_schema5.json'
STEPS = 50
KINDS, DIRECTIONS, DURATIONS = 11, 8, 4
# A trace's run-time clips switch is drawn at the family's `clips.off_share`, and with it whether CLIP is in the mask
# its steps are drawn from.  The record was made at the shares of 1.5.0.0; the owner's decision of Nov 18 (no episode
# with CLIP masked: `off_share: 0` as a family is next trained) changed these yamls, so their traces are played at
# the recorded share.  No column's computation is involved.
RECORDED_OFF_SHARE = {'darknut': 0.5, 'ow-boulder': 0.5, 'ow-leever': 0.5, 'ow-lynel': 0.5, 'ow-moblin': 0.75,
                      'ow-zora': 0.75, 'stalfos-keese-gel': 0.5, 'vire': 0.5}


# asm:InvRupees ($66D): schema 11 (2.0.2.0, docs/observation-2.0.2.0.md) made `link` `rupees` read the purse
# (`InvRupees` + to add − to subtract); the hash takes the column as schema 5 computed it, `InvRupees` / 255 from the
# env's RAM, so every trace hashes as recorded and only that column's meaning moved (ow-octorok's and vire's traces
# that count a rupee in differed without it, in the test's first run on schema 11).
INV_RUPEES = 0x66D


def _old_columns(obs: dict, ram) -> dict:
    """``obs`` with only the schema 5 keys (schema 7's new keys left out) and columns (by name) of the widened keys,
    `rupees` as schema 5 read it from ``ram``."""
    old = {key: value for key, value in obs.items() if key in convert.OBS_SPEC}
    for key in ('entity_features', 'link', 'room_state'):
        names = convert.FEATURE_NAMES[key]
        old[key] = np.asarray(obs[key])[..., [names.index(n) for n in convert.old_names(key)]]
    old['link'][convert.old_names('link').index('rupees')] = np.float32(int(ram[INV_RUPEES]) / 255.0)
    return old


def _digest(sha, obs: dict) -> None:
    for key in sorted(obs):
        value = np.ascontiguousarray(np.asarray(obs[key]))
        sha.update(key.encode())
        sha.update(str(value.dtype).encode())
        sha.update(value.tobytes())


def _action(mask, rng) -> list:
    """A legal (kind, direction, duration) of the flat ``mask``, drawn by ``rng`` (0 for a head that doesn't apply)."""
    mask = np.asarray(mask)
    kinds = np.flatnonzero(mask[:KINDS])
    kind = int(rng.choice(kinds))
    dirs = np.flatnonzero(mask[KINDS + kind * DIRECTIONS:KINDS + (kind + 1) * DIRECTIONS])
    base = KINDS + KINDS * DIRECTIONS
    durs = np.flatnonzero(mask[base + kind * DURATIONS:base + (kind + 1) * DURATIONS])
    return [kind, int(rng.choice(dirs)) if len(dirs) else 0, int(rng.choice(durs)) if len(durs) else 0]


def family_hashes(name: str, order: list) -> dict:
    """{start state file name: sha256 of the schema 5 columns of the reset and ``STEPS`` steps from it}, over the
    family's start states named in ``order`` (file names), each seeded by its place there."""
    config = _native.SpecialistConfig.load(name).replace(state_routes=['d2first'])
    if name in RECORDED_OFF_SHARE:
        config = config.replace(clips={'enabled': True, 'off_share': RECORDED_OFF_SHARE[name]})
    env = _native.Env(config, states_dir=str(REPO_STATES_DIR), seed=0, strict_actions=False)
    out = {}
    paths = sorted(env.config.resolve_start_states(str(REPO_STATES_DIR)))
    for path in [path for path in paths if Path(path).name in order]:
        index = order.index(Path(path).name)
        rng = np.random.default_rng(index)
        sha = hashlib.sha256()
        obs, _ = env.reset(seed=index, options={'start_state': path})
        _digest(sha, _old_columns(obs, np.frombuffer(env.state.ram, dtype=np.uint8)))
        for _ in range(STEPS):
            obs, _, terminated, truncated, _ = env.step(_action(obs['action_mask'], rng))
            _digest(sha, _old_columns(obs, np.frombuffer(env.state.ram, dtype=np.uint8)))
            if terminated or truncated:
                break
        out[Path(path).name] = sha.hexdigest()
    return out


def _record() -> dict:
    return json.loads(RECORD.read_text(encoding='utf-8'))


def _families() -> list[str]:
    return sorted(list_specialists())


@pytest.mark.parametrize('name', _families())
def test_schema5_columns_are_unchanged(name):
    record = _record()['families'].get(name)
    if record is None:
        pytest.skip(f"{name}: no schema 5 record (a family added after the record)")
    hashes = record['hashes']
    if name == 'ow-zora':
        # 2.0.5.0 (the owner, Dec 10): 0x27 and 0x28 moved to ow-peahat; the record's other ow-zora traces stand.
        hashes = {k: v for k, v in hashes.items() if not k.startswith(('0_27', '0_28'))}
    assert family_hashes(name, record['order']) == hashes


def main(argv=None) -> int:
    """``--write``: record the current hashes over the record's traces, after a step-by-step comparison showed the
    change moved only what it meant to (the module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args(argv)
    if not args.write:
        parser.error('--write records the hashes')
    record = _record()
    for name, family in record['families'].items():
        family['hashes'] = family_hashes(name, family['order'])
    RECORD.write_text(json.dumps(record, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(f"{RECORD}: {sum(len(f['hashes']) for f in record['families'].values())} traces")
    return 0


if __name__ == '__main__':
    sys.exit(main())
