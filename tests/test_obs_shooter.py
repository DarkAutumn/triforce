"""Observation schema 11's shooter and blue Wizzrobe inputs (docs/observation-2.0.2.0.md; ``entity_shooter`` since
schema 10, round40.md "The Goriya teacher", "Every shooter"): always filled, no switch; against recorded games, with a
``_native.Watch`` fed every frame as the engine's machine feeds its own, the shot rules (``zelda::shooter``) never
let a Goriya throw where they said it could not, are sure exactly where it does, weigh a blue Goriya's timer by the
catch's chances (calibrated) and give a red one's throws its gate's chance; they say every shot of the walking
shooters (Lynels, Moblins, Octoroks), the Zora, Aquamentus, Gohma and the red Wizzrobe on the frame before it and
through the 16 frames before it, with the walking shooters' random gates read from the game's own register; and a
blue Wizzrobe's stand, turn and landing come as its row said."""

import functools
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from triforce import _native
from triforce.observation import ENTITY_SHOOTER_FEATURES, ENTITY_WIZZROBE_FEATURES, observation_space
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / 'corpus' / 'replays' / 'golden-d3first-51-networks.tfreplay'
GOLDEN_D2 = ROOT / 'corpus' / 'replays' / 'golden-d2first-34-networks.tfreplay'
ACTIONS = ['WAIT 8', 'MOVE N 8', 'SWORD N', 'MOVE W 8', 'WAIT 16', 'MOVE E 8', 'SWORD E', 'MOVE S 8']
OBJ_TYPE, OBJ_DIR, OBJ_STATE, OBJ_SHOVE_DIR, OBJ_GRID_OFFSET = 0x34F, 0x98, 0xAC, 0xC0, 0x394
CHASE_X, CHASE_Y, GAME_MODE = 0x61, 0x62, 0x12
# `_native.Watch.shooter_probe` columns.
P_COVERED, P_LOADED, P_TIME, P_WILL, P_MAY, P_HEAT = range(6)
# The types `zelda::shooter::throw` covers.
COVERED = (0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x11, 0x3D, 0x33, 0x34, 0x24)
BLUE_WIZZROBE = 0x23


def _play(family: str, state: str, actions=ACTIONS, steps: int = 60):
    config = load_specialist(family)
    env = _native.Env(config, start_state=state, seed=3, strict_actions=False, states_dir=REPO_STATES_DIR)
    obs, _ = env.reset(seed=3)
    out = []
    for step in range(steps):
        out.append(obs)
        obs, _, terminated, truncated, _ = env.step(actions[step % len(actions)])
        if terminated or truncated:
            break
    return out


@pytest.mark.parametrize('family, state, types, actions', [
    ('goriya', '7_1bw_0', (0x05,), ACTIONS),
    ('ow-moblin', '0_52e_0', (0x03, 0x04), ['WAIT 8', 'SWORD W', 'MOVE W 8', 'WAIT 16', 'SWORD N', 'MOVE E 8'])])
def test_the_blocks_are_filled_without_a_switch_for_the_covered_types_only(family, state, types, actions):
    """7x1b's Blue Goriyas and 0x52's Moblins, on the bare task (no `obs` switch): `entity_shooter` fills the covered
    shooters' rows and nothing else, `entity_wizzrobe` only a blue Wizzrobe's, both inside the space."""
    run = _play(family, state, actions)
    assert len(run) > 10
    space = observation_space()
    seen = np.zeros(len(ENTITY_SHOOTER_FEATURES))
    for obs in run:
        assert space['entity_shooter'].contains(obs['entity_shooter'])
        assert space['entity_wizzrobe'].contains(obs['entity_wizzrobe'])
        covered = np.isin(obs['entity_types'], COVERED)
        assert not obs['entity_shooter'][~covered].any(), "only the covered shooters' rows"
        assert not obs['entity_wizzrobe'][obs['entity_types'] != BLUE_WIZZROBE].any()
        seen = np.maximum(seen, obs['entity_shooter'][np.isin(obs['entity_types'], types)].max(axis=0, initial=0))
    names = list(ENTITY_SHOOTER_FEATURES)
    assert seen[names.index('loaded')] == 1 and seen[names.index('throw_time')] > 0, f"{state}'s shooters hold"


def _kept_shove(ram, s) -> bool:
    """A knockback the game keeps (asm:Shove_Update drops one across the facing axis off a grid point on its first
    frame): the only knockback whose end the rule does not walk exactly (a wall can end it sooner)."""
    shove = int(ram[OBJ_SHOVE_DIR + s])
    across = shove & (0x0C if ram[OBJ_DIR + s] < 3 else 0x03)
    return shove != 0 and not (shove & 0x80 and across and ram[OBJ_GRID_OFFSET + s] != 0)


@functools.lru_cache(maxsize=None)
def _goriyas(path: Path) -> dict:
    """Every frame of a recorded game in a Goriya room, the watch fed every frame: per Goriya and frame before, the
    probe against the throw (a throw: ObjState bit 7 rising), the excuses where the rule's input moved under it in the
    frame (the chase target moved and the Goriya decides on a grid point that frame, Link's own move first; a knockback
    the game keeps, which a wall may cut short), the frames the watch could not see the rule's input (schema 11: its
    "wants to shoot" in doubt, or the chase target its belief favoured not the game's: ``unseen``), and each blue
    throw's 15 frames before."""
    player = _native.ReplayPlayer(path.read_bytes())
    watch = _native.Watch()
    out = {'blue_said_never': 0, 'blue_sure': np.zeros(2, int), 'blue_calibration': [0.0, 0],
           'red_never': 0, 'red_sure': np.zeros(2, int), 'red_heat_after_throw': [], 'red_heat_rises': [0, 0],
           'excused': 0, 'unseen': 0, 'frames': 0, 'throws': [], 'history': {}}
    prev = None
    while player.frame < player.frames:
        player.step(1, False)
        image = np.asarray(player.ram(), dtype=np.uint8).copy()
        ram = image[:0x800]
        watch.frame(image[None])                    # with the room's tiles, as the engine's machine feeds it
        types = ram[OBJ_TYPE + 1:OBJ_TYPE + 12]
        if ram[GAME_MODE] != 5 or not np.isin(types, (0x05, 0x06)).any():
            prev = None
            continue
        probe = watch.shooter_probe(ram[None])[0]
        wishes = watch.slot_probe()[:, 4]
        belief = watch.belief_probe(ram[None])[0]
        target_seen = (int(belief[2]), int(belief[3])) == (int(ram[CHASE_X]), int(ram[CHASE_Y]))
        room = bool(np.any(types == 0)) and ram[0x34C] < 4
        out['history'][player.frame] = ((int(ram[CHASE_X]), int(ram[CHASE_Y])), room,
                                        {s: (float(probe[s - 1][P_WILL]), _kept_shove(ram, s),
                                             not target_seen or wishes[s - 1] not in (0.0, 1.0))
                                         for s in range(1, 12) if ram[OBJ_TYPE + s] == 0x05})
        if prev is not None:
            pram, pprobe, pwishes, ptarget_seen = prev
            for s in range(1, 12):
                t = pram[OBJ_TYPE + s]
                if t not in (0x05, 0x06) or ram[OBJ_TYPE + s] != t:
                    continue
                row = pprobe[s - 1]
                out['frames'] += 1
                threw = not pram[OBJ_STATE + s] & 0x80 and bool(ram[OBJ_STATE + s] & 0x80)
                may = float(row[P_MAY])
                if threw:
                    out['throws'].append((player.frame, s, int(t)))
                moved = (pram[CHASE_X], pram[CHASE_Y]) != (ram[CHASE_X], ram[CHASE_Y])
                on_grid = ram[OBJ_GRID_OFFSET + s] & 0x0F == 0
                if (threw and may == 0) or (t == 0x05 and may == 1 and not threw):
                    if (moved and on_grid) or _kept_shove(pram, s):
                        out['excused'] += 1
                        continue
                    if not ptarget_seen or pwishes[s - 1] not in (0.0, 1.0):
                        out['unseen'] += 1
                        continue
                if t == 0x05:
                    out['blue_said_never'] += int(threw and may == 0)
                    if may == 1:
                        out['blue_sure'][int(threw)] += 1
                    elif may > 0:
                        out['blue_calibration'][0] += may
                        out['blue_calibration'][1] += int(threw)
                else:
                    out['red_never'] += int(threw and may == 0)
                    if may == 1:
                        out['red_sure'][int(threw)] += 1
                    if threw:
                        out['red_heat_after_throw'].append(float(probe[s - 1][P_HEAT]))
                    elif row[P_HEAT] > 0 and probe[s - 1][P_HEAT] > 0:          # able on both frames
                        out['red_heat_rises'][0] += 1
                        out['red_heat_rises'][1] += int(probe[s - 1][P_HEAT] >= row[P_HEAT])
        prev = (ram, probe, wishes, target_seen)
    return out


def test_a_recorded_game_throws_when_the_rule_says():
    """Every frame of the corpus's golden ``d3first`` run in a Goriya room (Dungeons 1, 2 and 7), the watch fed every
    frame: no Goriya throws on a frame the probe of the frame before said it could not (``may_throw`` 0: its timer
    out under no timer the catch could have drawn, or another condition failing), but where the rule's input moved
    under it or the watch could not see that input (schema 11: the wish in doubt, the target favoured not the game's;
    a few of the throws); a blue one throws on every frame it said it surely would (``may_throw`` 1: every other timer
    ruled out by the frames it did not throw), and where it was in doubt its throws come as often as the chances said
    (the catch's $30/$50/$70 at 48, 64 and 144 in 256); a red one throws about 2 frames in 256 of those it surely
    could."""
    out = _goriyas(GOLDEN)
    assert out['blue_said_never'] == 0 and out['red_never'] == 0
    assert out['excused'] <= 10, out['excused']
    # The rule's input the watch could not see (the wish in doubt, the belief's target not the game's) on a throw said
    # impossible or a sure throw that did not come: a small share of the Goriya frames.
    assert out['unseen'] <= out['frames'] // 50, (out['unseen'], out['frames'])
    sure = out['blue_sure']
    assert sure[1] >= 30 and sure[0] == 0, sure
    expected, threw = out['blue_calibration']
    assert threw >= 10 and abs(threw - expected) < 4 * np.sqrt(expected) + 2, (threw, expected)
    red = out['red_sure']
    rate, n = red[1] / red.sum(), red.sum()
    assert red[1] >= 10 and abs(rate - 2 / 256) < 4 * np.sqrt(2 / 256 * (1 - 2 / 256) / n), (rate, n)


def test_a_red_goriyas_heat_rises_while_it_holds_and_is_gone_once_it_throws():
    """The heat (1 − the register's chance of no pass over the frames in a row it could have thrown): over recorded
    play it never falls from one frame to the next while the red Goriya stays able, and reads 0 on the frame its
    boomerang is out."""
    out = _goriyas(GOLDEN)
    assert out['red_heat_after_throw'] and not any(out['red_heat_after_throw'])
    checked, rose = out['red_heat_rises']
    assert checked >= 200 and rose == checked, (rose, checked)


def test_every_blue_throw_was_in_will_throw_on_the_frames_before_it():
    """Each blue throw at frame f had ``will_throw`` above 0 on frames f-15..f-1 (the probe of frame g covers
    g+1..g+16): the rule never ruled out a throw that came, but where the chase target moved between that frame and
    the throw, a kept knockback ran, the room had no free slot or 4 shots flying then and a shot ended since (the
    rule reads them as they stand), or the watch could not see the rule's input (the wish in doubt, the target its
    belief favoured not the game's)."""
    out = _goriyas(GOLDEN)
    history = out['history']
    checked, excused, missed = 0, 0, []
    for f, s, t in sorted(out['throws']):
        if t != 0x05:
            continue
        target = history[f][0]
        for g in range(f - 15, f):
            if g not in history or s not in history[g][2]:
                continue                                   # before the room's first play frame
            checked += 1
            if history[g][2][s][0] > 0:
                continue
            span = [history[k] for k in range(g, f) if k in history]
            if (any(h[0] != target for h in span) or any(h[2].get(s, (0, False, False))[1] for h in span)
                    or any(h[2].get(s, (0, False, False))[2] for h in span) or not history[g][1]):
                excused += 1
                continue
            missed.append((f, s, g, history[g][2][s][0]))
    assert checked >= 50 * 10 and not missed, (checked, excused, missed[:10])
    assert excused <= checked // 3, (excused, checked)


# ---------------------------------------------------------------------------------------------- every other shooter

OBJ_X, OBJ_Y, OBJ_TIMER, OBJ_METASTATE, OBJ_STUN, OBJ_QSPEED = 0x70, 0x84, 0x28, 0x405, 0x3D, 0x3BC
SHOOT_TIMER, WANTS, INVINCIBLE, UNINITIALIZED, TURN_TIMER = 0x451, 0x412, 0x4F0, 0x492, 0x478
GOHMA_SHOOT_TIMER, SHOT_COUNT, FRAME_COUNTER, RANDOM = 0x380, 0x34C, 0x15, 0x18
# What freezes every update for a frame (asm:Mode5Play_Update): the flute's tune, a pause, the submenu, a lighting room.
FREEZES = (0x3C, 0xE0, 0xE1, 0x51E)
FAMILY = {0x01: 'lynel', 0x02: 'lynel', 0x03: 'moblin', 0x04: 'moblin', 0x07: 'octorok', 0x08: 'octorok',
          0x09: 'octorok', 0x0A: 'octorok', 0x11: 'zora', 0x3D: 'aquamentus', 0x33: 'gohma', 0x34: 'gohma',
          0x24: 'red wizzrobe'}
WALKING = (0x01, 0x02, 0x03, 0x04, 0x07, 0x08, 0x09, 0x0A)
RED_WALKING = (0x02, 0x04, 0x07, 0x08)
# Wanderers' turn rates (asm:Moblin_Update, asm:Octorok_Update); a Lynel decides by the Goriya rule.
TURN_RATE = {0x03: 0xA0, 0x04: 0xA0, 0x07: 0x70, 0x08: 0x70, 0x09: 0xA0, 0x0A: 0xA0}
# A shot type and the shooters that make it.
SHOTS = {0x53: (0x07, 0x08, 0x09, 0x0A), 0x57: (0x01, 0x02), 0x5B: (0x03, 0x04), 0x55: (0x11, 0x3D),
         0x56: (0x33, 0x34), 0x59: (0x24,)}


def _signature(pram, ram, s) -> bool:
    """The shooter's own record of the frame its rule fires (made or refused): the shoot timer reaching `$10`, the
    Zora's update reading `$FD`, Aquamentus's and Gohma's timers reloaded, the red Wizzrobe reaching `$B0`."""
    t = int(pram[OBJ_TYPE + s])
    if t in WALKING:
        return pram[SHOOT_TIMER + s] == 0x11 and ram[SHOOT_TIMER + s] == 0x10
    if t == 0x11:
        return pram[OBJ_STATE + s] == 3 and pram[OBJ_TIMER + s] == 0xFE
    if t == 0x3D:
        return pram[OBJ_TIMER + s] <= 1 and ram[OBJ_TIMER + s] >= 0x70
    if t in (0x33, 0x34):
        return pram[GOHMA_SHOOT_TIMER + s] == 1 and ram[GOHMA_SHOOT_TIMER + s] == 0x41
    return t == 0x24 and pram[OBJ_STATE + s] == 0xB1 and ram[OBJ_STATE + s] == 0xB0


def _shots_made(pram, ram) -> set:
    """The shooter slots whose shot appeared this frame: each new shot object (a slot taking a shot type, or a shot
    slot uninitialized again: one ended and another took it in the same frame), one to one with the nearest shooter of
    a type that makes it, a shooter whose own rule fired this frame first. Aquamentus's two other fireballs and the
    shots of shooters the rule does not cover (statues, Manhandla, Gleeok) stay unmatched."""
    fresh = [k for k in range(1, 12) if int(ram[OBJ_TYPE + k]) in SHOTS
             and (pram[OBJ_TYPE + k] != ram[OBJ_TYPE + k] or (ram[UNINITIALIZED + k] and not pram[UNINITIALIZED + k]))]
    pairs = sorted((not _signature(pram, ram, s),
                    max(abs(int(ram[OBJ_X + k]) - int(pram[OBJ_X + s])), abs(int(ram[OBJ_Y + k]) - int(pram[OBJ_Y + s]))),
                    k, s)
                   for k in fresh for s in range(1, 12)
                   if s != k and int(pram[OBJ_TYPE + s]) in SHOTS[int(ram[OBJ_TYPE + k])]
                   and ram[OBJ_TYPE + s] == pram[OBJ_TYPE + s])
    made, used = set(), set()
    for _, distance, k, s in pairs:
        if distance <= 12 and k not in used and s not in made:
            made.add(s)
            used.add(k)
    return made


def _room_for(ram, t) -> bool:
    """A free monster slot and, for a counted shot, fewer than 4 flying."""
    counted = t in WALKING or t == 0x24
    return bool(np.any(ram[OBJ_TYPE + 1:OBJ_TYPE + 12] == 0)) and (not counted or ram[SHOT_COUNT] < 4)


def _held(pram, ram) -> bool:
    """No update ran its course this frame: a lag frame (the frame counter did not move) or a freeze."""
    return ram[FRAME_COUNTER] == pram[FRAME_COUNTER] or any(ram[a] for a in FREEZES)


@functools.lru_cache(maxsize=None)
def _walk(path: Path) -> dict:
    """Every play frame of a recorded game with a covered shooter other than a Goriya, the watch fed every frame: per
    type, the probe of the frame before against the shots made (`said`, `made`: a 2x2 count; unexcused disagreements
    listed), each shot's 16 frames before, `will_throw` = 1 followed by its shot, the walking shooters' start gate and
    wanderers' wish against the random register, and the red walking shooters' heat on the frame a stand starts."""
    player = _native.ReplayPlayer(path.read_bytes())
    watch = _native.Watch()
    out = {'table': defaultdict(lambda: np.zeros((2, 2), int)), 'wrong': [], 'excused': defaultdict(int),
           'windows': defaultdict(lambda: [0, 0]), 'window_missed': [], 'followed': {},
           'start': np.zeros((2, 2), int), 'start_rate': [0, 0], 'wish': np.zeros((2, 2), int), 'stand_heat': []}
    history, shots, freed, held, prev = {}, [], set(), set(), None
    while player.frame < player.frames:
        player.step(1, False)
        ram = np.asarray(player.ram(), dtype=np.uint8)[:0x800].copy()
        watch.frame(ram[None])
        if ram[GAME_MODE] != 5 or not np.isin(ram[OBJ_TYPE + 1:OBJ_TYPE + 12], tuple(FAMILY)).any():
            prev = None
            continue
        probe = watch.shooter_probe(ram[None])[0]
        history[player.frame] = {s: (float(probe[s - 1][P_WILL]), _room_for(ram, int(ram[OBJ_TYPE + s])),
                                     FAMILY[int(ram[OBJ_TYPE + s])])
                                 for s in range(1, 12) if int(ram[OBJ_TYPE + s]) in FAMILY}
        if prev is not None:
            pram, pprobe = prev
            if _held(pram, ram):
                held.add(player.frame)
            made = _shots_made(pram, ram)
            for s in range(1, 12):
                t = int(pram[OBJ_TYPE + s])
                if t not in FAMILY or ram[OBJ_TYPE + s] != t:
                    continue
                said, shot = pprobe[s - 1][P_MAY] == 1.0, s in made
                if shot:
                    shots.append((player.frame, s, FAMILY[t]))
                if t in RED_WALKING and pram[SHOOT_TIMER + s] == 0 and ram[SHOOT_TIMER + s] == 0x30:
                    out['stand_heat'].append(float(pprobe[s - 1][P_HEAT]))
                if said and not shot and (_held(pram, ram) or not _room_for(ram, t)):
                    out['excused']['held, or the room filled first'] += 1        # a shot of a higher slot came first
                    continue
                if shot and not said and not _room_for(pram, t):
                    out['excused']['a shot ended first'] += 1          # a higher slot's shot ended, freeing the room
                    freed.add((player.frame, s))
                    continue
                hit = ram[INVINCIBLE + s] > pram[INVINCIBLE + s] or ram[OBJ_STUN + s] > pram[OBJ_STUN + s]
                if said and not shot and t in WALKING and hit:
                    out['excused']['hit or stunned'] += 1
                    continue
                out['table'][FAMILY[t]][int(said), int(shot)] += 1
                if said != shot:
                    out['wrong'].append((player.frame, s, hex(t), said, shot))
                if t in WALKING and not _held(pram, ram) and pram[OBJ_METASTATE + s] == 0 \
                        and not pram[UNINITIALIZED + s]:
                    _gates(out, pram, ram, s, t)
        prev = (ram, probe)
    made = {(f, s) for f, s, _ in shots}
    for f, s, family in shots:
        for g in range(f - 16, f):
            if g not in history or s not in history[g]:
                continue                                            # before the room's first play frame
            will, room, _ = history[g][s]
            out['windows'][family][0] += 1
            if will == 1.0:
                continue
            later = [history[k][s][1] for k in range(g, f) if k in history and s in history[k]]
            if not room and (any(later) or (f, s) in freed):
                out['windows'][family][1] += 1                      # no room then, freed since
                continue
            out['window_missed'].append((f, s, family, g))
    for g, rows in history.items():
        for s, (will, _, family) in rows.items():
            if will == 1.0 and not any(g + k in held for k in range(1, 17)):     # a freeze delays every shot
                out['followed'][s, g] = (family, any((g + k, s) in made for k in range(1, 17)))
    return out


def _gates(out, pram, ram, s, t):
    """The walking shooters' random gates read from the register the game steps before the frame's updates (`$18-$24`,
    the frame's own bytes): a red one starts its stand with the timer at 0 and the wish standing only when `Random,X`
    is `$F8` or more (asm:Shooter_RunShootTimer); a wanderer at a grid point wishes to shoot when it turns, toward the
    chase target in line on a turn rate at least `Random+1,X` or perpendicular when its turn timer ran out
    (asm:Wanderer_MoveAndTurn)."""
    if pram[SHOOT_TIMER + s] == 0 and ram[WANTS + s] and not pram[INVINCIBLE + s] and not ram[INVINCIBLE + s]:
        started = ram[SHOOT_TIMER + s] == 0x30
        if t in RED_WALKING:
            out['start'][int(ram[RANDOM + s] >= 0xF8), int(started)] += 1
            out['start_rate'][0] += 1
            out['start_rate'][1] += int(started)
        else:
            out['start'][1, int(started)] += 1
    if t in TURN_RATE and pram[OBJ_QSPEED + s] and not ram[OBJ_SHOVE_DIR + s] and ram[OBJ_GRID_OFFSET + s] & 0x0F == 0 \
            and ram[SHOOT_TIMER + s] in (0, 0x30):
        def gap(a, b):
            return abs(((int(a) - int(b) + 128) & 0xFF) - 128)
        in_line = gap(ram[CHASE_X], ram[OBJ_X + s]) < 9 or gap(ram[CHASE_Y], ram[OBJ_Y + s]) < 9
        wish = (in_line and TURN_RATE[t] >= ram[RANDOM + 1 + s]) or pram[TURN_TIMER + s] <= 1
        out['wish'][int(wish), int(ram[WANTS + s] != 0)] += 1


# The fewest shots of each type a game holds (both golden runs hold more).
FEWEST = {'lynel': 15, 'moblin': 45, 'octorok': 35, 'zora': 30, 'aquamentus': 4, 'gohma': 1, 'red wizzrobe': 35}
# The least share of a type's frames saying `will_throw` = 1 (out of freezes) that its shot follows within 16 frames.
FOLLOWED = 0.8


@pytest.mark.parametrize('path', [GOLDEN, GOLDEN_D2], ids=['d3first', 'd2first'])
def test_every_shot_is_said_on_the_frame_before_it(path):
    """The probe of the frame before (``may_throw`` 1: every condition holds on the next frame) against the shots
    made, for every covered type but the Goriyas (above): exact, but where the rule's reading of the room moved under
    it in the frame itself: a lag frame or a freeze held every update, a higher slot's shot filled the room first or
    ended and freed it, Link's hit or stun landed on a walking shooter."""
    out = _walk(path)
    for family, fewest in FEWEST.items():
        table = out['table'][family]
        assert table[1, 1] >= fewest, (family, table)
    assert not out['wrong'], out['wrong'][:10]
    assert sum(out['excused'].values()) <= 10, dict(out['excused'])


@pytest.mark.parametrize('path', [GOLDEN, GOLDEN_D2], ids=['d3first', 'd2first'])
def test_every_shot_had_will_throw_on_the_16_frames_before_it(path):
    """``will_throw`` = 1 on each of the 16 frames before every shot (the probe of frame g covers g+1..g+16), but where
    the room had no space then and a shot ended since; and for each type most frames saying 1 are followed by the shot
    (Link's hits, stuns and the room filling cancel the rest), but Gohma: Link's arrows into its eye kill it within a
    few of its 65-frame cycles, and the frames saying 1 before its death are a large share of its few."""
    out = _walk(path)
    checked = sum(v[0] for v in out['windows'].values())
    excused = sum(v[1] for v in out['windows'].values())
    assert checked >= 2000 and not out['window_missed'], (checked, out['window_missed'][:10])
    assert excused <= checked // 50, (excused, checked)
    followed = defaultdict(list)
    for family, hit in out['followed'].values():
        followed[family].append(hit)
    rates = {family: (sum(hits), len(hits)) for family, hits in followed.items()}
    for family in FEWEST:
        if family != 'gohma':
            hits, frames = rates.get(family, (0, 0))
            assert frames >= 40 and hits / frames > FOLLOWED, (family, rates)


def test_the_walking_shooters_random_gates_are_the_registers():
    """The two random gates of the walking shooters, outside the 16 frames (a stand starts 33 frames before its shot),
    read from the game's register: a red one starts its stand exactly when ``Random,X`` is ``$F8`` or more, a blue one
    whenever it may; a wanderer's wish is exactly its turn (in line on a turn rate at least ``Random+1,X``, or its turn
    timer out). The red gate's rate over the frames it could start: the register shifts one bit a frame, so after a
    frame that failed the next passes 1 time in 62 (it needs the old byte's top four bits set and its fifth clear, and
    a new bit set), below a fair byte's 8 in 256. The heat on the frame before a red one's stand starts is the
    register's chance over the run it waited: never 1 short of the longest wait (434 frames)."""
    out = _walk(GOLDEN)
    start, wish = out['start'], out['wish']
    assert start[0, 1] == 0 and start[1, 0] == 0 and start[1, 1] >= 100, start
    assert wish[0, 1] == 0 and wish[1, 0] == 0 and wish[1, 1] >= 200 and wish[0, 0] >= 400, wish
    eligible, started = out['start_rate']
    rate = started / eligible
    assert 1 / 100 < rate < 8 / 256, (started, eligible)
    heats = out['stand_heat']
    assert len(heats) >= 20 and all(0 <= h < 1 for h in heats) and np.mean(heats) > 0, heats[:10]


# ---------------------------------------------------------------------------------------------- the blue Wizzrobe

W_TIMER, W_REM, W_COUNTER = 0x28, 0x394, 0x412


@functools.lru_cache(maxsize=None)
def _wizzrobes(path: Path) -> dict:
    """Every frame of a recorded game with a blue Wizzrobe, the watch fed every frame: its row of the frame before
    against what it did: a stand begun (ObjTimer reads `$0F`), a turn of its step counter (onto a multiple of `$40`
    while it walks), a landing (the teleport's distance run out, the timer reloaded)."""
    player = _native.ReplayPlayer(path.read_bytes())
    watch = _native.Watch()
    cols = {name: i for i, name in enumerate(ENTITY_WIZZROBE_FEATURES)}
    out = {'stands': [], 'turns': [], 'landings': [], 'rows': 0}
    prev, start = None, {}
    while player.frame < player.frames:
        player.step(1, False)
        image = np.asarray(player.ram(), dtype=np.uint8).copy()
        ram = image[:0x800]
        watch.frame(ram[None])
        if ram[GAME_MODE] != 5 or not (ram[OBJ_TYPE + 1:OBJ_TYPE + 12] == BLUE_WIZZROBE).any():
            prev = None
            continue
        block = watch.wizzrobe_block(image[None])[0]
        if prev is not None:
            pram, pblock = prev
            for s in range(1, 12):
                if pram[OBJ_TYPE + s] != BLUE_WIZZROBE or ram[OBJ_TYPE + s] != BLUE_WIZZROBE:
                    start.pop(s, None)
                    continue
                row = pblock[s - 1]
                out['rows'] += 1
                if pram[W_TIMER + s] == 0x10 and ram[W_TIMER + s] == 0x0F:
                    out['stands'].append(float(row[cols['stop_soon']]))
                counter = int(ram[W_COUNTER + s])
                if counter != pram[W_COUNTER + s] and counter & 0x3F == 0 and ram[W_TIMER + s] >= 0x10 \
                        and row[cols['turn_known']]:
                    out['turns'].append((float(row[cols['turn_time']]) * 128, bool(row[cols['turn_vertical']]),
                                         bool(counter & 0x40)))
                if pram[W_TIMER + s] == 0 and pram[W_REM + s] != 0 and s not in start:
                    start[s] = (float(row[cols['land_dx']]), float(row[cols['land_dy']]), int(pram[OBJ_X]),
                                int(pram[OBJ_Y]))
                if pram[W_TIMER + s] == 0 and pram[W_REM + s] == 0 and ram[W_TIMER + s] >= 0x70 and s in start:
                    dx, dy, lx, ly = start.pop(s)
                    out['landings'].append(((int(ram[OBJ_X + s]) - lx) / 128, (int(ram[OBJ_Y + s]) - ly) / 128, dx, dy))
        prev = (ram, block)
    return out


def test_a_blue_wizzrobes_row_says_what_it_does():
    """Recorded play's blue Wizzrobes (Dungeons 6 and 9): every stand begins where ``stop_soon`` gave it a chance on the
    frame before (it is one of the lengths still possible); every turn of its step counter seen after one was seen
    comes on the frame ``turn_time`` said (1 or 2 walking frames off) on the axis ``turn_vertical`` said; most
    landings are where ``land_dx``/``land_dy`` said at the teleport's first frame (a wall met on the way reverses it,
    asm:Wizzrobe_Blue_MoveAndCheckTile, and the input does not walk that)."""
    out = _wizzrobes(GOLDEN)
    if not out['rows']:
        pytest.skip('no blue Wizzrobe in the golden run')
    assert out['stands'] and all(p > 0 for p in out['stands']), out['stands'][:10]
    assert out['turns'], 'no turn seen after one was seen'
    for frames, vertical, at_turn in out['turns']:
        assert frames <= 2.0 + 1e-3 and vertical == at_turn, out['turns'][:10]
    near = [abs(x - dx) <= 1 / 128 and abs(y - dy) <= 1 / 128 for x, y, dx, dy in out['landings']]
    assert near and sum(near) / len(near) > 0.8, out['landings'][:10]
