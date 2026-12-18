"""2.0.5.0 (Overworld205, Dec 13): the overworld's hit rooms taught better play.  Rules over the environment's own
actions for the steps 2.0.4.0 is hit on most (`~/zelda/research/ow-hits/README.md`: the list, each step's hits by
monster), played from d3first's installed states through the family's d3first task (round 29's play loop, rows and
tracks, `r29_demos.play`, through `r32p_rules`), with the hit rate each wins at.

    python scripts/experiments/r59_ow_hits.py ROOM [--runs N] [--first-seed S] [--hearts own|reset|family|chain|H]
                                              [--arrivals DIR] [--stats FILE.json]
                                              [--out FILE.npz] [--tracks DIR [--per-state N] [--max-loss H]]
                                              [--verbose] [--layout route|valid|N]

Every look-ahead rule here is a teacher's: it has an aid the network does not, the game's own future.  Before each
decision it plays candidate continuations in a second environment restored from this one's snapshot (the emulator is
exact, so the continuation it picks is the one that happens) and takes the first that loses no health: the line's
step when it and the next six decisions of the line are unhurt, else the first step of a three-step dodge (WAIT 4,
MOVE N/S/W/E 4 and, in the Zora rooms and on the docks, a sword strike) after which the line plays six decisions
unhurt, else of one unhurt for its own three steps.  What it shows the network is the line and the timing: where to
stand, when to go.  It never acts for the network, which plays its own decisions in training; the rows (`--out`,
only the won runs no hit touched) and tracks (`--tracks`, from the seed state's reset: `--hearts reset`) are what the
teacher shows.

ROOM is one of:

    ox17-owner    0:0x17 S->N (ow-boulder, step 234): the owner's line (`replays/owner/ox17/`, the backlog's ox17
                  entry): N to Y 181 at X 120, W over the river low (the ladder) to X 72, N to Y 149, W into the
                  pocket left of the stairs (X 40); there wait and dodge inside the pocket (X 32-48, Y 129-157)
                  until the climb is clear: along Y 141 to the stairs' column X 64 and up it, played to the room's N
                  edge without a hit in the look-ahead; then it goes.
    ox17-visible / ox17-input   the same, the climb chosen without the look-ahead: from what the network sees (three
                  Boulders alive, none above Link near the column, no shot in the air, the Zora's `entity_shooter`
                  row not about to shoot), or with the spawner's timer too (RAM $28+slot of type $1F): what an input
                  would add.  ox17-nododge: the look-ahead's climb, but the approach played as it is and the pocket
                  wait WAIT alone (what the dodging is worth).
    ox17-models   the models' line for comparison (the 2.0.3.0 study's, round 29's ladder-17 tracks): N along X 120
                  to Y 141, W over the river at its top to X 64, up at once; no look-ahead.
    dock-55       0:0x55 N->recorder (ow-zora, step 147): the dock warp the models' way (off the dock S, E below it to
                  the screen's E edge, the wrap, the water spot at X 32), RECORDER played only when the whole warp
                  (the plays, the wait, the pickup) goes through unhurt in the look-ahead; until then WAIT on the
                  water spot (or a step along the row that stays unhurt).  dock-55-short: the way beside the dock
                  (W to X 120, CLIP N), the same timing.
    dock-3f       0:0x3f N->recorder (ow-zora, step 189): the way beside the dock (X 88), the same timing.
    dock-55-now / dock-3f-now   the way beside the dock without the look-ahead (RECORDER as soon as offered).
    safe-55       0:0x55 S->N (ow-zora, step 29), safe-38 0:0x38 S->W (ow-zora, step 59), safe-5d 0:0x5d N->S
                  (ow-moblin, step 217): the models' line (`LANES`) with the look-ahead's dodge.
    ox27-flush    0:0x27 E->N (ow-zora today, ow-peahat once 0x27 moves; step 233): out N flush with the river
                  (X 112, the owner's line into 0x17) with the look-ahead's dodge.

`--arrivals DIR` starts each run from a harvested arrival at the step's door (`DIR/*/<door>_h*.state`, by the run's
seed) instead of the seed state: real play's hearts, bag, entry position and room memory (no tracks or harvest from
those).
`--first-seed` moves the runs' seeds (1000.. by default).  Each prints r29's lines and one more: {room, runs,
hit_runs (runs with a hit), hit_share, hits (decisions that lost health) and hearts lost a run, frames a run (median,
mean), endings}; `--stats` writes each run's."""

import json
from collections import Counter
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
import r29_demos                                                  # noqa: E402
import r32p_rules                                                 # noqa: E402
from r29_demos import OBJ_X, OBJ_Y, hearts_of                     # noqa: E402

LOOK_DECISIONS = 6          # a candidate step must keep this many decisions after it unhurt
CLIMB_DECISIONS = 60        # the climb or warp is played to its end within this many decisions
CURRENT = {}                # the env being played and the look-ahead's env (rule_env)
STATS = []                  # one dict a run: hit, lost, frames
BASE_RULE_ENV = r32p_rules.rule_env
ARRIVALS = None             # --arrivals DIR: a harvest's folder (main)
LINK_INVINCIBLE = 0x4F0    # ObjInvincibilityTimer, Link's slot: 24 on a hit, running down for about 48 frames
INV_CLOCK = 0x66C          # asm:InvClock: while it is set the game adds $10 to Link's timer every frame


def hurt(before: bytes, after: bytes) -> bool:
    """A hit in one decision: health fell, or Link's invincibility timer rose with no clock running (Data205, 2.0.5.0:
    a hit and a heart picked up in the same decision leave health level, and 4 of 129 kept safe-38 runs from the seed
    state were that; the game sets the timer on a hit, and it outlasts a decision). With the clock taken the game
    raises the timer every frame (asm:Mode5Play_UpdateWorld; SecondFactor, Dec 14), and Link cannot be hit, so only a
    fall of health counts then."""
    clock = before[INV_CLOCK] or after[INV_CLOCK]
    return hearts_of(after) < hearts_of(before) or (not clock and after[LINK_INVINCIBLE] > before[LINK_INVINCIBLE])


class Played:
    """The env a rule plays, which resets its look-ahead env with it: a restored snapshot keeps the episode's route
    context (the step, its warp) only in an env reset at the same start (a fresh env offers no RECORDER at a dock).
    With `--arrivals DIR` each reset starts from one of the harvested arrivals at the seed state's door instead
    (`DIR/*/<door>_h<seed>_<n>.state`, under whatever family harvested it, picked by the run's seed): real play's
    hearts, bag, entry position and room memory; the reset draws the room's spawn values as it does for a seed state."""

    def __init__(self, env, look):
        self._env, self._look, self._stats = env, look, None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, seed=None, options=None, **kwargs):
        options = dict(options or {})
        if ARRIVALS and 'start_state' in options:
            door = options['start_state'].rsplit('_', 1)[0]              # d3first_0_17s_0 -> d3first_0_17s
            found = sorted(Path(ARRIVALS).glob(f'*/{door}_h*.state'))
            if not found:
                raise SystemExit(f'no harvested arrival {door}_h* in {ARRIVALS}/<family>')
            options['start_state'] = str(found[(seed or 0) % len(found)])
        self._look.reset(*args, seed=seed, options=options, **kwargs)
        out = self._env.reset(*args, seed=seed, options=options, **kwargs)
        self._stats = {'seed': seed, 'hits': 0, 'lost': 0.0, 'frames': 0, 'hearts': hearts_of(bytes(self._env.state.ram))}
        STATS.append(self._stats)
        CURRENT['obs'] = out[0]
        return out

    def step(self, action):
        """The env's step, booking the run's hits (decisions that lost health), hearts lost, frames and ending."""
        before = bytes(self._env.state.ram)
        out = self._env.step(action)
        stats, info = self._stats, out[4]
        ram = bytes(self._env.state.ram)
        now = hearts_of(ram)
        if hurt(before, ram):
            stats['hits'] += 1
            stats['lost'] += max(stats['hearts'] - now, 0.0)
        stats['hearts'] = now
        stats['frames'] += info.get('frames', 0) + info.get('menu_frames', 0)
        if out[2] or out[3]:
            stats['ending'] = info.get('ending')
        CURRENT['obs'] = out[0]
        return out


def rule_env(family, state, hearts):
    """`r32p_rules.rule_env`, kept: the rule's look-ahead reads the env it plays (and a second one like it)."""
    env, look = BASE_RULE_ENV(family, state, hearts), BASE_RULE_ENV(family, state, hearts)
    CURRENT['env'], CURRENT['look'] = env, look
    return Played(env, look)


# ---- policies with state that a look-ahead can copy ------------------------------------------------------------------

class Lane:
    """Axis-parallel legs to `points` in turn (r29_demos.lane's walk), then `last` while offered; copyable. A point's
    None coordinate is Link's at the lane's first call (0x27's way: along the row he enters on)."""

    def __init__(self, points, last, tolerance=3):
        self.points, self.last, self.tolerance = list(points), last, tolerance
        self.i, self.start = 0, None

    def copy(self):
        other = Lane(self.points, self.last, self.tolerance)
        other.i, other.start = self.i, self.start
        return other

    @property
    def done(self):
        return self.i >= len(self.points)

    def __call__(self, ram, ok):
        x, y = ram[OBJ_X], ram[OBJ_Y]
        if self.start is None:
            self.start = (x, y)
            self.points = [(x if px is None else px, y if py is None else py) for px, py in self.points]
        while self.i < len(self.points):
            p, a = self.points[self.i], self.start
            along_x = p[1] == a[1]
            off, left = (p[1] - y, p[0] - x) if along_x else (p[0] - x, p[1] - y)
            if abs(left) <= self.tolerance and abs(off) < 4:
                self.i, self.start = self.i + 1, p
                continue
            if abs(off) >= 4:
                return _move(ok, ('S' if off > 0 else 'N') if along_x else ('E' if off > 0 else 'W'), abs(off))
            if abs(left) <= self.tolerance:
                self.i, self.start = self.i + 1, p
                continue
            return _move(ok, ('E' if left > 0 else 'W') if along_x else ('S' if left > 0 else 'N'), abs(left))
        return self.last if ok(self.last) else 'WAIT 4'


def _move(ok, letter, far):
    for step in ((f'MOVE {letter} 8',) if far >= 14 else ()) + (f'MOVE {letter} 4',):
        if ok(step):
            return step
    return 'WAIT 4'


class Fixed:
    """One action, then `then` (a copyable policy)."""

    def __init__(self, action, then):
        self.action, self.then, self.used = action, then, False

    def copy(self):
        other = Fixed(self.action, self.then.copy())
        other.used = self.used
        return other

    def __call__(self, ram, ok):
        if not self.used:
            self.used = True
            return self.action
        return self.then(ram, ok)


class Waits:
    """WAIT 4 forever."""

    def copy(self):
        return self

    def __call__(self, ram, ok):
        return 'WAIT 4' if ok('WAIT 4') else 'WAIT 8'


# ---- the look-ahead --------------------------------------------------------------------------------------------------

def _ok_of(obs):
    from triforce.demos import action_indices, facing_of, legal   # pylint: disable=import-outside-toplevel
    mask, facing = obs['action_mask'], facing_of(obs)

    def ok(step):
        try:
            return legal(mask, action_indices(step, facing if step.split()[0] == 'WAIT' else None))
        except ValueError:
            return False
    return ok


def dodge(ok_root, allowed, depth=3, steps=None, then=None):
    """The first step of a sequence of `depth` steps (each one `allowed(step, x, y)` from where Link then stands)
    that loses no health, and after which `then` (a copyable policy, when given) plays `LOOK_DECISIONS` decisions
    unhurt, searched depth first in the look-ahead env from the played env's snapshot, WAIT first; None when every
    sequence is hurt.  An episode the sequence ends counts only as the family's success."""
    env, look = CURRENT['env'], CURRENT['look']
    root = env.snapshot()

    def played(step):
        """One step in the look-ahead env: (obs, ram, None to go on, else True/False: unhurt to an end or hurt)."""
        before = bytes(look.state.ram)
        obs, _r, terminated, truncated, info = look.step(step)
        ram = bytes(look.state.ram)
        if hurt(before, ram):
            return obs, ram, False
        if terminated or truncated:
            return obs, ram, info.get('outcome') == 'success'
        return obs, ram, None

    def search(prefix):
        obs, _info = look.restore(root, 'look')
        ram = bytes(look.state.ram)
        for step in prefix:
            obs, ram, verdict = played(step)
            if verdict is not None:
                return verdict
        if len(prefix) == depth:
            if then is None:
                return True
            policy = then.copy()
            for _ in range(LOOK_DECISIONS):
                ok = _ok_of(obs)
                step = policy(ram, ok)
                obs, ram, verdict = played(step if ok(step) else 'WAIT 4')
                if verdict is not None:
                    return verdict
            return True
        ok = _ok_of(obs) if prefix else ok_root
        for step in steps or SIDESTEPS:
            if ok(step) and allowed(step, ram[OBJ_X], ram[OBJ_Y]) and search(prefix + [step]):
                CURRENT['found'] = prefix + [step]
                return True
        return False
    return CURRENT['found'][0] if search([]) else None


def unhurt(policy, decisions, until_done=False):
    """Plays `policy` (a copy) in the look-ahead env from the played env's snapshot for `decisions` decisions: True
    when no decision in them loses health (a heal does not cover a later hit: each step against the one before, as
    `Played.step` books hits) and no episode ends in them but as the family's success (with `until_done`: and the
    episode does end in them so)."""
    env, look = CURRENT['env'], CURRENT['look']
    obs, _info = look.restore(env.snapshot(), 'look')
    ram = bytes(look.state.ram)
    for _ in range(decisions):
        ok = _ok_of(obs)
        step = policy(ram, ok)
        if not ok(step):
            step = 'WAIT 4'
        before = ram
        obs, _r, terminated, truncated, info = look.step(step)
        ram = bytes(look.state.ram)
        if hurt(before, ram):
            return False
        if terminated or truncated:
            return info.get('outcome') == 'success'
    return not until_done


def safe_step(preferred, then, ok, allowed=lambda s, x, y: True, steps=None):
    """`preferred` if it and `then` keep the next decisions unhurt, else the first step of an unhurt `dodge` that
    leads back onto `then` unhurt, else of one that is unhurt only for its own steps, else `preferred`."""
    if ok(preferred) and unhurt(Fixed(preferred, then.copy()), LOOK_DECISIONS + 1):
        return preferred
    return dodge(ok, allowed, steps=steps, then=then) or dodge(ok, allowed, steps=steps) or preferred


SIDESTEPS = ('WAIT 4', 'MOVE N 4', 'MOVE S 4', 'MOVE W 4', 'MOVE E 4')
STRIKES = SIDESTEPS + ('SWORD S', 'SWORD W', 'SWORD E', 'SWORD N')


# ---- the rules -------------------------------------------------------------------------------------------------------

OX17_APPROACH = [(120, 181), (72, 181), (72, 149), (40, 149)]
OX17_POCKET = (32, 48, 129, 157)          # X, X, Y, Y: where the owner waits and dodges


def ox17_owner_rule(climb_test=None, dodging=True):
    """`climb_test(ram)`: when to climb from the pocket; None: the look-ahead's (the climb plays to the exit unhurt).
    Without `dodging` the approach plays the owner's line as it is and the pocket wait is WAIT alone: what the
    look-ahead's climb is worth by itself."""
    state = {'climbing': False}
    approach = Lane(OX17_APPROACH, 'WAIT 4')

    def climb_from(ram):
        return Lane([(ram[OBJ_X], 141), (64, 141)], 'MOVE N 8')

    def rule(ram, ok):
        if state['climbing']:
            return state['climb'](ram, ok)
        if not approach.done:
            step = approach(ram, ok)
            if not approach.done:
                return safe_step(step, approach, ok) if dodging else step
        climb = climb_from(ram)
        if climb_test(ram) if climb_test else unhurt(climb.copy(), CLIMB_DECISIONS, until_done=True):
            state['climbing'], state['climb'] = True, climb
            return climb(ram, ok)
        if not dodging:
            return 'WAIT 4'
        inside = lambda s, x, y: _stays(s, x, y, OX17_POCKET)       # noqa: E731
        return dodge(ok, inside, then=Waits()) or dodge(ok, inside, depth=4) or 'WAIT 4'
    return rule


BOULDER, SPAWNER, ZORA, OBJ_TIMER, CLIMB_FRAMES = 0x20, 0x1F, 0x11, 0x28, 120
SHOTS = range(0x53, 0x5E)                 # monster shots: rocks, fireballs, arrows (r29_demos.NAMES, zelda::shooter)


def visible_clear(ram) -> bool:
    """A climb chosen from what the network sees: three Boulders alive (the spawner makes no new one until one leaves
    the bottom of the screen), none above Link within 40 pixels of the stairs' column, no shot in the air, and the
    Zora not about to shoot (its `entity_shooter` row: not loaded, or its `throw_time` under 0.1, about 100 frames
    or more to its surfacing)."""
    from r29_demos import OBJ_TYPE                                # pylint: disable=import-outside-toplevel
    types = {s: ram[OBJ_TYPE + s] for s in range(1, 12)}
    alive = [(ram[OBJ_X + s], ram[OBJ_Y + s]) for s, t in types.items() if t == BOULDER]
    if len(alive) < 3 or not all(y > ram[OBJ_Y] or abs(x - 64) > 40 for x, y in alive):
        return False
    if any(t in SHOTS for t in types.values()):
        return False
    rows = CURRENT['obs']['entity_shooter']
    return all(not rows[s - 1][0] or rows[s - 1][1] < 0.1 for s, t in types.items() if t == ZORA)


def spawner_clear(ram) -> bool:
    """`visible_clear` with what an input from RAM would add, the spawner's timer (ObjTimer of type $1F's slot): no
    new Boulder for the climb's ~120 frames (with three alive none comes before one leaves the screen, Y $F0, ~1.1
    px a frame down, and the timer runs out)."""
    from r29_demos import OBJ_TYPE                                # pylint: disable=import-outside-toplevel
    slots = [s for s in range(1, 12) if ram[OBJ_TYPE + s] == SPAWNER]
    alive = [ram[OBJ_Y + s] for s in range(1, 12) if ram[OBJ_TYPE + s] == BOULDER]
    if not slots or not visible_clear(ram):
        return False
    leaves = min((0xF0 - y) / 1.1 for y in alive)
    return max(ram[OBJ_TIMER + slots[0]], leaves) >= CLIMB_FRAMES


def _stays(step, x, y, box):
    if not step.startswith('MOVE'):
        return True
    dx, dy = {'N': (0, -6), 'S': (0, 6), 'W': (-6, 0), 'E': (6, 0)}[step.split()[1]]
    return box[0] <= x + dx <= box[1] and box[2] <= y + dy <= box[3]


def ox17_models_rule():
    return Lane([(120, 141), (64, 141)], 'MOVE N 8')


def dock_rule(look_ahead=True, wrap=False):
    """The way to the water spot (r36_dock_demos.dock_rule's short way: off the dock S, W along the row, CLIP N; or,
    `wrap`, the models' way at 0x55: S off the dock, E below it to the E edge, the wrap, the water spot at X 32);
    RECORDER there only when the whole warp goes through unhurt in the look-ahead, else WAIT or a step along the row."""
    from r36_dock_demos import SUMMONED, TELEPORTING              # pylint: disable=import-outside-toplevel
    base = Waits()
    state = {'lane': Lane(WRAP_55, 'MOVE E 8')}

    def way(ram, ok, lane):
        x = ram[OBJ_X]
        if ram[SUMMONED] or ram[TELEPORTING]:
            return 'WAIT 4'
        if ok('MOVE S 4') and not ok('MOVE W 4'):                   # on the dock below its trigger
            return 'MOVE S 4'
        if not wrap:
            return 'CLIP N' if ok('CLIP N') else next((s for s in ('MOVE W 4', 'MOVE S 4') if ok(s)), 'WAIT 4')
        if x < 64:                                                  # past the wrap, the W side: to X 32, CLIP N
            if ok('CLIP N'):
                return 'CLIP N'
            # A MOVE along the row stops on the clip's column (the executor; the models' plays are at X 32 exactly).
            return 'MOVE E 4' if x < WRAP_SPOT else 'MOVE W 4' if x > WRAP_SPOT else 'WAIT 4'
        if x >= 232 and ok('CLIP E'):
            return 'CLIP E'
        return lane(ram, ok)

    class Way:
        """The way on, waiting on the water spot (the look-ahead's continuation for a step of the way)."""

        def __init__(self, lane):
            self.lane = lane

        def copy(self):
            return Way(self.lane.copy())

        def __call__(self, ram, ok):
            return 'WAIT 4' if ok('RECORDER') else way(ram, ok, self.lane)

    def rule(ram, ok):
        if ok('RECORDER'):
            if not look_ahead or unhurt(Fixed('RECORDER', base), CLIMB_DECISIONS, until_done=True):
                return 'RECORDER'
            # Off the row (N, S) the spot is lost: the wait and a step along it only.
            return dodge(ok, lambda s, x, y: s.split()[1] not in 'NS', depth=2) or 'WAIT 4'
        step = way(ram, ok, state['lane'])
        if wrap and ram[OBJ_X] < 64 and not ok('CLIP N'):
            step = aligning_step(ok) or step
        return safe_step(step, Way(state['lane']), ok, steps=STRIKES) if look_ahead else step
    return rule


def aligning_step(ok):
    """Past 0x55's wrap: the MOVE along the row after which the clip N is offered (Link on a grid column, the
    models' X 32), tried in the look-ahead env; None when no single one does (the way's MOVE E 4 goes on)."""
    env, look = CURRENT['env'], CURRENT['look']
    root = env.snapshot()
    for step in ('MOVE E 4', 'MOVE E 8', 'MOVE E 16', 'MOVE W 4', 'MOVE W 8'):
        if ok(step):
            look.restore(root, 'look')
            obs, *_ = look.step(step)
            if _ok_of(obs)('CLIP N'):
                return step
    return None


WRAP_55 = [(128, 157), (208, 157), (208, 133)]      # 0x55's land below the dock to the E edge (the models' way)
WRAP_SPOT = 32                                      # where they play, past the wrap (175 of 269 first plays)


# The models' lines (2.0.4.0 from each step's seed state, ~/zelda/research/ow-hits/README.md "The lines"), and 0x27's
# the owner's way (flush with the river: out N at X 112, the river's E edge, not the door's middle at X 120).
LANES = {'safe-55': [(208, 133), (128, 133)], 'safe-38': [(128, 141)], 'safe-5d': [(48, 157), (192, 157)],
         'ox27-flush': [(112, None)]}
LAST = {'safe-55': 'MOVE N 8', 'safe-38': 'MOVE W 8', 'safe-5d': 'MOVE S 8', 'ox27-flush': 'MOVE N 8'}


def safe_lane_rule(name):
    def make():
        lane = Lane(LANES[name], LAST[name])

        def rule(ram, ok):
            return safe_step(lane(ram, ok), lane, ok, steps=STRIKES)
        return rule
    return make


# room -> d3first's route step; its family is the step's specialist (main): 0x27 is ow-zora's on 2.0.4.0's route and
# ow-peahat's once 2.0.5.0's moves it.
STEPS = {'ox17-owner': 234, 'ox17-visible': 234, 'ox17-models': 234, 'ox17-input': 234, 'ox17-nododge': 234,
         'dock-55': 147, 'dock-55-short': 147, 'dock-3f': 189, 'dock-55-now': 147, 'dock-3f-now': 189,
         'safe-55': 29, 'safe-38': 59, 'safe-5d': 217, 'ox27-flush': 233}
DOORS = {234: (0x17, 'S', 'N'), 147: (0x55, 'N', 'recorder'), 189: (0x3f, 'N', 'recorder'), 29: (0x55, 'S', 'N'),
         59: (0x38, 'S', 'W'), 217: (0x5d, 'N', 'S'), 233: (0x27, 'E', 'N')}
RULES = {'ox17-owner': ox17_owner_rule, 'ox17-visible': lambda: ox17_owner_rule(visible_clear),
         'ox17-input': lambda: ox17_owner_rule(spawner_clear), 'ox17-models': ox17_models_rule,
         'ox17-nododge': lambda: ox17_owner_rule(dodging=False),
         'dock-55': lambda: dock_rule(wrap=True), 'dock-55-short': dock_rule, 'dock-3f': dock_rule,
         'dock-55-now': lambda: dock_rule(False), 'dock-3f-now': lambda: dock_rule(False),
         'safe-55': safe_lane_rule('safe-55'), 'safe-38': safe_lane_rule('safe-38'),
         'safe-5d': safe_lane_rule('safe-5d'), 'ox27-flush': safe_lane_rule('ox27-flush')}


def summary(stats: list) -> dict:
    """Runs, those hit, hits (decisions that lost health) and hearts a run, frames (median, mean), endings."""
    frames = [s['frames'] for s in stats]
    return {'runs': len(stats), 'hit_runs': sum(s['hits'] > 0 for s in stats),
            'hit_share': round(sum(s['hits'] > 0 for s in stats) / len(stats), 3),
            'hits_per_run': round(sum(s['hits'] for s in stats) / len(stats), 3),
            'hearts_per_run': round(sum(s['lost'] for s in stats) / len(stats), 3),
            'frames_median': statistics.median(frames), 'frames_mean': round(statistics.mean(frames), 1),
            'endings': dict(Counter(s.get('ending') for s in stats))}


def _option(name):
    """Takes `name VALUE` out of the command line (r29_demos' parser does not know it): VALUE, or None."""
    if name not in sys.argv:
        return None
    at = sys.argv.index(name)
    value = sys.argv[at + 1]
    del sys.argv[at:at + 2]
    return value


def main():
    global ARRIVALS                                               # pylint: disable=global-statement
    first = _option('--first-seed')                               # r29_demos plays seeds SEED0.. (1000 by default)
    if first is not None:
        r29_demos.SEED0 = int(first)
    ARRIVALS = _option('--arrivals')
    if ARRIVALS and ('--tracks' in sys.argv or '--harvest' in sys.argv):
        raise SystemExit('--arrivals: no --tracks or --harvest (a track starts from its seed state\'s reset)')
    stats_file = _option('--stats')
    room = next((a for a in sys.argv[1:] if a in STEPS), None)
    from triforce import entry_states                             # pylint: disable=import-outside-toplevel
    steps = entry_states.route_steps(r32p_rules.ROUTE)
    for index, door in DOORS.items():
        if (steps[index].room, steps[index].entry, steps[index].exit) != door or steps[index].level != 0:
            raise SystemExit(f'route step {index} is no longer 0:0x{door[0]:02x} {door[1]}->{door[2]}: renumber STEPS')
    r32p_rules.ROOMS.update({name: (steps[index].specialist, index) for name, index in STEPS.items()})
    r32p_rules.RULES.update(RULES)
    r32p_rules.rule_env = rule_env
    _keep_unhit_only()
    code = r32p_rules.main()
    if STATS:
        print(json.dumps({'room': room, 'arrivals': ARRIVALS, **summary(STATS)}))
        if stats_file:
            Path(stats_file).write_text(json.dumps(STATS))
    return code


def _keep_unhit_only():
    """r29_demos.play keeps the rows and writes the tracks of every won run that lost no hearts net: here only of the
    won runs no hit touched (a heal does not cover a hit; the teacher's rows show the unhurt line, as
    r40_darknut_fighter.py keeps only unhit visits), and a file with no such run writes nothing instead of failing."""
    from triforce.demos import DemoRecorder                       # pylint: disable=import-outside-toplevel
    keep, save, write_track = DemoRecorder.keep, DemoRecorder.save, r29_demos.write_track

    def unhit_keep(self):
        return self.drop() if STATS and STATS[-1]['hits'] else keep(self)

    def some_save(self, path):
        if not self.rows:
            print(f'{path}: no unhit won run, no file', file=sys.stderr)
            return 0
        return save(self, path)

    def unhit_track(directory, state, seed, *args, **kwargs):
        if STATS and STATS[-1]['hits']:
            print(f'{state} seed {seed}: hit, no track', file=sys.stderr)
            return None
        return write_track(directory, state, seed, *args, **kwargs)
    DemoRecorder.keep, DemoRecorder.save, r29_demos.write_track = unhit_keep, some_save, unhit_track


if __name__ == '__main__':
    sys.exit(main())
