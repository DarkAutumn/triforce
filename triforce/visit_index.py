"""A set's room visits that qualify as demonstrations, mined from its whole games' replays (2.0.5.0, the owner, Dec 14:
"walk/mine them all first [...] drop a file next to them which has a table of 'frame#, room, [savestate]' which
meets our criteria only so that we could scan through these files").

    python -m triforce.visit_index build SET.jsonl [--part I/K] [--harvest DIR ...] [--route-steps FILE.json]
    python -m triforce.visit_index merge SET.jsonl
    python -m triforce.visit_index report SET.jsonl ... --out README.md [--scripted DIR]
    python -m triforce.visit_index sample SET.jsonl ... --n 150 --out FILE.jsonl

**A set** is a chain's records (``eval-chain`` output: one run a line, its room visits under ``rooms``), its
``<SET>.meta.json`` and the replays it recorded (the manifest's ``arguments.replays``, else ``replays/<stem>``
beside it). Any version's set: the route is the checking-out code's (``_native.route_steps``) or a table written
by the set's own code (``--route-steps``: the JSON list ``_native.route_steps(route)`` gives there), checked
against every visit's record (room and specialist at its step) before anything is judged.

**Built** (``build``, one express job per part of the games): every replay is played once on the emulator alone
(``_native.ReplayPlayer``), its visits judged frame by frame while it plays (``VisitJudge``), each visit dropped at
its first failure (fail early) while the game plays on to its next visit. What a visit's record already says
fails it (``record_failures``) is never played for. ``merge`` joins the parts into:

- ``<SET stem>.visits.jsonl.gz``: a header line (``kind: visit-index``, the criteria version and text, the code
  commit, the set, the route's identity, counts, states written and reused), then **one line per qualifying visit
  only** (``index_row``): game, route step, room, entry and exit, the replay's frame range and the nearest state to
  replay from, hearts, max hearts, bombs, keys and rupees on entry, frames in the room, the clock, waits and
  reversals (``teacher_check.decode``), the specialist and policy, and its entry state.
- ``<SET stem>.visits.summary.json``: per route step over **all** its visits, failing ones included: the count by
  outcome, every through visit's frames (sorted: the speed cuts are taken from them, ``pct`` holds p10, p20,
  median, p75, p90), the qualifying count and the failures by reason with up to three examples each.
- ``<SET stem>.visit-states/``: the entry state of every qualifying visit (``s<seed>_<step>_v<visit>.state``:
  the machine on the last frame before the room's entry, the bombs and keys its record says Link came in with,
  exactly as ``python -m triforce.arrivals harvest`` saves an arrival); a harvest's identical arrival
  (``--harvest DIR``) is named instead of written again (by its absolute path; a written state's is relative to
  the set's folder). The capture is the machine before its frame's memory edits, the harvest's after them; the
  bombs and keys are written again, so only another edit on that very frame could part them (none seen).

**Changing a criterion** means bumping ``CRITERIA_VERSION`` and building again: a reader refuses an index of
another version (``load_index``). Not judged here: drops wiped by a maze loop inside one visit (d3first has none),
and Link's own bombs against cheat-granted ones (d3first grants none).

``sample`` takes N visits a route step by the owner's rule (``sample_step``), ``report`` writes the coverage report.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from . import _native
from .events import write_json_atomic
from .lab.teacher_check import decode as decode_actions
from .provenance import code_commit, code_version

# ------------------------------------------------------------------------------------------------ the criteria

CRITERIA_VERSION = 2       # 1: the first build (Dec 14); 2: the room's bombs by the route's floor and lying, full
                           # health against the containers he leaves with
CRITERIA = {
    'damage': "no damage: health as the game shows it never falls, and Link's invincibility timer ($4F0) never "
              "rises while the clock ($66C) is off on both frames (a hit hidden by a heal in the same decision, or "
              "one under a half heart), but for a Bubble's touch (its curse bytes $4C/$52E rise within 2 frames) "
              "and the whirlwind's pickup ($522 set); the record's hits (decisions that lost health) count too",
    'key': "no wrong door unlocked: a key spent while a locked door that is not the step's exit, nor a door into "
           "the route's next room, opens (critic.rs critique_wasted_key)",
    'treasure': "the route's key taken where the step takes the room's treasure (routes.yaml treasure absent, or "
                "if_bombs_below N with fewer bombs in) and that treasure is a key: taken by the last frame in the "
                "room",
    'cleared': "the room cleared where the step says clear: true: on the last frame in the room no living monster "
               "left to kill or to spawn (GameState.room all_dead), or none on the record's last decision "
               "(goal_alive_out), or only a Zora (never left dead on the route) or Ganon once the record has his kill",
    'bombs': "below the bomb maximum, every bomb drop Link could reach before it vanishes is taken: reach is the "
             "room's wavefront (locked doors open with a key, the step's clips) from his tile at 1.5 px a frame, "
             "8 px a tile, plus a 32-frame margin, against the drop's life left (2 frames a timer tick), on any "
             "frame it lies there while he holds fewer than the maximum; a drop left or expired while he still "
             "does fails, unless he leaves the room with a full bag (the record's bombs out); and a step taking its "
             "room's bombs (no treasure: or if_bombs_below) leaves them only with a full bag when the route wants "
             "them (zelda::objectives step_treasure): he came in below the route's floor (bomb_rules "
             "treasure_below_rooms, else treasure_below), or they lie in the room; without a floor, the step's "
             "own rule",
    'heals': "below full health, every heart he could reach (as bombs) and every fairy is taken, unless he leaves "
             "the room at full health (the record's health out against the heart containers of the last frame in "
             "the room)",
    'exit': "left by the step's own exit (outcome exit-correct), no clip on a step of a stretch's plain way, no "
            "cheated bomb, key or rupee, no BOOMERANG decision",
    'clock': "a clock taken where the route fences it fails (a Wallmaster still to come; or in a step that clears "
             "the room, monsters alive and the clock could strand the fight: GameView::clock_would_strand); any "
             "other clock is allowed and flagged",
}

# RAM (CPU addresses; ReplayPlayer.ram() is $0000-$07FF then $6000-$7FFF)
MODE, LEVEL, LOCATION = 0x012, 0x010, 0x0EB
HEARTS, PARTIAL = 0x66F, 0x670
INVINCIBLE = 0x4F0          # Link's ObjInvincibilityTimer: set on a hit (and on a Bubble's touch), runs down
INV_CLOCK = 0x66C           # asm:InvClock: while set the game raises Link's timer every frame and he can't be hit
CURSE_LONG, CURSE = 0x04C, 0x52E   # SwordBlockedLongTimer, IsSwordBlocked: a Bubble's touch raises one
KEYS, BOMBS, BOMB_MAX, RUPEES = 0x66E, 0x658, 0x67C, 0x66D
OBJ_ID = 0x34F              # + slot; 0x60 an item
ITEM_SLOTS = slice(OBJ_ID + 1, OBJ_ID + 12)
PLAY, CELLAR, CAVE = 5, 9, 11       # game modes of play in a room, an item cellar and a cave
WHIRLWIND = 0x522                  # WhirlwindTeleportingState: the recorder's whirlwind carrying Link away
ITEM_BOMBS, ITEM_HEART, ITEM_FAIRY = 0x00, 0x22, 0x23
DROP_NAMES = {ITEM_BOMBS: 'bomb', ITEM_HEART: 'heart', ITEM_FAIRY: 'fairy'}
ITEM_KEY = 0x19
CLEAR_EXEMPT = frozenset({'Zora'})     # the river's Zora: never left dead by a route visit (0x46, 0x47, 0x17)
KILLED_BOSSES = frozenset({'Ganon'})   # his object stays after the kill: the record's kills say he died

BUBBLE_WINDOW = 2           # frames between a timer's rise and a curse byte's rise that make it a Bubble's touch
KEY_WINDOW = 16             # frames after a key is spent in which the door it opened shows open
LINK_SPEED = 1.5            # pixels a frame (zelda::contact::LINK_SPEED)
TILE = 8                    # pixels a wavefront step
REACH_MARGIN = 32           # frames: a drop with less than its walk and this left is out of reach
REACH_EVERY = 4             # frames between reach checks of a wanted drop not yet in reach
TAKEN_TIMER = 2             # a drop gone with more than this many ticks left was taken (zelda::hearts TIMER_MARGIN)
DIRECTIONS = ('N', 'S', 'W', 'E')
NEIGHBOUR = {'N': -16, 'S': 16, 'W': -1, 'E': 1}

INDEX_SUFFIX = '.visits.jsonl.gz'
SUMMARY_SUFFIX = '.visits.summary.json'
STATES_SUFFIX = '.visit-states'
PARTS_SUFFIX = '.visits.parts'
EXAMPLES = 3
PERCENTILES = (10, 20, 50, 75, 90)


class IndexError_(Exception):
    """A set, route or index this tool refuses (the message says why)."""


def room_label(level: int, room: int, in_cave: bool = False) -> str:
    """'3x59', '0x47c' (a cave), as the owner names rooms."""
    return f"{level}x{room:02x}" + ('c' if in_cave else '')


def failure(criterion: str, reason: str, detail: str, frame: Optional[int] = None) -> dict:
    return {'criterion': criterion, 'reason': reason, 'detail': detail, 'frame': frame}


# ------------------------------------------------------------------------------------------------ sets and the route

class SetFiles:
    """A chain set: its records, meta and replay folder."""

    def __init__(self, records, replays=None):
        self.records = Path(records).resolve()
        if not self.records.is_file():
            raise IndexError_(f"{self.records}: no such records file")
        self.stem = self.records.name[:-len('.jsonl')] if self.records.name.endswith('.jsonl') else self.records.stem
        self.dir = self.records.parent
        meta_path = self.records.with_name(self.records.name + '.meta.json')
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        self.replays = Path(replays).resolve() if replays else self._replays()

    def _replays(self) -> Path:
        args = (self.meta.get('manifest') or {}).get('arguments') or {}
        given, output = args.get('replays'), args.get('output')
        if given:
            path = Path(given)
            if not path.is_absolute() and output and str(self.records).endswith(output):
                path = Path(str(self.records)[:-len(output)]) / given
            if path.is_dir():
                return path
        for fallback in (self.dir / 'replays' / self.stem, self.dir / self.stem):
            if fallback.is_dir():
                return fallback
        raise IndexError_(f"{self.records}: no replay folder (manifest arguments.replays {given!r}, nor "
                          f"replays/{self.stem} or {self.stem} beside it): give --replays")

    @property
    def route(self) -> str:
        return ((self.meta.get('provenance') or {}).get('route')) or 'd3first'

    def path(self, suffix: str) -> Path:
        return self.dir / f'{self.stem}{suffix}'

    def runs(self) -> Iterable[dict]:
        with open(self.records) as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

    def replay(self, seed: int) -> Path:
        found = sorted(self.replays.glob(f'{int(seed):08d}-*.tfreplay'))
        if len(found) != 1:
            raise IndexError_(f"seed {seed}: {len(found)} replays in {self.replays}")
        return found[0]


class Route:
    """The route's steps as the set's code had them, and what the criteria read of each: the step's next rooms (a
    stretch's ways part and rejoin)."""

    def __init__(self, name: str, steps_file=None):
        """`steps_file`: None (this checkout's route), a route table's JSON file, or the table itself: a list of
        steps as `_native.route_steps` gives them, or `{steps, stretches, namespace, bomb_rules}`."""
        self.name = name
        if steps_file:
            given = steps_file if isinstance(steps_file, (dict, list)) else json.loads(Path(steps_file).read_text())
            given = given if isinstance(given, dict) else {'steps': given}
            self.steps, stretches = given['steps'], given.get('stretches', [])
            self.namespace, self.bomb_rules = given.get('namespace', name), given.get('bomb_rules') or {}
        else:
            self.steps, stretches = _native.route_steps(name), _native.route_stretches(name)
            self.namespace, self.bomb_rules = _native.route_namespace(name), route_bomb_rules(name)
        # What the criteria read of the route: a table that differs in any of it is another route here.
        self.identity = hashlib.sha256(json.dumps(
            [[[s['index'], s['level'], s['room'], s['in_cave'], s['entry'], s['exit'], s['visit'], s['way'],
               s['specialist'], s.get('clear'), s.get('treasure')] for s in self.steps], stretches, self.bomb_rules],
            sort_keys=True, default=str).encode()).hexdigest()
        n = len(self.steps)
        nxt = {i: {i + 1} if i + 1 < n else set() for i in range(n)}
        for s in stretches:
            ways = [s['clips'], s['plain']]
            firsts = {w[0] for w in ways if w}
            for i in range(n):
                if i + 1 in firsts:
                    nxt[i] = set(firsts)
            for w in ways:
                if w:
                    nxt[w[-1]] = {s['rejoin']}
        self.next_rooms = {i: {(self.steps[j]['level'], self.steps[j]['room']) for j in nxt[i]} for i in range(n)}

    def check(self, run: dict) -> None:
        """Refuses a run whose visits don't match this route's steps, room and family (the set was played on
        another route)."""
        for v in run['rooms']:
            if v.get('step') is None:
                continue
            s = self.steps[v['step']] if v['step'] < len(self.steps) else None
            got = (v['level'], int(v['room'], 16), v['in_cave'])
            if s is None or (s['level'], s['room'], s['in_cave']) != got or s['specialist'] != v.get('specialist'):
                here = f"{room_label(s['level'], s['room'], s['in_cave'])} ({s['specialist']})" if s else 'past the end'
                raise IndexError_(
                    f"seed {run['seed']} visit {v['index']}: step {v['step']} is {room_label(*got)} "
                    f"({v.get('specialist')}) in the record but {here} on route {self.name} here: run from the set's "
                    "own code or give --route-steps from it")

    def routes_door(self, step: int, direction: str) -> bool:
        """A door the route leaves by at `step` (the exit, or a door into one of its next rooms)."""
        s = self.steps[step]
        if s['exit'] == direction:
            return True
        return (s['level'], s['room'] + NEIGHBOUR[direction]) in self.next_rooms[step]


# ------------------------------------------------------------------------------------------------ record failures

def boomerang_kind(meta: dict) -> Optional[int]:
    kinds = (meta.get('actions') or {}).get('kinds') or []
    return kinds.index('BOOMERANG') if 'BOOMERANG' in kinds else None


def record_failures(visit: dict, step: dict, boomerangs: int) -> list:
    """What a visit's record (and its decisions) already says fails it, every one of them."""
    out = []
    if visit['outcome'] != 'exit-correct':
        out.append(failure('exit', 'exit', f"left by {visit['outcome']}"))
    cheated = {k: visit.get(f'cheated_{k}', 0) for k in ('bombs', 'keys', 'rupees')}
    if any(cheated.values()):
        out.append(failure('exit', 'cheat', ', '.join(f'{v} {k}' for k, v in cheated.items() if v) + ' cheated'))
    if visit.get('clip_done', 0) and step.get('way') == 'plain':
        out.append(failure('exit', 'clip', f"a clip on the plain way of {step.get('stretch')}"))
    if boomerangs:
        out.append(failure('exit', 'boomerang', f'{boomerangs} BOOMERANG decisions'))
    if visit.get('hits', 0):
        out.append(failure('damage', 'hit', f"{visit['hits']} decisions lost health (record)"))
    elif visit['health_out'] < visit['health_in'] - 1e-9:
        out.append(failure('damage', 'hit', f"health {visit['health_in']} in, {visit['health_out']} out (record)"))
    return out


def route_bomb_rules(name: str) -> dict:
    """The route's `bomb_rules:` (routes.yaml of this checkout)."""
    import yaml   # pylint: disable=import-outside-toplevel
    text = (Path(__file__).parent / 'routes.yaml').read_text()
    return (yaml.safe_load(text).get('bomb_rules') or {}).get(name) or {}


def treasure_rule(step: dict) -> tuple:
    """The step's `treasure:` as (kind, N): ('take', None) when absent, ('if_bombs_below', N), or (the word, None).
    `_native.route_steps` writes the conditional one as the text 'if_bombs_below: N'; a table may hold a dict."""
    t = step.get('treasure')
    if t is None:
        return 'take', None
    if isinstance(t, dict) and 'if_bombs_below' in t:
        return 'if_bombs_below', int(t['if_bombs_below'])
    if isinstance(t, str) and t.startswith('if_bombs_below'):
        return 'if_bombs_below', int(t.split(':', 1)[1])
    return str(t), None


def treasure_wanted(step: dict, bombs_in: int) -> bool:
    """The step takes the room's treasure (the triforce rooms' is their exit, judged by it)."""
    if step['exit'] in ('triforce', 'end'):
        return False
    kind, n = treasure_rule(step)
    return kind == 'take' or (kind == 'if_bombs_below' and bombs_in < n)


def bomb_floor(step: dict, rules: dict) -> Optional[int]:
    """The route's floor for the step's room's bombs (routes.yaml `bomb_rules`: a room's `treasure_below_rooms`,
    else `treasure_below`), None without one."""
    for room in rules.get('treasure_below_rooms') or []:
        if room['level'] == step['level'] and int(str(room['room']), 16) == step['room']:
            return int(room['below'])
    below = rules.get('treasure_below')
    return int(below) if below is not None else None


def room_bombs_wanted(step: dict, rules: dict, bombs_in: int, lying: bool) -> Optional[str]:
    """Why a step whose room's treasure is bombs wants them (`zelda::objectives` `step_treasure`), None when it
    doesn't: a step that takes the room's bombs (no `treasure:` or `if_bombs_below`) fights for them when Link came
    in with fewer than the route's floor, and takes them lying in the room whatever he came in with; without a floor
    the step's own rule stands. (3:0x5b's wall-first floor, judged by the route on Link's bombs after the wall's,
    is judged here on the bombs he came in with.)"""
    kind, n = treasure_rule(step)
    if step['exit'] in ('triforce', 'end') or kind not in ('take', 'if_bombs_below'):
        return None
    floor = bomb_floor(step, rules)
    if floor is not None:
        if bombs_in < floor:
            return f'{bombs_in} in, below the floor {floor}'
        return 'lying in the room' if lying else None
    if kind == 'take' or bombs_in < n:
        return 'the step takes them'
    return None


def clear_wanted(step: dict) -> bool:
    return step.get('clear') is True


# ------------------------------------------------------------------------------------------------ judging a visit

def health(ram) -> float:
    """Link's health in hearts as the game shows it (`GameView::health`): one RAM state has two spellings of a
    whole heart (filled n with the partial byte empty, or n - 1 with it at $80 or more), so the bytes themselves
    are not compared."""
    hc, p = ram[HEARTS], ram[PARTIAL]
    filled, containers = hc & 0x0F, ((hc >> 4) & 0x0F) + 1
    partial = 1.0 if p >= 0x80 else 0.5 if p else 0.0
    if filled >= containers:
        filled, partial = containers, 0.0
    return min(filled + partial, float(containers))


class Drop:
    """A dropped bomb, heart or fairy followed through its life in the room."""

    def __init__(self, slot: int, item: int, timer: int, frame: int):
        self.slot, self.item, self.timer, self.frame = slot, item, timer, frame
        self.owed = None        # (frame, steps, timer, bag or health): when it was first wanted and in reach
        self.checked = -REACH_EVERY

    def describe(self, end: str) -> str:
        what = f"{DROP_NAMES[self.item]} drop (slot {self.slot}) fell at frame {self.frame}"
        if self.owed:
            frame, steps, timer, held = self.owed
            reach = 'flies' if steps is None else f'{steps} tiles ≈ {math.ceil(steps * TILE / LINK_SPEED)} frames'
            what += f"; in reach at frame {frame} ({reach}, {timer * 2} frames of life left, {held})"
        return f'{what}; {end}'


class VisitJudge:
    """One visit judged frame by frame, from its first frame of control (`start`, the RAM there) to its end, and
    dropped at its first failure (`failure`). `frame(at, pb, b, ram)` judges frame `at` from the one before (`pb`,
    `b`: their RAM as bytes; `ram`: frame `at`'s as `ReplayPlayer.ram()` gave it, decoded only when needed)."""

    def __init__(self, route: Route, step: int, record: dict, start: int, ram, fail_early: bool = True):
        self.route, self.step, self.record, self.start = route, step, record, start
        self.fail_early = fail_early
        self.failures: list = []                    # every failure (all of them without fail_early)
        s = route.steps[step]
        self.loc = (s['level'], s['room'], s['in_cave'])
        self.modes = (CELLAR, CAVE) if s['in_cave'] else (PLAY,)
        self.fight = clear_wanted(s) or (isinstance(s.get('clear'), int) and not isinstance(s.get('clear'), bool))
        self.clips = bool(record.get('clips_allowed', True)) and s.get('way') != 'plain'
        self.failure: Optional[dict] = None
        self.clock: Optional[int] = None            # frame the clock was taken
        self.drops: dict = {}
        self.missed_heals: list = []
        self.missed_bombs: list = []
        self.pending_hits: list = []                # (frame, detail)
        self.excused: deque = deque(maxlen=32)      # frames a Bubble's curse or the whirlwind raised the timer
        self.pending_keys: list = []                # (frame, RAM before)
        self.history: deque = deque(maxlen=8)       # recent (frame, RAM) in the room
        self.last: Optional[tuple] = None           # (frame, RAM) of the last frame in the room at play
        b = ram.tobytes()
        self.rupees = b[RUPEES]                     # on entry
        if self.in_room(b):
            self.last = (start, ram)
            self.history.append((start, ram))

    def in_room(self, b: bytes) -> bool:
        return b[LEVEL] == self.loc[0] and b[LOCATION] == self.loc[1] and b[MODE] in self.modes

    @property
    def done(self) -> bool:
        """Judging stops: it failed, and fails early."""
        return self.failure is not None and self.fail_early

    def fail(self, criterion: str, reason: str, detail: str, frame: Optional[int]) -> None:
        if self.done:
            return
        f = failure(criterion, reason, detail, frame)
        if not any(x['reason'] == reason for x in self.failures):
            self.failures.append(f)
        if self.failure is None:
            self.failure = f

    def frame(self, at: int, pb: bytes, b: bytes, ram) -> None:
        if self.done:
            return
        in_room = self.in_room(b)
        was = self.last is not None and self.last[0] == at - 1
        # 1. damage: health falls, or the timer rises with the clock off (a Bubble's touch and the whirlwind's
        # pickup raise it too: excused)
        if health(b) < health(pb):
            self.fail('damage', 'hit', f"health fell at frame {at} ({health(pb):g} -> {health(b):g} hearts)", at)
            if self.done:
                return
        if b[CURSE_LONG] > pb[CURSE_LONG] or b[CURSE] > pb[CURSE] or b[WHIRLWIND]:
            self.excused.append(at)
        if b[INVINCIBLE] > pb[INVINCIBLE] and not b[INV_CLOCK] and not pb[INV_CLOCK] and in_room and was:
            self.pending_hits.append((at, f"invincibility timer rose {pb[INVINCIBLE]} -> {b[INVINCIBLE]} at frame "
                                          f"{at} with the clock off, no health lost as the game shows it (partial "
                                          f"heart ${pb[PARTIAL]:02X} -> ${b[PARTIAL]:02X}; a heal in the same "
                                          "decision, or less than a half heart)"))
        if self.pending_hits:
            self._resolve_hits(at - BUBBLE_WINDOW)
            if self.done:
                return
        # 7. the clock
        if b[INV_CLOCK] and not pb[INV_CLOCK] and self.clock is None:
            self.clock = at
            before = _native.decode_ram(self.history[-1][1] if self.history else ram)
            if before.wallmaster_to_come:
                self.fail('clock', 'clock-fenced', f"clock taken at frame {at} with a Wallmaster still to come", at)
            elif self.fight and not before.room['all_dead'] and before.clock_would_strand:
                self.fail('clock', 'clock-fenced', f"clock taken at frame {at} where it could strand the fight", at)
            if self.done:
                return
        # 2. keys
        if b[KEYS] < pb[KEYS] and in_room and was and self.loc[0] > 0 and not self.loc[2]:
            self.pending_keys.append((at, self.history[0][1]))
        if self.pending_keys:
            self._check_keys(at, ram, in_room)
            if self.done:
                return
        if not in_room:
            return
        self.last = (at, ram)
        self.history.append((at, ram))
        # 4, 5. drops
        if self.drops or 0x60 in b[ITEM_SLOTS]:
            self._drops(at, pb, b, _native.decode_ram(ram))

    def _resolve_hits(self, upto: int) -> None:
        while self.pending_hits and self.pending_hits[0][0] <= upto:
            at, detail = self.pending_hits.pop(0)
            if any(abs(c - at) <= BUBBLE_WINDOW for c in self.excused):
                continue
            self.fail('damage', 'hit', detail, at)
            return

    def _check_keys(self, at: int, ram, in_room: bool) -> None:
        keep = []
        now = _native.decode_ram(ram) if in_room else None
        for spent_at, before_ram in self.pending_keys:
            before = _native.decode_ram(before_ram)
            opened = [d for d in DIRECTIONS if before.door_still_locked(d) and not now.door_still_locked(d)] \
                if now is not None else []
            wrong = [d for d in opened if not self.route.routes_door(self.step, d)]
            if wrong:
                s = self.route.steps[self.step]
                self.fail('key', 'wrong-door', f"a key spent at frame {spent_at} opened the {'/'.join(wrong)} "
                                               f"door (the step leaves {s['exit']})", spent_at)
                self.pending_keys = []
                return
            if not opened and at - spent_at < KEY_WINDOW and in_room:
                keep.append((spent_at, before_ram))
        self.pending_keys = keep

    def _drops(self, at: int, pb: bytes, b: bytes, g) -> None:
        seen = {it['index']: it for it in g.items if it['id'] in DROP_NAMES}
        bombs, bomb_max = b[BOMBS], b[BOMB_MAX]
        hurt = g.health < g.max_health
        gained = b[BOMBS] > pb[BOMBS] or health(b) > health(pb)
        for slot, d in list(self.drops.items()):
            now = seen.get(slot)
            if now is not None and now['id'] == d.item and now['timer'] <= d.timer:
                d.timer = now['timer']
                continue
            del self.drops[slot]
            if not (d.timer > TAKEN_TIMER or gained):
                self._unmet(d, f'it expired at frame {at}', bombs < bomb_max, hurt)
                if self.done:
                    return
        reach = None
        for slot, it in seen.items():
            d = self.drops.get(slot)
            if d is None:
                d = self.drops[slot] = Drop(slot, it['id'], it['timer'], at)
            if d.owed:
                continue
            if not (bombs < bomb_max if d.item == ITEM_BOMBS else hurt):
                continue
            held = f'bag {bombs}/{bomb_max}' if d.item == ITEM_BOMBS else f'health {g.health}/{g.max_health}'
            if d.item == ITEM_FAIRY:
                d.owed = (at, None, d.timer, held)
                continue
            if at - d.checked < REACH_EVERY:
                continue
            d.checked = at
            if reach is None:
                reach = {r[0]: r[3] for r in g.item_reach(self.clips)}
            steps = reach.get(slot)
            if steps is not None and steps * TILE / LINK_SPEED + REACH_MARGIN <= d.timer * 2:
                d.owed = (at, steps, d.timer, held)

    def _unmet(self, d: Drop, end: str, bag_short: bool, hurt: bool) -> None:
        """A drop gone untaken: noted when it was owed and still wanted then; judged at the exit (`finish`)."""
        if d.owed is None:
            return
        if d.item == ITEM_BOMBS:
            if bag_short:
                self.missed_bombs.append(d.describe(end))
        elif hurt:
            self.missed_heals.append(d.describe(end))

    def finish(self, at: int) -> Optional[dict]:
        """The visit's end (its VISIT event's frame): the last checks, and its failure (None: it qualifies)."""
        if not self.done:
            self._resolve_hits(at + BUBBLE_WINDOW)
        if self.last is None:
            self.fail('exit', 'unplayed', 'no frame of play in the room', at)
            return self.failure
        if self.done:
            return self.failure
        frame, ram = self.last
        g = _native.decode_ram(ram)
        b = ram.tobytes()
        for d in list(self.drops.values()):
            self._unmet(d, f'left in the room at frame {frame} ({d.timer * 2} frames of life left)',
                        b[BOMBS] < b[BOMB_MAX], g.health < g.max_health)
        rec, s = self.record, self.route.steps[self.step]
        # A drop left behind fails only when nothing made up for it: Link leaves with a bag below its maximum (the
        # owner, Dec 14), or below full health.
        if self.missed_bombs and rec['bombs_out'] < b[BOMB_MAX]:
            self.fail('bombs', 'bomb-drop', f"{self.missed_bombs[0]}; he left with {rec['bombs_out']}/"
                                            f"{b[BOMB_MAX]}", None)
            if self.done:
                return self.failure
        # Full health as he leaves: the containers of the last frame in the room (a heart container taken there
        # raises them over the record's max on entry).
        if self.missed_heals and rec['health_out'] < g.max_health - 1e-9:
            self.fail('heals', 'heal-drop', f"{self.missed_heals[0]}; he left at {rec['health_out']}/"
                                            f"{g.max_health}", None)
            if self.done:
                return self.failure
        room = g.room
        if room['has_item'] and room['item_id'] == ITEM_BOMBS and not room['item_taken'] \
                and rec['bombs_out'] < b[BOMB_MAX]:
            why = room_bombs_wanted(s, self.route.bomb_rules, rec['bombs_in'], g.treasure is not None)
            if why:
                self.fail('bombs', 'bomb-treasure', f"the room's bombs (its treasure) left with {rec['bombs_out']}/"
                                                   f"{b[BOMB_MAX]} ({why})", frame)
        if treasure_wanted(s, rec['bombs_in']) and room['has_item'] and room['item_id'] == ITEM_KEY \
                and not room['item_taken'] and not self.done:
            self.fail('treasure', 'key-left', "the room's key not taken", frame)
        if clear_wanted(s) and not room['all_dead'] and rec.get('goal_alive_out', 1) and not self.done:
            alive = [e['name'] for e in g.enemies if not e['dying'] and e['name'] not in CLEAR_EXEMPT
                     and not (e['name'] in KILLED_BOSSES and rec.get('kills', 0) > 0)]
            if alive:
                self.fail('cleared', 'not-cleared', f"left alive (clear: true): {', '.join(sorted(alive))}", frame)
        return self.failure


# ------------------------------------------------------------------------------------------------ a game

def harvest_file(harvests: list, route: Route, step: dict, family: str, seed: int, index: int) -> Optional[Path]:
    from .arrivals import door_of_step   # pylint: disable=import-outside-toplevel
    name = f"{route.namespace}_{door_of_step(step)}_h{seed}_{index}.state"
    for root in harvests:
        path = Path(root) / family / name
        if path.is_file():
            return path
    return None


def judge_game(files: SetFiles, route: Route, run: dict, harvests: list, states_dir: Optional[Path],
               only_steps: Optional[set] = None, fail_early: bool = True) -> tuple[list, list, dict]:
    """Plays one game's replay and judges its route visits: (index rows of the qualifying visits, one summary row
    for every route visit, counts of states written and reused). `only_steps`: judge those route steps alone and
    stop playing after their last visit (a check of a few rooms); `states_dir` None: write no state."""
    seed = int(run['seed'])
    path = files.replay(seed)
    data = path.read_bytes()
    replay = _native.Replay(data)
    events = replay.events()
    rooms = [e for e in events if e['type'] == 'room']
    visits = [e for e in events if e['type'] == 'visit']
    records = list(run['rooms'])
    if not (len(rooms) == len(visits) == len(records)):
        raise IndexError_(f"seed {seed}: {len(rooms)} room events, {len(visits)} visits, {len(records)} records")
    decisions = replay.decisions()
    kinds = decisions['action'][:, 0] if len(decisions['frame']) else np.zeros(0, int)
    dframes = np.asarray(decisions['frame'])
    boom = boomerang_kind(replay.meta)
    starts = [replay_state_starts(replay)]
    n = len(rooms)
    ends = [v['frame'] for v in visits]
    pre = []
    for i, v in enumerate(records):
        if v.get('step') is None or (only_steps is not None and v['step'] not in only_steps):
            records[i] = {**v, 'step': None}
            pre.append(None)
            continue
        lo, hi = np.searchsorted(dframes, rooms[i]['frame']), np.searchsorted(dframes, ends[i])
        if boom is not None:
            b = int((kinds[lo:hi] == boom).sum())
        else:   # no decision stream or action table: the record's decision bytes (kind * 32 + ...; BOOMERANG 5)
            codes = bytes.fromhex((v.get('decisions') or {}).get('actions') or '')
            b = sum(1 for c in codes if c != 255 and c // 32 == 5)
        pre.append(record_failures(v, route.steps[v['step']], b))
    # Fail early: a visit its record already fails is never played for; judging everything plays every route visit.
    candidate = [p is not None and (not p or not fail_early) for p in pre]

    player = _native.ReplayPlayer(data)
    ram = player.ram()
    b = ram.tobytes()
    at, i, active, capture = 0, 0, None, None
    arrivals: dict = {}
    judged: dict = {}
    wanted = [k for k in range(n) if pre[k] is not None]
    if not wanted:
        return [], [], {}
    last_end = ends[wanted[-1]] if only_steps is not None else ends[-1]
    while True:
        while i < n and rooms[i]['frame'] == at:
            arrivals[i], capture = capture, None
            if candidate[i]:
                active = (i, VisitJudge(route, records[i]['step'], records[i], at, ram, fail_early))
                judged[i] = active[1]
            i += 1
        if at >= last_end:
            break
        if active is None and not (i < n and candidate[i]):
            # Nothing to judge or capture before the next room: play to it at once.
            target = rooms[i]['frame'] if i < n else last_end
            ran = player.step(target - at)
            if not ran:
                break
            at += ran
            ram = player.ram()
            b = ram.tobytes()
            continue
        if i < n and candidate[i] and _native.pre_entry(ram):
            capture = (at, player.save_state())
        if not player.step(1):
            break
        pb, ram, at = b, player.ram(), at + 1
        b = ram.tobytes()
        if active is not None:
            k, judge = active
            judge.frame(at, pb, b, ram)
            if at >= ends[k] or judge.done:
                judge.finish(at)
                active = None
    if active is not None:
        active[1].finish(at)

    rows, summary = [], []
    counts = Counter()
    seen_steps = Counter()
    for k, v in enumerate(records):
        if v.get('step') is None:
            continue
        step = route.steps[v['step']]
        seen_steps[v['step']] += 1
        fails = list(pre[k])
        judge = judged.get(k)
        if candidate[k]:
            if judge is None:
                fails.append(failure('exit', 'unplayed', 'the replay ended before the visit'))
            elif judge.failures:
                fails.extend(judge.failures)
        clock = judge is not None and judge.clock is not None
        summary.append({'seed': seed, 'step': v['step'], 'index': k, 'frames': v['frames'],
                        'outcome': v['outcome'], 'qualifies': not fails, 'clock': clock if not fails else None,
                        'hearts': v['health_in'], 'bombs': v['bombs_in'],
                        'fails': [[f['criterion'], f['reason'], f['detail'], f['frame']] for f in fails]})
        if fails:
            continue
        state = entry_state(files, route, harvests, states_dir, step, v, seed, k, seen_steps[v['step']],
                            arrivals.get(k), counts)
        rows.append(index_row(files, route, run, k, v, rooms, ends, judge, state, seen_steps[v['step']],
                              starts[0], path))
    return rows, summary, dict(counts)


def replay_state_starts(replay) -> list:
    """The frames a replay can be played from without playing it from its start: its recorded states'."""
    return [(s['frame'], s['kind']) for s in replay.states() if s['kind'] in ('start', 'keyframe', 'checkpoint')]


def entry_state(files: SetFiles, route: Route, harvests: list, states_dir: Path, step: dict, v: dict, seed: int,
                index: int, visit: int, capture: Optional[tuple], counts: Counter) -> Optional[dict]:
    """The visit's arrival as a harvest saves it, named from a harvest when one holds the identical state, else
    written under `states_dir`."""
    if states_dir is None:
        return None
    if capture is None:
        counts['no_arrival'] += 1
        return None
    frame, state = capture
    pokes = [(BOMBS, max(0, min(255, int(v['bombs_in']) + int(v.get('route_bombs_in') or 0)))),
             (KEYS, max(0, min(255, int(v['keys_in']))))]
    state = bytes(_native.state_poke(state, pokes))
    found = harvest_file(harvests, route, step, v['specialist'], seed, index)
    if found is not None and found.read_bytes() == state:
        counts['reused'] += 1
        return {'frame': frame, 'path': str(found), 'harvest': True}
    if found is not None:
        counts['harvest_differs'] += 1
    name = f"s{seed:04d}_{v['step']:03d}_v{visit}.state"
    out = states_dir / name
    tmp = out.with_name(f'.{name}.{os.getpid()}.tmp')
    tmp.write_bytes(state)
    os.replace(tmp, out)
    counts['written'] += 1
    return {'frame': frame, 'path': f'{states_dir.name}/{name}', 'harvest': False}


def index_row(files: SetFiles, route: Route, run: dict, k: int, v: dict, rooms: list, ends: list,
              judge: VisitJudge, state: Optional[dict], visit: int, starts: list, replay: Path) -> dict:
    step = route.steps[v['step']]
    room = rooms[k]
    prev = rooms[k - 1] if k else None
    nxt = rooms[k + 1] if k + 1 < len(rooms) else None
    start = max((s for s in starts if s[0] <= room['frame']), default=(0, 'start'))
    decisions, waits, reversals = decode_actions((v.get('decisions') or {}).get('actions') or '')
    entry_rupees = judge.rupees if judge is not None else None
    return {
        'seed': int(run['seed']), 'step': v['step'], 'room': room_label(step['level'], step['room'], step['in_cave']),
        'level': step['level'], 'room_id': step['room'], 'in_cave': step['in_cave'], 'visit': visit, 'index': k,
        'entry': step['entry'], 'exit': step['exit'],
        'from': room_label(prev['level'], prev['room'], prev['in_cave']) if prev else None,
        'to': room_label(nxt['level'], nxt['room'], nxt['in_cave']) if nxt else None,
        'replay': os.path.relpath(replay, files.dir), 'frame_in': room['frame'], 'frame_out': ends[k],
        'replay_from': {'frame': start[0], 'kind': start[1]},
        'state': state,
        'hearts': v['health_in'], 'max_hearts': v['max_health'], 'bombs': v['bombs_in'], 'keys': v['keys_in'],
        'rupees': entry_rupees,
        'frames': v['frames'], 'decisions': decisions, 'waits': waits, 'reversals': reversals,
        'clock': judge.clock is not None if judge is not None else False,
        'clock_frame': judge.clock if judge is not None else None,
        'health_out': v['health_out'], 'bombs_out': v['bombs_out'],
        'specialist': v['specialist'], 'policy': v.get('policy'),
    }


# ------------------------------------------------------------------------------------------------ build and merge

def part_games(runs: list, part: int, parts: int) -> list:
    """Part `part` (0-based) of `parts` contiguous slices of the runs in seed order."""
    runs = sorted(runs, key=lambda r: r['seed'])
    size = math.ceil(len(runs) / parts)
    return runs[part * size:(part + 1) * size]


def part_path(files: SetFiles, part: int, parts: int) -> Path:
    return files.path(PARTS_SUFFIX) / f'part-{part:03d}-of-{parts:03d}.jsonl.gz'


def write_lines(path: Path, lines: Iterable[dict]) -> None:
    """JSON lines into a gzip file, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wt') as out:
        for line in lines:
            out.write(json.dumps(line, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def read_lines(path: Path) -> Iterable[dict]:
    with gzip.open(path, 'rt') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def code_info() -> dict:
    return {'commit': code_commit(), 'describe': code_version()}


def _judge_task(task) -> tuple:
    files, route, run, harvests, states_dir = task
    return int(run['seed']), judge_game(files, route, run, harvests, states_dir)


def build(files: SetFiles, route: Route, part: int, parts: int, harvests: list, jobs: int = 1,
          progress=print) -> Path:
    """Judges one part of the set's games (``--part I/K``) into ``<SET>.visits.parts/``, `jobs` games at once."""
    from multiprocessing import get_context   # pylint: disable=import-outside-toplevel
    runs = list(files.runs())
    for run in runs:
        route.check(run)
    games = part_games(runs, part, parts)
    states_dir = files.path(STATES_SUFFIX)
    states_dir.mkdir(exist_ok=True)
    lines, counts = [], Counter()
    started = time.time()
    # The longest games first, so the pool's tail is short.
    tasks = [(files, route, run, harvests, states_dir) for run in sorted(games, key=lambda r: -r['frames'])]
    with get_context('spawn').Pool(max(1, jobs)) as pool:
        for n, (seed, (rows, summary, c)) in enumerate(pool.imap_unordered(_judge_task, tasks), 1):
            counts.update(c)
            lines.extend({'type': 'visit', **s} for s in summary)
            lines.extend({'type': 'row', **r} for r in rows)
            progress(f"seed {seed}: {len(rows)} of {len(summary)} route visits qualify "
                     f"({n}/{len(games)}, {time.time() - started:.0f}s)")
    out = part_path(files, part, parts)
    header = {'type': 'part', 'part': part, 'parts': parts, 'seeds': [int(r['seed']) for r in games],
              'criteria_version': CRITERIA_VERSION, 'code': code_info(), 'route_identity': route.identity,
              'states': dict(counts), 'harvests': [str(h) for h in harvests], 'seconds': round(time.time() - started)}
    write_lines(out, [header, *lines])
    return out


def percentiles(frames: list) -> dict:
    if not frames:
        return {}
    return {f'p{q}': float(np.percentile(frames, q)) for q in PERCENTILES}


def step_summary(route: Route, visits: list) -> dict:
    """Per route step over all its visits: counts by outcome, the through visits' frames (sorted) and percentiles,
    the qualifying count, the clock among them, failures by reason with examples, and each criterion's failures."""
    out = {}
    by_step = defaultdict(list)
    for v in visits:
        by_step[v['step']].append(v)
    for step, vs in sorted(by_step.items()):
        s = route.steps[step]
        frames = sorted(v['frames'] for v in vs if v['outcome'] == 'exit-correct')
        reasons, examples, criteria = Counter(), defaultdict(list), Counter()
        for v in vs:
            for crit, reason, detail, frame in v['fails']:
                # A hit only the invincibility timer shows (a heal in the same decision, or under half a heart)
                reason = 'hit-hidden' if reason == 'hit' and detail.startswith('invincibility timer') else reason
                reasons[reason] += 1
                criteria[crit] += 1
                if len(examples[reason]) < EXAMPLES:
                    examples[reason].append([v['seed'], frame, detail])
        qual = [v for v in vs if v['qualifies']]
        out[str(step)] = {
            'step': step, 'room': room_label(s['level'], s['room'], s['in_cave']), 'entry': s['entry'],
            'exit': s['exit'], 'specialist': s['specialist'], 'visits': len(vs),
            'outcomes': dict(Counter(v['outcome'] for v in vs)), 'through': len(frames), 'frames': frames,
            'pct': percentiles(frames), 'qualifying': len(qual), 'clock': sum(bool(v['clock']) for v in qual),
            'failed': dict(criteria), 'reasons': dict(reasons.most_common()), 'examples': dict(examples),
        }
    return out


def merge(files: SetFiles, route: Route) -> tuple[Path, Path]:
    """Joins the parts into the index and its summary; refuses missing or mismatched parts."""
    parts = sorted(files.path(PARTS_SUFFIX).glob('part-*.jsonl.gz'))
    if not parts:
        raise IndexError_(f"no parts in {files.path(PARTS_SUFFIX)}")
    rows, visits, seeds, counts, headers = [], [], [], Counter(), []
    for path in parts:
        lines = read_lines(path)
        header = next(lines)
        if header.get('criteria_version') != CRITERIA_VERSION or header.get('route_identity') != route.identity:
            raise IndexError_(f"{path}: criteria version {header.get('criteria_version')} or route differs")
        headers.append(header)
        seeds.extend(header['seeds'])
        counts.update(header['states'])
        for line in lines:
            kind = line.pop('type')
            (rows if kind == 'row' else visits).append(line)
    want = sorted(int(r['seed']) for r in files.runs())
    if sorted(seeds) != want:
        twice = sorted(s for s, k in Counter(seeds).items() if k > 1)[:10]
        raise IndexError_(f"the parts cover {len(seeds)} game(s) for the set's {len(want)}: missing "
                          f"{sorted(set(want) - set(seeds))[:10]}, twice {twice} (parts of two --part splits?)")
    commits = {h['code']['commit'] for h in headers}
    if len(commits) != 1:
        raise IndexError_(f"the parts were built by different code: {sorted(commits)}")
    rows.sort(key=lambda r: (r['seed'], r['index']))
    summary = step_summary(route, visits)
    played = (files.meta.get('provenance') or {})
    header = {
        'kind': 'visit-index', 'criteria_version': CRITERIA_VERSION, 'criteria': CRITERIA,
        'code': headers[0]['code'], 'built': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'set': files.stem, 'records': str(files.records), 'replays': str(files.replays),
        'played': {k: played.get(k) for k in ('version', 'code', 'data')},
        'route': route.name, 'route_identity': route.identity,
        'games': len(want), 'visits': len(visits), 'qualifying': len(rows),
        'states': {'dir': files.path(STATES_SUFFIX).name, **dict(counts)},
        'harvests': headers[0]['harvests'], 'summary': files.path(SUMMARY_SUFFIX).name,
        'build_seconds': sum(h['seconds'] for h in headers),
    }
    index = files.path(INDEX_SUFFIX)
    write_lines(index, [header, *rows])
    write_json_atomic(files.path(SUMMARY_SUFFIX), {'criteria_version': CRITERIA_VERSION, 'code': header['code'],
                                                   'set': files.stem, 'steps': summary}, indent=None)
    return index, files.path(SUMMARY_SUFFIX)


def load_index(path, version: Optional[int] = None) -> tuple[dict, list]:
    """(header, qualifying rows) of an index; refuses one built under other criteria than `version` (default this
    code's)."""
    want = CRITERIA_VERSION if version is None else version
    lines = read_lines(Path(path))
    header = next(lines)
    if header.get('kind') != 'visit-index' or header.get('criteria_version') != want:
        raise IndexError_(f"{path}: criteria version {header.get('criteria_version')}, this code judges version "
                          f"{CRITERIA_VERSION}: build the index again (or name its version to read it as it is)")
    return header, list(lines)


# ------------------------------------------------------------------------------------------------ sampling

class Mined:
    """One or more sets' indexes and summaries, pooled per route step."""

    def __init__(self, records: list, version: Optional[int] = None):
        self.sets, self.rows, self.frames, self.summary = [], defaultdict(list), defaultdict(list), {}
        for rec in records:
            files = SetFiles(rec)
            header, rows = load_index(files.path(INDEX_SUFFIX), version)
            summary = json.loads(files.path(SUMMARY_SUFFIX).read_text())['steps']
            if self.sets and header['route_identity'] != self.sets[0][1]['route_identity']:
                raise IndexError_(f"{files.stem}: built on another route than {self.sets[0][0].stem}: pooled steps "
                                  "would be different rooms")
            self.sets.append((files, header))
            for row in rows:
                row['set'] = files.stem
                self.rows[row['step']].append(row)
            for key, s in summary.items():
                self.frames[s['step']].extend(s['frames'])
                merged = self.summary.setdefault(s['step'], {**s, 'visits': 0, 'through': 0, 'qualifying': 0,
                                                             'clock': 0, 'outcomes': Counter(), 'reasons': Counter(),
                                                             'failed': Counter(), 'examples': defaultdict(list)})
                for k in ('visits', 'through', 'qualifying', 'clock'):
                    merged[k] += s[k]
                for k in ('outcomes', 'reasons', 'failed'):
                    merged[k].update(s[k])
                for reason, ex in s['examples'].items():
                    merged['examples'][reason].extend([[files.stem, *e] for e in ex][:EXAMPLES - len(
                        merged['examples'][reason])])
        for step in self.frames:
            self.frames[step].sort()

    def cuts(self, step: int) -> tuple:
        f = self.frames.get(step) or []
        if not f:
            return None, None
        return float(np.percentile(f, 10)), float(np.percentile(f, 20))


def group_of(row: dict) -> tuple:
    return (float(row['hearts']), int(row['bombs']))


def preference(row: dict) -> tuple:
    """Within a tier: fewer waits and reversals first, then faster, then a fixed hash of the game."""
    h = hashlib.sha256(f"{row['set']}:{row['seed']}:{row['index']}".encode()).hexdigest()
    return (row['waits'] + row['reversals'], row['frames'], h)


def cap_games(rows: list, per_game: int) -> list:
    """`rows` in `preference` order, at most `per_game` visits a game (a seed)."""
    out, seen = [], Counter()
    for row in sorted(rows, key=preference):
        key = (row['set'], row['seed'])
        if seen[key] < per_game:
            seen[key] += 1
            out.append(row)
    return out


def sample_step(rows: list, cut10: Optional[float], cut20: Optional[float], n: int, clock_share: float = 0.05,
                per_game: int = 1) -> dict:
    """The owner's rule for one room (route step): N from the qualifying visits at or under the 10th percentile of
    all its visits' frames if there are enough, else from those under the 20th, else every qualifying visit (the
    gap filled other ways). Each tier holds at most `per_game` visits a game (a seed), the game's best by
    `preference` among its visits in the tier; within it the hearts x bombs groups keep their share (`allocate`)."""
    top10 = cap_games([r for r in rows if cut10 is not None and r['frames'] <= cut10], per_game)
    top20 = cap_games([r for r in rows if cut20 is not None and r['frames'] <= cut20], per_game)
    capped = cap_games(rows, per_game)
    if len(top10) >= n:
        tier, pool = 'top10', top10
    elif len(top20) >= n:
        tier, pool = 'top20', top20
    else:
        tier, pool = 'all', capped
    chosen = pool if len(pool) <= n else allocate(pool, n, clock_share)
    return {'tier': tier, 'pool': len(pool), 'top10': len(top10), 'top20': len(top20), 'qualifying': len(capped),
            'chosen': chosen, 'gap': max(0, n - len(chosen)), 'clock': sum(bool(r['clock']) for r in chosen)}


def allocate(pool: list, n: int, clock_share: float) -> list:
    """N of `pool` (in `preference` order): each hearts x bombs group its share by largest remainder, the clock at
    most `clock_share` of a group's picks (rounded half up), and one clock visit in the room's N wherever the pool
    holds any (in the largest group that has one, in place of its last pick)."""
    groups = defaultdict(list)
    for row in pool:
        groups[group_of(row)].append(row)
    total = len(pool)
    quota = {g: n * len(rs) / total for g, rs in groups.items()}
    alloc = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: (-(quota[g] - alloc[g]), g))[:n - sum(alloc.values())]:
        alloc[g] += 1
    picked = {}
    for g, rs in groups.items():
        take = alloc[g]
        clocks = [r for r in rs if r['clock']]
        cap = min(len(clocks), math.floor(clock_share * take + 0.5))
        picks = clocks[:cap] + [r for r in rs if not r['clock']][:take - cap]
        if len(picks) < take:           # too few without the clock: fill from the rest in order
            picks += [r for r in rs if r not in picks][:take - len(picks)]
        picked[g] = sorted(picks, key=preference)
    if not any(r['clock'] for ps in picked.values() for r in ps):
        holders = [g for g, rs in groups.items() if alloc[g] and any(r['clock'] for r in rs)]
        if holders:
            g = max(holders, key=lambda g: (alloc[g], g))
            clock = next(r for r in groups[g] if r['clock'])
            picked[g] = picked[g][:-1] + [clock]
    return [r for ps in picked.values() for r in ps]


def sample(mined: Mined, n: int, clock_share: float = 0.05, per_game: int = 1) -> dict:
    out = {}
    for step in sorted(set(mined.summary) | set(mined.rows)):
        cut10, cut20 = mined.cuts(step)
        out[step] = {'cut10': cut10, 'cut20': cut20,
                     **sample_step(mined.rows.get(step, []), cut10, cut20, n, clock_share, per_game)}
    return out


# ------------------------------------------------------------------------------------------------ scripted demonstrations

# The r59 overworld rooms of a demonstration snapshot (scripts/experiments/r59_ow_hits.py): its stats file's room
# name -> the door of the route step it plays (dock-55 is 0x55's second visit from N, the recorder's).
R59_DOORS = {'ox17-owner': '0_17s', 'dock-55': '0_55n_v2', 'dock-3f': '0_3fn', 'safe-55': '0_55s',
             'safe-38': '0_38s', 'safe-5d': '0_5dn'}


def scripted_visits(snapshot: Path, route: Route) -> dict:
    """{(step, variant): [(frames, bag on entry or None) of each kept scripted visit]} of a demonstration snapshot:
    the darknut builders' per-visit records (`<name>.jsonl`, kept: exit-correct with no hit) and the r59 rules' run
    stats (`r59-stats/<room>.<seed|arrivals>.json`, kept: exit-correct with no hit; no bag)."""
    from .arrivals import door_of_step   # pylint: disable=import-outside-toplevel
    doors = {door_of_step(s): s['index'] for s in route.steps}
    out = defaultdict(list)
    for path in sorted(snapshot.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            v = json.loads(line)
            door = v['start'].split('_', 1)[1].rsplit('_', 1)[0]
            step = doors.get(door)
            if step is not None and v.get('ending') == 'exit-correct' and not v.get('hits'):
                out[(step, path.stem)].append((int(v['frames']), v.get('bag')))
    for path in sorted((snapshot / 'r59-stats').glob('*.json')):
        room, source = path.stem.rsplit('.', 1)
        if room not in R59_DOORS or source == 'tracks':
            continue
        step = doors.get(R59_DOORS[room])
        for v in json.loads(path.read_text()):
            if step is not None and v.get('ending') == 'exit-correct' and not v.get('hits'):
                out[(step, f'{room} {source}')].append((int(v['frames']), None))
    return dict(out)


# ------------------------------------------------------------------------------------------------ the report

HARD_ROOMS = ((9, 0x10), (4, 0x32))     # Reverse C and the Breakfast Room: the owner's suspects
SIZES = (50, 100, 150)


def _n(x) -> str:
    return f'{x:,}' if isinstance(x, int) else ('' if x is None else str(x))


def _share(a: int, b: int) -> str:
    return f'{100 * a / b:.1f}%' if b else '-'


def _groups(rows: list, top: Optional[int] = None) -> str:
    c = Counter(group_of(r) for r in rows)
    items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    shown = items if top is None else items[:top]
    text = ', '.join(f'{h:g}h/{b}b {k}' for (h, b), k in shown)
    return text + (f', +{len(items) - top} more' if top is not None and len(items) > top else '')


def _reasons(s: dict, top: int = 3) -> str:
    return '; '.join(f'{r} {k:,}' for r, k in list(Counter(s['reasons']).most_common())[:top])


def report(mined: Mined, route: Route, scripted: Optional[dict] = None, chosen_n: int = 150) -> str:
    """The coverage report (markdown)."""
    samples = {n: sample(mined, n) for n in sorted({*SIZES, chosen_n})}
    steps = sorted(mined.summary)
    lines = []
    sets = ', '.join(f"`{f.stem}` ({h['games']:,} games, {h['visits']:,} route visits, {h['qualifying']:,} "
                     f"qualifying)" for f, h in mined.sets)
    head = mined.sets[0][1]
    lines += ["# Visit index: the route's room visits that qualify as demonstrations", '',
              f"Sets: {sets}. Played by {head['played'].get('version')} ({head['played'].get('code')}). Index code "
              f"`{head['code']['commit'][:10]}` ({head['code']['describe']}), criteria version "
              f"{head['criteria_version']}.", '']
    total = sum(h['visits'] for _, h in mined.sets)
    qual = sum(h['qualifying'] for _, h in mined.sets)
    states = Counter()
    for _, h in mined.sets:
        states.update({k: v for k, v in h['states'].items() if isinstance(v, int)})
    lines += [f"- **{qual:,} of {total:,} route visits qualify** ({_share(qual, total)}).",
              f"- Entry states: {states['written']:,} written, {states['reused']:,} named from the harvest "
              f"(identical arrival, {_share(states['reused'], states['written'] + states['reused'])}), "
              f"{states.get('harvest_differs', 0):,} harvest arrivals differing, "
              f"{states.get('no_arrival', 0):,} visits without one.", '']

    def tier_cells(step):
        out = []
        for n in SIZES:
            t = samples[n][step]
            out.append(f"{t['tier']}" + (f" (gap {t['gap']})" if t['gap'] else ''))
        return out

    gap_steps = [s for s in steps if samples[chosen_n][s]['gap']]
    hard = [s for s in steps if (route.steps[s]['level'], route.steps[s]['room']) in HARD_ROOMS]
    up_front = hard + sorted((s for s in gap_steps if s not in hard), key=lambda s: (-samples[chosen_n][s]['gap'], s))
    lines += ['## The hard rooms first', '',
              f"Reverse C 9x10, the Breakfast Room 4x32, then every room with a gap at N = {chosen_n} "
              f"({len(gap_steps)} of {len(steps)} route steps), the largest gap first. \"top 10%\" and \"top 20%\": "
              "qualifying visits at or under that percentile of all the step's through visits' frames (hits "
              "included).", '',
              '| step | room | from→to | family | visits | through | qualifying | top 10% | top 20% | N=50 | N=100 '
              '| N=150 | commonest failures |', '|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|']
    for s in up_front:
        m, t = mined.summary[s], samples[chosen_n][s]
        lines.append(f"| {s} | {m['room']} | {m['entry']}→{m['exit']} | {m['specialist']} | {m['visits']:,} | "
                     f"{m['through']:,} | {m['qualifying']:,} | {t['top10']:,} | {t['top20']:,} | "
                     + ' | '.join(tier_cells(s)) + f" | {_reasons(m)} |")
    lines += ['', '### Why visits fail there (examples)', '']
    for s in up_front:
        m = mined.summary[s]
        lines.append(f"- **{s} {m['room']}** ({m['specialist']}): " + _reasons(m, 6))
        for reason, _ in Counter(m['reasons']).most_common(4):
            for e in m['examples'].get(reason, [])[:1]:
                at = f", frame {e[2]}" if e[2] is not None else ''
                lines.append(f"  - {reason}: `{e[0]}` seed {e[1]}{at}: {e[3]}")
    lines += ['', '## Every route step', '',
              'Tier: where N comes from (`top10`, `top20`, or `all` qualifying with the gap). Clock: the share of '
              'qualifying visits that took a clock. Groups: qualifying visits by hearts and bombs on entry (the six '
              'largest; every group in the appendix).', '',
              '| step | room | from→to | visits | through | p10 / p20 / median frames | qualifying | top 10% | '
              'top 20% | N=50 | N=100 | N=150 | clock | groups |',
              '|---|---|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---|']
    for s in steps:
        m, t = mined.summary[s], samples[chosen_n][s]
        p10, p20 = mined.cuts(s)
        med = float(np.median(mined.frames[s])) if mined.frames.get(s) else None
        pct = f"{p10:.0f} / {p20:.0f} / {med:.0f}" if p10 is not None else '-'
        lines.append(f"| {s} | {m['room']} | {m['entry']}→{m['exit']} | {m['visits']:,} | {m['through']:,} | {pct} | "
                     f"{m['qualifying']:,} | {t['top10']:,} | {t['top20']:,} | " + ' | '.join(tier_cells(s))
                     + f" | {_share(m['clock'], m['qualifying'])} | {_groups(mined.rows.get(s, []), 6)} |")
    reasons = Counter()
    for s in steps:
        reasons.update(mined.summary[s]['reasons'])
    lines += ['', '## Failures over every step', '', '| reason | visits |', '|---|---:|']
    lines += [f'| {r} | {k:,} |' for r, k in reasons.most_common()]
    if scripted:
        lines += scripted_section(mined, route, scripted, samples[chosen_n], chosen_n)
    lines += ['', f"## The criteria (version {head['criteria_version']}), as the index judges them", '']
    lines += [f"- **{name}**: {text}." for name, text in head['criteria'].items()]
    lines += ['', '**The sampling rule** (`sample_step`): the cuts are the 10th and 20th percentiles of every '
              'through visit of the route step (left by the step\'s own exit, hits and all; deaths, retreats and '
              'wrong exits are counted as visits but not in the cuts), over all the sets given. N comes from the '
              'qualifying visits at or under the 10% cut if there are N, else at or under the 20% cut, else every '
              'qualifying visit and the gap; each tier holds at most one visit a game (a seed), its best by the '
              'order below among its visits in the tier. Within the tier the hearts x bombs groups on entry keep '
              'their share (largest remainder); in each group the clock is at most 5% of its picks (rounded half '
              'up), and the room\'s N holds at least one clock visit wherever the tier has any; the order inside a '
              'group is fewer waits + reversals, then fewer frames, then a fixed hash of the game. A tier no larger '
              'than N is taken whole, clocks and all.']
    lines += ['', '## Appendix: qualifying visits by hearts and bombs on entry', '']
    for s in steps:
        rows = mined.rows.get(s, [])
        if rows:
            lines.append(f"- {s} {mined.summary[s]['room']}: {_groups(rows)}")
    return '\n'.join(lines) + '\n'


def scripted_section(mined: Mined, route: Route, scripted: dict, picked: dict, n: int) -> list:
    lines = ['', f'## Scripted against mined (N = {n})', '',
             "Each scripted file's kept visits (exit-correct, no hit) against the mined sample of the same route "
             "step: how many scripted visits are faster than the slowest mined visit in the sample, and, where the "
             "scripted file holds one bag, against the sample's visits that came in with that bag. The scripted "
             "frames are the builders' own counts from the start state; the mined ones the records' (first frame "
             "of control to the exit).", '',
             '| step | room | scripted file | bag | kept | scripted p10 / median / max | mined sample (tier) | mined '
             'min / median / max | scripted faster than the slowest mined | mined of that bag: n, slowest | '
             'scripted faster than it |',
             '|---|---|---|---:|---:|---|---|---|---:|---|---:|']
    for (step, name), visits in sorted(scripted.items()):
        t = picked.get(step)
        rows = t['chosen'] if t else []
        chosen = sorted(r['frames'] for r in rows)
        f = sorted(x for x, _ in visits)
        bags = Counter(bag for _, bag in visits)
        bag = bags.most_common(1)[0][0] if len(bags) == 1 else None
        sp = f"{np.percentile(f, 10):.0f} / {np.median(f):.0f} / {f[-1]}" if f else '-'
        mp = f"{chosen[0]} / {np.median(chosen):.0f} / {chosen[-1]}" if chosen else '-'
        faster = sum(x < chosen[-1] for x in f) if chosen else None
        same = sorted(r['frames'] for r in rows if bag is not None and r['bombs'] == bag)
        same_text = f"{len(same)}, {same[-1]}" if same else ('0' if bag is not None else '-')
        same_faster = sum(x < same[-1] for x in f) if same else None
        room = mined.summary[step]['room'] if step in mined.summary else room_label(
            route.steps[step]['level'], route.steps[step]['room'], route.steps[step]['in_cave'])
        lines.append(f"| {step} | {room} | {name} | {'' if bag is None else bag} | {len(f)} | {sp} | "
                     f"{len(chosen)} ({t['tier'] if t else '-'}) | {mp} | {_n(faster)} | {same_text} | "
                     f"{_n(same_faster)} |")
    return lines


# ------------------------------------------------------------------------------------------------ the command line

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.visit_index', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help="judge one part of a set's games")
    b.add_argument('set', help='the records (SET.jsonl)')
    b.add_argument('--replays', default=None, metavar='DIR',
                   help="the set's replay folder (default: the manifest's, or replays/<stem> or <stem> beside it)")
    b.add_argument('--part', default='0/1', help='I/K: the I-th (0-based) of K slices of the games by seed')
    b.add_argument('--jobs', type=int, default=1, help='games judged at once (processes)')
    b.add_argument('--harvest', action='append', default=[], metavar='DIR',
                   help="a harvest of the same games (python -m triforce.arrivals harvest): an identical arrival "
                        "is named instead of written")
    b.add_argument('--route-steps', default=None, metavar='FILE.json',
                   help="the route as the set's code had it: _native.route_steps(route) there (a list), or "
                        "{steps, stretches, namespace, bomb_rules}; default this checkout's")
    m = sub.add_parser('merge', help='join the parts into the index and its summary')
    m.add_argument('set')
    m.add_argument('--replays', default=None)
    m.add_argument('--route-steps', default=None)
    for name, text in (('report', 'the coverage report'), ('sample', "N visits a route step by the owner's rule")):
        p = sub.add_parser(name, help=text)
        p.add_argument('sets', nargs='+', help='the records of each set (their indexes beside them)')
        p.add_argument('--out', required=True)
        p.add_argument('--route-steps', default=None)
        p.add_argument('--n', type=int, default=150, help='visits a route step (default 150)')
        p.add_argument('--clock-share', type=float, default=0.05)
        p.add_argument('--per-game', type=int, default=1)
        p.add_argument('--criteria-version', type=int, default=None,
                       help="read indexes built under these criteria (default: this code's)")
        if name == 'report':
            p.add_argument('--scripted', default=None, metavar='DIR',
                           help='a demonstration snapshot (data/demos/<name>) to compare with')
    args = parser.parse_args(argv)
    try:
        if args.command == 'build':
            files = SetFiles(args.set, args.replays)
            route = Route(files.route, args.route_steps)
            part, parts = (int(x) for x in args.part.split('/'))
            print(build(files, route, part, parts, [Path(h) for h in args.harvest], args.jobs,
                        progress=lambda t: print(t, flush=True)))
        elif args.command == 'merge':
            files = SetFiles(args.set, args.replays)
            for path in merge(files, Route(files.route, args.route_steps)):
                print(path)
        else:
            mined = Mined(args.sets, args.criteria_version)
            route = Route(mined.sets[0][0].route, args.route_steps)
            if args.command == 'report':
                scripted = scripted_visits(Path(args.scripted), route) if args.scripted else None
                Path(args.out).write_text(report(mined, route, scripted, args.n))
            else:
                picked = sample(mined, args.n, args.clock_share, args.per_game)
                header = {'kind': 'visit-sample', 'n': args.n, 'clock_share': args.clock_share,
                          'per_game': args.per_game, 'criteria_version': mined.sets[0][1]['criteria_version'],
                          'code': code_info(), 'sets': [str(f.records) for f, _ in mined.sets],
                          'steps': {str(s): {k: v for k, v in t.items() if k != 'chosen'} for s, t in picked.items()}}
                rows = [{**r, 'sample_tier': t['tier']} for _, t in sorted(picked.items()) for r in t['chosen']]
                with open(args.out, 'w') as out:
                    for line in [header, *rows]:
                        out.write(json.dumps(line) + '\n')
            print(args.out)
    except IndexError_ as e:
        print(f'visit_index: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
