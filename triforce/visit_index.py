"""A set's room visits that qualify as demonstrations, mined from its whole games' replays (2.0.5.0, the owner, Dec 14:
"walk/mine them all first [...] drop a file next to them which has a table of 'frame#, room, [savestate]' which
meets our criteria only so that we could scan through these files").

    python -m triforce.visit_index build SET.jsonl [--part I/K] [--harvest DIR ...] [--route-steps FILE.json]
    python -m triforce.visit_index merge SET.jsonl
    python -m triforce.visit_index report SET.jsonl ... --out README.md [--scripted DIR]
    python -m triforce.visit_index sample SET.jsonl ... --n 150 --out FILE.jsonl
    python -m triforce.visit_index demos SAMPLE.jsonl --out DIR [--part I/K] [--jobs N] [--skip DOOR ...]
                                         [--only DOOR ...]
    python -m triforce.visit_index demos-merge SAMPLE.jsonl --out DIR [--table FILE.md]

**A set** is a chain's records (``eval-chain`` output: one run a line, its room visits under ``rooms``), its
``<SET>.meta.json`` and the replays it recorded (the manifest's ``arguments.replays``, else ``replays/<stem>``
beside it). Any version's set: the route is the checking-out code's (``_native.route_steps``) or a table written
by the set's own code (``--route-steps``: the JSON list ``_native.route_steps(route)`` gives there), checked
against every visit's record (room and specialist at its step) before anything is judged.

**Built** (``build``, one short job per part of the games): every replay is played once on the emulator alone
(``_native.ReplayPlayer``), its visits judged frame by frame while it plays (``VisitJudge``), each visit dropped at
its first failure (fail early) while the game plays on to its next visit. What a visit's record already says
fails it (``record_failures``) is never played for. ``merge`` joins the parts into:

- ``<SET stem>.visits.jsonl.gz``: a header line (``kind: visit-index``, the criteria version and text, the code
  commit, the set, the route's identity, counts, states written and reused), then **one line per qualifying visit
  only** (``index_row``): game, route step, room, entry and exit, the replay's frame range and the nearest state to
  replay from, hearts, max hearts, bombs, keys and rupees on entry, frames in the room, the clock, waits and
  reversals (``teacher_check.decode``), the specialist and policy, its stratum (``stratum``) and its entry state.
- ``<SET stem>.visits.summary.json``: per route step over **all** its visits, failing ones included: the count by
  outcome, every through visit's frames (sorted: the speed cuts are taken from them, ``pct`` holds p10, p20,
  median, p75, p90), the same by stratum (``strata``: each one's visits and its through visits' frames), the
  qualifying count and the failures by reason with up to three examples each.
- ``<SET stem>.visit-states/``: the entry state of every qualifying visit (``s<seed>_<step>_v<visit>.state``:
  the machine on the last frame before the room's entry, the bombs and keys its record says Link came in with,
  exactly as ``python -m triforce.arrivals harvest`` saves an arrival); a harvest's identical arrival
  (``--harvest DIR``) is named instead of written again (by its absolute path; a written state's is relative to
  the set's folder). The capture is the machine before its frame's memory edits, the harvest's after them; the
  bombs and keys are written again, so only another edit on that very frame could part them (none seen).

**Changing a criterion** means bumping ``CRITERIA_VERSION`` and building again: a reader refuses an index of
another version (``load_index``). Not judged here: drops wiped by a maze loop inside one visit (d3first has none),
and Link's own bombs against cheat-granted ones (d3first grants none).

``sample`` takes N visits a route step by the owner's rule, stratum by stratum (``sample_step``), ``report`` writes
the coverage report.

**Strata** (Dec 22; 2.0.6.0's stage 1: ``~/zelda/research/heart-drops/README.md``, ``waiting/README.md``). A step's
visits are of up to eight kinds (``stratum``, from the visit's record): the route's objective was to fight in the room
or to cross it; a heart or a fairy lay in reach while Link was hurt, or none did; and (Dec 26) a pack of bombs fell that
his bag had room for, or none did (2.0.6.1 takes a pack in 14% of its crossings of 7x29 and in 32% of 3x5b's, and the
fastest tenth of either held none: the pickups its bomb-drop rule was made for).  A fight is slower than a
crossing and a detour for a heart slower than none, so the fastest tenth of a step's visits held no fight where most
arrivals cross (Patra's 9x16 W: 4,725 fight rows in the demonstrations from 2.0.4.0's games, none from 2.0.5.0's) and
no hurt pickup (7x1c W, 5x24 E, 1x35 S).  Each stratum is therefore sampled as a room of its own, the fastest of its
own visits, and N is shared among them as the step's arrivals split (every visit of the step, failing ones
included: the situation's share, whatever the games did in it; the lead, Dec 22: "sharing by what 2.0.5.0's
games did would pass on the habit we are trying to fix").  A stratum with fewer qualifying visits than its share is
taken whole and gives the rest back to the step's others in proportion, so a step keeps its N; the sample and the
report mark it ``short``: there the games themselves must supply more.  Within a stratum the same goes for what Link
brought (2.1.0.0, ``load_of``: his bag empty, 1 to 3 bombs or more; half his hearts or fewer): the fastest visits are
those of a full bag, so 7x2a's demonstrations held one arrival without a bomb in 150 where the games hold one in two.
And of the visits a scan found a defect in (``--scanned``; ``triforce.demo_rewrite`` plays those again to an end picked
after the fact) a step takes at most half its sample.  An index built before the strata or the loads (its rows and
summary without them) gets them from the set's records when it is read (``record_strata``: no replay is played).

**Demonstrations from the sample** (``demos``, one short job per part of its games; 2.0.5.0, the owner, Dec 14):
each game's replay is played once, and each of its sampled visits is played again through **today's** env and task
(``demo_env``: the visit's family task on the route, its observation, mask and executor, the split swing as it has
it; the entry state loaded exactly, nothing drawn) with the old network's recorded actions (DECISIONS, named by the
replay's own action table, ``action_text``) fed in. Each decision writes a row: today's observation, today's mask,
the old action in today's indices. **The whole visit is dropped** (``DROP_REASONS``) when today's mask forbids an
action it took, or the play leaves the recording: a decision at another frame than the replay's, a machine (RAM and
PRG-RAM) that is not the replay's at a decision or where the episode ends, an episode that ends before the visit's
last decision, after it or in no success. ``demos-merge`` writes one file a route step (``mined-<door>.npz``, the
lab's ``demos`` format) and ``mined-demos.json``, the tally per step (sampled, converted, dropped by reason with
examples, rows) and per family its files and groups (one group a step: the task's ``demos: {files, groups}``).
"""

import argparse
import bisect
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

CRITERIA_VERSION = 3       # 1: the first build (Dec 14); 2: the room's bombs by the route's floor and lying, full
                           # health against the containers he leaves with; 3: a refused treasure taken fails (Dec 17)
CRITERIA = {
    'damage': "no damage: health as the game shows it never falls, and Link's invincibility timer ($4F0) never "
              "rises while the clock ($66C) is off on both frames (a hit hidden by a heal in the same decision, or "
              "one under a half heart), but for a Bubble's touch (its curse bytes $4C/$52E rise within 2 frames) "
              "and the whirlwind's pickup ($522 set); the record's hits (decisions that lost health) count too",
    'key': "no wrong door unlocked: a key spent while a locked door that is not the step's exit, nor a door into "
           "the route's next room, opens (critic.rs critique_wasted_key)",
    'treasure': "the route's key taken where the step takes the room's treasure (routes.yaml treasure absent, or "
                "if_bombs_below N with fewer bombs in) and that treasure is a key: taken by the last frame in the "
                "room; and a treasure the step refuses (routes.yaml treasure: refuse, 5x65 heading W) not taken: the "
                "room's item-taken flag (asm:Item_TryTake) clear on the visit's first frame in the room and set on "
                "its last fails (the critic's penalty-refused-treasure)",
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
FIGHT, CROSS, DROP, PACK = 'fight', 'cross', '+drop', '+bombs'     # a stratum's name: fight or cross, then what fell
BAG = 8                     # a bag short of this has room for a dropped pack (the bag both routes start with)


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
        stored = self.dir.parent / self.stem
        if self.dir.name == 'chains' and stored.is_dir():       # a landed version's set in the store: 1000/chains/<stem>.jsonl
            return stored                                       # beside 1000/<stem>/; the folder it was played into may go
        if given:
            path = Path(given)
            if not path.is_absolute() and output and str(self.records).endswith(output):
                path = Path(str(self.records)[:-len(output)]) / given
            if path.is_dir():
                return path
        beside = [self.dir / 'replays' / self.stem, self.dir / self.stem]
        for fallback in beside:
            if fallback.is_dir():
                return fallback
        raise IndexError_(f"{self.records}: no replay folder (manifest arguments.replays {given!r}, nor "
                          f"{', '.join(str(path) for path in beside)}): give --replays")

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


def stratum(visit: dict) -> str:
    """The stratum of a visit, from its record: ``fight`` when the route's objective was to fight in the room at any
    of its decisions (``goal_fought``, zelda::goals: the room's monsters, or its bombs below the route's floor), else
    ``cross``; ``+drop`` when a heart or a fairy lay where Link could walk to it while he was hurt (``hurt_drop``);
    ``+bombs`` when a dropped pack was taken, or lay or ran out while he left with room in the bag.
    The situation, not what Link did in it, and the same for every visit whatever its outcome: the strata's shares are
    the arrivals'."""
    if visit.get('goal_fought') is None or visit.get('drops') is None:
        raise IndexError_(f"a visit of step {visit.get('step')} has no goal_fought or no drops in its record (a set "
                          f"from before they were recorded): its stratum is unknown")
    untaken = visit['bomb_drop_left'] + visit['bomb_drop_expired'] > 0 and visit['bombs_out'] < BAG
    return ((FIGHT if visit['goal_fought'] else CROSS) + (DROP if hurt_drop(visit) else '')
            + (PACK if visit['bomb_drop_taken'] or untaken else ''))


def load_of(hearts: float, containers: float, bombs: int) -> str:
    """What Link brings to the door, coarsely (2.1.0.0): his bag ``empty``, ``low`` (1 to 3) or ``bombs`` (4 and more),
    and ``hurt`` with half his hearts or fewer."""
    return ('bombs' if bombs > 3 else 'low' if bombs else 'empty') + ('+hurt' if 2 * hearts <= containers else '')


def hurt_drop(visit: dict) -> bool:
    """A heart or a fairy dropped in the visit (its record's ``drops``, zelda::supply ``DropNote``) within Link's
    reach while he was hurt.  In reach: a walk led to it when it appeared (``to_drop``), or he took it (a drop can
    have no walk at the moment it appears and be taken all the same: 21 of 1,519 hurt pickups in 150 of 2.0.5.0's
    games).  Hurt: hearts missing when it appeared (``deficit``), or a hit taken while it lay (``hits``).  Left or
    expired counts as taken does."""
    return any((note.get('to_drop') is not None or note.get('fate') == 'taken')
               and ((note.get('deficit') or 0) > 0 or (note.get('hits') or 0) > 0) for note in visit['drops'])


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
        # A refused treasure (version 3): the room's item-taken flag on the first frame in the room (None: not yet).
        self.refuses = treasure_rule(s)[0] == 'refuse'
        self.taken_in: Optional[bool] = None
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
            if self.refuses:
                self.taken_in = bool(_native.decode_ram(ram).room['item_taken'])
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
        if self.last is None and self.refuses:
            self.taken_in = bool(_native.decode_ram(ram).room['item_taken'])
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
        if self.refuses and self.taken_in is False and room['item_taken'] and not self.done:
            self.fail('treasure', 'refused-taken', "the room's treasure taken (the step refuses it: treasure: refuse)",
                      frame)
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
                        'hearts': v['health_in'], 'bombs': v['bombs_in'], 'stratum': stratum(v),
                        'load': load_of(v['health_in'], v['max_health'], v['bombs_in']),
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
        'specialist': v['specialist'], 'policy': v.get('policy'), 'stratum': stratum(v),
        'load': load_of(v['health_in'], v['max_health'], v['bombs_in']),
    }


# ------------------------------------------------------------------------------------------------ build and merge

def part_games(runs: list, part: int, parts: int, key=lambda r: r['seed']) -> list:
    """Part `part` (0-based) of `parts` contiguous slices of the runs in seed order (or `key`'s)."""
    runs = sorted(runs, key=key)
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


def strata_of(visits: Iterable[tuple]) -> dict:
    """A step's ``strata`` from its visits as (stratum, load, frames, whether it left by the step's exit): per stratum
    its visits and its through visits' frames, sorted, and the same by what Link brought (``loads``, ``load_of``)."""
    out: dict = {}
    for name, load, frames, through in visits:
        found = out.setdefault(name, {'visits': 0, 'frames': [], 'loads': {}})
        for pool in (found, found['loads'].setdefault(load, {'visits': 0, 'frames': []})):
            pool['visits'] += 1
            if through:
                bisect.insort(pool['frames'], frames)
    return dict(sorted(out.items()))


def step_summary(route: Route, visits: list) -> dict:
    """Per route step over all its visits: counts by outcome, the through visits' frames (sorted) and percentiles,
    the same by stratum, the qualifying count, the clock among them, failures by reason with examples, and each
    criterion's failures."""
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
            'strata': strata_of((v['stratum'], v['load'], v['frames'], v['outcome'] == 'exit-correct') for v in vs),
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

def record_strata(files: SetFiles, rows: list, summary: dict) -> None:
    """An index built before the strata (Dec 22) or before their loads (Dec 26): gives every qualifying row its
    ``stratum`` and ``load`` and every step of ``summary`` its ``strata``, from the set's own records (``stratum`` of each visit: nothing is played).  Refuses
    records that are not the index's: a step whose visits or through frames are not the summary's, a row without
    its visit."""
    by_visit = {(row['seed'], row['index']): row for row in rows}
    visits = defaultdict(list)
    for run in files.runs():
        seed = int(run['seed'])
        for k, v in enumerate(run['rooms']):
            if v.get('step') is None:
                continue
            name = stratum(v)
            load = load_of(v['health_in'], v['max_health'], v['bombs_in'])
            visits[v['step']].append((name, load, v['frames'], v['outcome'] == 'exit-correct'))
            row = by_visit.get((seed, k))
            if row is not None:
                row['stratum'], row['load'] = name, load
    for s in summary.values():
        found = strata_of(visits.get(s['step'], ()))
        if (sum(x['visits'] for x in found.values()) != s['visits']
                or sorted(f for x in found.values() for f in x['frames']) != s['frames']):
            raise IndexError_(f"{files.records}: step {s['step']}'s visits are not those of the index's summary "
                              f"(the records of another set, or changed since the index was built)")
        s['strata'] = found
    missing = sum('load' not in row for row in rows)
    if missing:
        raise IndexError_(f"{files.records}: {missing} of the index's rows have no visit in the records")


class Mined:
    """One or more sets' indexes and summaries, pooled per route step.  ``log``: told when a set's strata are read
    from its records (an index built before them: minutes for a set of thousands of games)."""

    def __init__(self, records: list, version: Optional[int] = None, log=lambda text: None):
        self.sets, self.rows, self.frames, self.summary = [], defaultdict(list), defaultdict(list), {}
        for rec in records:
            files = SetFiles(rec)
            header, rows = load_index(files.path(INDEX_SUFFIX), version)
            summary = json.loads(files.path(SUMMARY_SUFFIX).read_text())['steps']
            if self.sets and header['route_identity'] != self.sets[0][1]['route_identity']:
                raise IndexError_(f"{files.stem}: built on another route than {self.sets[0][0].stem}: pooled steps "
                                  "would be different rooms")
            if any('load' not in row for row in rows) or any('strata' not in s for s in summary.values()):
                log(f"{files.stem}: an index from before the strata: reading them from {files.records}")
                record_strata(files, rows, summary)
            self.sets.append((files, header))
            for row in rows:
                row['set'] = files.stem
                self.rows[row['step']].append(row)
            for key, s in summary.items():
                self.frames[s['step']].extend(s['frames'])
                merged = self.summary.setdefault(s['step'], {**s, 'visits': 0, 'through': 0, 'qualifying': 0,
                                                             'clock': 0, 'outcomes': Counter(), 'reasons': Counter(),
                                                             'failed': Counter(), 'examples': defaultdict(list),
                                                             'strata': {}})
                for k in ('visits', 'through', 'qualifying', 'clock'):
                    merged[k] += s[k]
                for k in ('outcomes', 'reasons', 'failed'):
                    merged[k].update(s[k])
                for reason, ex in s['examples'].items():
                    merged['examples'][reason].extend([[files.stem, *e] for e in ex][:EXAMPLES - len(
                        merged['examples'][reason])])
                for name, found in s['strata'].items():
                    pooled = merged['strata'].setdefault(name, {'visits': 0, 'frames': [], 'loads': {}})
                    pairs = [(pooled, found)] + [(pooled['loads'].setdefault(load, {'visits': 0, 'frames': []}), part)
                                                 for load, part in found['loads'].items()]
                    for into, part in pairs:
                        into['visits'] += part['visits']
                        into['frames'] = sorted(into['frames'] + part['frames'])
        for step in self.frames:
            self.frames[step].sort()

    def cuts(self, step: int) -> tuple:
        return cuts_of(self.frames.get(step) or [])


def cuts_of(frames: list) -> tuple:
    """(the 10th, the 20th percentile) of `frames`; (None, None) of none."""
    if not frames:
        return None, None
    return float(np.percentile(frames, 10)), float(np.percentile(frames, 20))


def visit_key(row: dict) -> str:
    return f"{row['set']}/{row['seed']}/{row['index']}"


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


def sample_pool(rows: list, cut10: Optional[float], cut20: Optional[float], n: int, clock_share: float = 0.05,
                per_game: int = 1) -> dict:
    """The owner's rule for one pool of qualifying visits (a room's, or one stratum's of it): N from those at or under
    the 10th percentile of the frames of all the pool's visits if there are enough, else from those under the 20th,
    else every qualifying visit (the gap filled other ways). Each tier holds at most `per_game` visits a game (a
    seed), the game's best by `preference` among its visits in the tier; within it the hearts x bombs groups keep
    their share (`allocate`)."""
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


def quotas(strata: dict, n: int) -> dict:
    """N shared among a step's strata as its visits split (largest remainder; a tie to the name first in order)."""
    total = sum(s['visits'] for s in strata.values())
    exact = {name: n * s['visits'] / total for name, s in strata.items()}
    quota = {name: int(q) for name, q in exact.items()}
    for name in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), k))[:n - sum(quota.values())]:
        quota[name] += 1
    return quota


def shares(strata: dict, holds: dict, n: int) -> dict:
    """Each stratum's share of N: as the step's visits split (``quotas``), but no more than the qualifying visits the
    stratum holds (``holds``).  One that runs short takes all it has, and what is left of N is shared again among the
    others as their visits split, until none runs short (or every stratum is taken whole, the step's gap)."""
    share, left, rest = {}, n, dict(strata)
    while rest:
        quota = quotas(rest, left)
        short = [name for name in rest if holds[name] < quota[name]]
        if not short:
            share.update(quota)
            break
        for name in short:
            share[name] = holds[name]
            left -= holds[name]
            del rest[name]
    return {name: share[name] for name in strata}


def sample_step(rows: list, cut10: Optional[float], cut20: Optional[float], n: int, clock_share: float = 0.05,
                per_game: int = 1, strata: Optional[dict] = None, defective: frozenset = frozenset()) -> dict:
    """One room's (route step's) sample.  ``strata`` (its summary's: per stratum the visits and the through visits'
    frames; None: the room is one pool, cut at ``cut10`` and ``cut20``): each stratum is a pool of its own
    (``sample_pool``), cut at the percentiles of its own through visits' frames, and takes its share of N as the
    step's visits split, so a room's fights and its hurt drops are shown as often as real arrivals meet them, each by
    its fastest visits.  Inside a stratum the same is done by what Link brought (``loads``, 2.1.0.0: the fastest visits of
    7x2a held a bomb in 149 of 150, its arrivals in 52%): each load takes its share of the stratum as the arrivals split,
    by its own fastest.  ``defective``: the visits (``visit_key``) a scan found to need a rewrite; where the sample would
    hold more than half of them, each load takes at most half its share from them.  A stratum with fewer qualifying visits than that is taken whole and the rest of its share
    goes back to the others (``shares``): a step keeps its N while its qualifying visits last.  Per stratum in
    ``strata``: its visits, ``due`` (its share as the visits split), ``share`` (what it gives), ``short`` (it gave
    less than its due), its cuts, tier and pool; the room's ``tier`` is its strata's when they agree, else ``mixed``.
    A room of one stratum samples as one pool."""
    if strata is None:
        return sample_pool(rows, cut10, cut20, n, clock_share, per_game)
    of = {name: [r for r in rows if r['stratum'] == name] for name in strata}
    due = quotas(strata, n)

    def pick(cap: bool) -> tuple:
        by_stratum, chosen = {}, []
        holds = {name: len(cap_games(found, per_game)) for name, found in of.items()}
        if cap:
            holds = {name: min(held, 2 * len(cap_games([r for r in of[name] if visit_key(r) not in defective], per_game)))
                     for name, held in holds.items()}
        for name, share in shares(strata, holds, n).items():
            low, high = cuts_of(strata[name]['frames'])
            picked = sample_loads(
                of[name], strata[name]['loads'], share, clock_share, per_game, defective if cap else ())
            chosen += picked.pop('chosen')
            by_stratum[name] = (share, low, high, picked)
        return by_stratum, chosen

    found, chosen = pick(False)
    if 2 * sum(visit_key(r) in defective for r in chosen) > n:
        found, chosen = pick(True)
    by_stratum = {}
    for name, (share, low, high, picked) in found.items():
        by_stratum[name] = {'visits': strata[name]['visits'], 'through': len(strata[name]['frames']),
                            'due': due[name], 'share': share, 'short': share < due[name], 'cut10': low, 'cut20': high,
                            **picked, 'chosen': share - picked['gap']}
    tiers = {s['tier'] for s in by_stratum.values() if s['share']}
    total = {key: sum(s[key] for s in by_stratum.values()) for key in ('pool', 'top10', 'top20', 'qualifying',
                                                                     'clock')}
    return {'tier': tiers.pop() if len(tiers) == 1 else 'mixed', **total, 'gap': n - len(chosen), 'chosen': chosen,
            'strata': by_stratum}


def sample_loads(rows: list, loads: dict, n: int, clock_share: float, per_game: int, defective=()) -> dict:
    """``sample_pool`` of one stratum's ``rows``, load by load: N shared as the stratum's visits split over ``loads``
    (``shares``), each load's fastest by its own frames. ``defective``: visits of which a load takes at most half."""
    def pools(name):
        own = cap_games([r for r in rows if r['load'] == name], per_game)
        return [r for r in own if visit_key(r) not in defective], [r for r in own if visit_key(r) in defective]

    clean, marred = {}, {}
    for name in loads:
        clean[name], marred[name] = pools(name)
    holds = {name: len(clean[name]) + (min(len(marred[name]), len(clean[name])) if defective else 0) for name in loads}
    parts = {}
    for name, share in shares(loads, holds, n).items():
        cuts = cuts_of(loads[name]['frames'])
        part = sample_pool(clean[name] + marred[name], *cuts, share, clock_share, per_game)
        if defective and 2 * sum(visit_key(r) in defective for r in part['chosen']) > share:
            some = sample_pool(marred[name], *cuts, share // 2, clock_share, per_game)['chosen']
            rest = sample_pool(clean[name], *cuts, share - len(some), clock_share, per_game)
            part = {**part, 'tier': rest['tier'], 'chosen': some + rest['chosen'], 'gap': rest['gap'],
                    'clock': sum(bool(r['clock']) for r in some + rest['chosen'])}
        parts[name] = part
    tiers = {p['tier'] for p in parts.values() if p['chosen']}
    chosen = [r for p in parts.values() for r in p['chosen']]
    return {'tier': tiers.pop() if len(tiers) == 1 else 'mixed',
            **{key: sum(p[key] for p in parts.values()) for key in ('pool', 'top10', 'top20', 'qualifying', 'clock')},
            'gap': n - len(chosen), 'chosen': chosen,
            'loads': {name: {'visits': loads[name]['visits'], 'chosen': len(p['chosen']), 'tier': p['tier']}
                      for name, p in parts.items()}}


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


def sample(mined: Mined, n: int, clock_share: float = 0.05, per_game: int = 1,
           defective: frozenset = frozenset()) -> dict:
    out = {}
    for step in sorted(set(mined.summary) | set(mined.rows)):
        cut10, cut20 = mined.cuts(step)
        strata = (mined.summary.get(step) or {}).get('strata') or None
        out[step] = {'cut10': cut10, 'cut20': cut20,
                     **sample_step(mined.rows.get(step, []), cut10, cut20, n, clock_share, per_game, strata, defective)}
    return out


# ------------------------------------------------------------------------------------------------ mined demonstrations

DEMOS_PREFIX = 'mined-'
DEMOS_PARTS_SUFFIX = '.parts'
DEMOS_TALLY = 'mined-demos.json'
DROP_REASONS = {
    'no-state': "the index holds no entry state for the visit",
    'record': "the replay's decisions in the visit are not the record's count",
    'frames': "today's env decided at another frame than the replay (its executor played the action longer or "
              "shorter), or ran past the visit's end",
    'diverged': "the machine at a decision is not the replay's at that frame",
    'masked': "today's mask forbids the action the old network took there",
    'ending': "today's env ended the episode before the visit's last decision, played on past it, or ended it in "
              "something other than a success",
    'error': "today's env refused the visit (the message says why)",
}


def action_text(table: dict, triple) -> str:
    """A recorded decision's head indices as the action its replay's META ``actions`` table names (``'MOVE N 16'``,
    ``'WAIT E 8'``, ``'SWORD N'``, ``'SWORD N SPLIT'``, ``'RECORDER'``): what today's indices are read from."""
    kind, direction, third = (int(x) for x in triple)
    name = table['kinds'][kind]
    text = name + (f" {table['directions'][direction]}" if table['directional'][kind] else '')
    if table['timed'][kind]:
        lengths = table['wait_durations'] if name == 'WAIT' else table['durations']
        return f'{text} {lengths[third]}'
    forms = (table.get('forms') or [[]] * len(table['kinds']))[kind]
    return f'{text} {forms[third]}' if forms and third and forms[third] else text


def demos_file(door: str) -> str:
    """The demonstration file of a route step, by its door (``mined-4_32w.npz``)."""
    return f'{DEMOS_PREFIX}{door}.npz'


_DEMO_ENVS: dict = {}


def demo_env(family: str, route: str, timing: str):
    """The family's task on ``route`` as training plays it (``specialists/<route>/<family>.yaml``: its observation,
    mask and executor, the split swing as the task has it), but every reset loads its state exactly
    (``exact_starts``: no RNG, spawn, entry-rule or fresh-room draw) and draws no RAM (``ram_randomization`` off):
    the machine the replay recorded, as it recorded it, on a console of its ``timing``: on the other a game's recorded
    actions part from it at a sample fetch. One a process, reused."""
    key = (family, route, timing)
    if key not in _DEMO_ENVS:
        _DEMO_ENVS[key] = _native.Env(demo_task(family, route).replace(ram_randomization={}), explicit_starts=True,
                                      exact_starts=True, timing=timing)
    return _DEMO_ENVS[key]


def demo_task(family: str, route: str):
    """The family's task on ``route`` (``lab.collect.task_yaml``)."""
    from .lab.collect import task_yaml               # pylint: disable=import-outside-toplevel
    from .specialist import load_specialist          # pylint: disable=import-outside-toplevel
    return load_specialist(task_yaml(f'{family}@{route}'))


def task_switches(family: str, route: str) -> dict:
    """The task's ``obs:`` switches (its booleans): what a step's file records it was played with."""
    return {k: v for k, v in demo_task(family, route).to_dict()['obs'].items() if isinstance(v, bool)}


class Dropped(Exception):
    """A visit converted no row (``reason``: a key of ``DROP_REASONS``)."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f'{reason}: {detail}')
        self.reason, self.detail = reason, detail


class GamePlayer:
    """One game's replay played forward once (a visit's machine is read at its decision frames, visits in frame
    order; going back costs a seek from the replay's nearest state)."""

    def __init__(self, data: bytes):
        self.player = _native.ReplayPlayer(data)

    def ram_at(self, frame: int) -> bytes:
        """RAM then PRG-RAM before input frame ``frame`` (as ``GameState.ram``)."""
        now = self.player.frame
        if frame < now:
            self.player.seek(frame)
        elif frame > now and self.player.step(frame - now) != frame - now:
            raise Dropped('frames', f'the replay ends before frame {frame}')
        return self.player.ram().tobytes()

    def state_at(self, frame: int) -> bytes:
        """The machine before input frame ``frame`` as a TFZSTATE file's bytes."""
        self.ram_at(frame)
        return bytes(self.player.save_state())


def _differs(a: bytes, b: bytes, top: int = 6) -> str:
    at = [i for i in range(min(len(a), len(b))) if a[i] != b[i]][:top]
    return ', '.join(f'${i if i < 0x800 else i - 0x800 + 0x6000:04X} {a[i]}/{b[i]}' for i in at)


# The power-on start (a step whose entry is `start`, 0x77): the index's entry state is a frame of the game's start
# screen, from which today's env decides one frame before the chain did (its machine is the replay's at the chain's
# decision frame - 1). The replay's own machine this many frames before the chain's first decision brings the env's
# first decision onto the chain's frame and machine (every one of the sample's 150 visits).
START_LEAD = 2


def visit_start(row: dict, route: str, first: int, game: GamePlayer, links: Path, set_dir: Path) -> Path:
    """The state a sampled visit's env is reset from, linked under ``links`` by the name the env reads the route, step
    and door from (a harvest's: ``<route>_<door>_h<seed>_<index>``): the index's entry state (a relative path under
    ``set_dir``), or for a power-on start's visit the replay's own machine ``START_LEAD`` frames before its first
    decision (``first``, a frame). Raises ``Dropped`` when the index holds no entry state."""
    from .arrivals import door_of_step                       # pylint: disable=import-outside-toplevel
    step = _native.route_steps(route)[row['step']]
    name = f"{_native.route_namespace(route)}_{door_of_step(step)}_h{row['seed']}_{row['index']}.state"
    link = links / name
    if step['entry'] == 'start':
        link.write_bytes(game.state_at(first - START_LEAD))
    else:
        state = row.get('state')
        if not state:
            raise Dropped('no-state', 'no entry state in the index')
        path = Path(state['path'])
        if not link.exists():
            link.symlink_to(path if path.is_absolute() else Path(set_dir) / path)
    return link


def reset_visit(row: dict, route: str, link: Path, clips_allowed: bool, timing: str):
    """The visit's family env (``demo_env``) reset from ``link`` (``visit_start``): (env, first observation). Raises
    ``Dropped`` (``error``) when the env refuses it."""
    env = demo_env(row['specialist'], route, timing)
    env.set_clips_allowed(clips_allowed)
    try:
        obs, _ = env.reset(seed=0, options={'start_state': str(link)})
    except Exception as error:                                     # noqa: BLE001  the env's refusal is the finding
        raise Dropped('error', f'{type(error).__name__}: {error}') from error
    return env, obs


class Recorded:
    """A sampled visit's recorded actions played through today's env (``play_recorded``): the env where the play
    stopped, its next observation, the rows so far (observations, action indices) and the env's frames since the
    visit's first decision."""

    def __init__(self, env, obs: dict, observations: list, actions: list, frames: int):
        self.env, self.obs, self.observations, self.actions, self.frames = env, obs, observations, actions, frames


def play_recorded(row: dict, route: str, replay: dict, game: GamePlayer, links: Path, check_ram: bool = True,
                  on_decision=None, stop: Optional[int] = None) -> Recorded:
    """One sampled visit played again through today's env and task from its entry state (``visit_start``), the old
    network's recorded actions fed in, as ``convert_visit`` does. ``check_ram``: compare the machine with the replay's
    at every decision and at the end (``game`` plays the replay up to there); without it only the decision frames and
    the ending are checked. ``on_decision(env, k, text, frame)`` is called before decision ``k`` is played; ``stop``:
    return before decision ``stop`` (unplayed) instead of playing to the end. Raises ``Dropped`` as ``convert_visit``
    does."""
    from .demos import action_indices, legal                # pylint: disable=import-outside-toplevel
    from .model import MASK_KEY                              # pylint: disable=import-outside-toplevel
    frames = replay['frames']
    lo, hi = (int(x) for x in np.searchsorted(frames, [row['frame_in'], row['frame_out']]))
    if hi - lo != row['decisions'] or hi == lo:
        raise Dropped('record', f"{hi - lo} decisions in frames {row['frame_in']}-{row['frame_out']}, the record "
                                f"{row['decisions']}")
    link = visit_start(row, route, int(frames[lo]), game, links, replay['set_dir'])
    env, obs = reset_visit(row, route, link, bool(replay['visits'][row['index']].get('clips_allowed', True)),
                           replay['timing'])
    start = int(frames[lo])
    observations, actions = [], []
    info, ended = {}, False
    for j in range(lo, hi):
        k = j - lo
        if k == stop:
            return Recorded(env, obs, observations, actions, int(env.snapshot().total_frames))
        at = start + int(env.snapshot().total_frames)
        if at != frames[j]:
            raise Dropped('frames', f'decision {k}: the env decides at frame {at}, the replay at {frames[j]}')
        if check_ram:
            ram = bytes(env.state.ram)
            recorded = game.ram_at(at)
            if ram != recorded:
                raise Dropped('diverged', f'decision {k} (frame {at}): {_differs(recorded, ram)} (replay/env)')
        text = action_text(replay['table'], replay['actions'][j])
        indices = action_indices(text)
        if not legal(obs[MASK_KEY], indices):
            raise Dropped('masked', f'decision {k} (frame {at}): {text}')
        if on_decision is not None:
            on_decision(env, k, text, at)
        observations.append(obs)
        actions.append(indices)
        obs, _, terminated, truncated, info = env.step(text)
        ended = terminated or truncated
        if ended and j + 1 < hi:
            raise Dropped('ending', f"decision {k} of {hi - lo} ended the episode ({info.get('ending')})")
    if not ended or info.get('outcome') != 'success':
        raise Dropped('ending', f"after the visit's last decision: {info.get('ending') if ended else 'not ended'}")
    at = start + int(env.snapshot().total_frames)
    if at > row['frame_out']:
        raise Dropped('frames', f"the env's episode ends at frame {at}, past the visit's end {row['frame_out']}")
    if check_ram:
        recorded = game.ram_at(at)
        if bytes(env.state.ram) != recorded:
            raise Dropped('diverged', f'the end (frame {at}): {_differs(recorded, bytes(env.state.ram))} '
                                      '(replay/env)')
    return Recorded(env, obs, observations, actions, at - start)


def convert_visit(row: dict, route: str, replay: dict, game: GamePlayer, links: Path) -> dict:
    """One sampled visit played again through today's env and task from its entry state, the old network's recorded
    actions fed in (``play_recorded``): its rows (today's observation and mask, the old action in today's indices) as
    ``demo_arrays`` gives them. Raises ``Dropped`` when the visit gives none: today's mask forbids an action it took,
    or the play leaves the replay's (a decision at another frame, a machine that differs from the replay's at a
    decision or where the env's episode ends, an episode that ends early, late or in no success). A power-on start's
    visit starts from the replay's machine ``START_LEAD`` frames before its first decision instead of the index's
    entry state."""
    from .demos import demo_arrays                           # pylint: disable=import-outside-toplevel
    played = play_recorded(row, route, replay, game, links)
    return demo_arrays(played.observations, played.actions)


def game_replay(set_dir, replay: str) -> tuple[dict, GamePlayer]:
    """A game's replay (``replay``: its path under the set's folder ``set_dir``) as ``play_recorded`` reads it (its
    decisions' frames and actions, its action table, its visits' records, the console's timing it was recorded in) and
    its ``GamePlayer``."""
    data = (Path(set_dir) / replay).read_bytes()
    parsed = _native.Replay(data)
    decisions = parsed.decisions()
    return ({'set_dir': Path(set_dir), 'frames': np.asarray(decisions['frame']), 'actions': decisions['action'],
             'table': parsed.meta['actions'], 'timing': parsed.meta.get('timing', 'V1'),
             'visits': [e['record'] for e in parsed.events() if e['type'] == 'visit']}, GamePlayer(data))


def convert_game(task: tuple) -> list:
    """A game's sampled visits (``task``: route, the set's folder, the visits), in frame order, with one pass of its
    replay: per visit ``(sample row, arrays or None, (reason, detail) or None)``."""
    import tempfile                                          # pylint: disable=import-outside-toplevel
    route, set_dir, rows = task
    rows = sorted(rows, key=lambda r: r['frame_in'])
    replay, game = game_replay(set_dir, rows[0]['replay'])
    out = []
    with tempfile.TemporaryDirectory(prefix='mined-demos-') as links:
        for row in rows:
            try:
                out.append((row, convert_visit(row, route, replay, game, Path(links)), None))
            except Dropped as drop:
                out.append((row, None, (drop.reason, drop.detail)))
    return out


def read_sample(path) -> tuple[dict, list]:
    """(header, rows) of a ``sample`` file."""
    with open(path) as file:
        lines = [json.loads(line) for line in file if line.strip()]
    if not lines or lines[0].get('kind') != 'visit-sample':
        raise IndexError_(f'{path}: not a visit sample (python -m triforce.visit_index sample)')
    return lines[0], lines[1:]


def sample_games(header: dict, rows: list, skip: Iterable[str] = (), route: str = 'd3first',
                 only: Iterable[str] = ()) -> list:
    """The sample's games as ``convert_game`` tasks, in a fixed order (set, seed), less the visits of the doors in
    ``skip`` and, given ``only``, of every door not in it."""
    from .arrivals import door_of_step                       # pylint: disable=import-outside-toplevel
    steps = _native.route_steps(route)
    dirs = {SetFiles(s).stem: str(SetFiles(s).dir) for s in header['sets']}
    games = defaultdict(list)
    for row in rows:
        door = door_of_step(steps[row['step']])
        if door not in skip and (not only or door in only):
            games[(row['set'], int(row['seed']))].append(row)
    return [(route, dirs[s], games[(s, seed)]) for s, seed in sorted(games)]


def demos_part_dir(out: Path, part: int, parts: int) -> Path:
    return Path(f'{out}{DEMOS_PARTS_SUFFIX}') / f'part-{part:03d}-of-{parts:03d}'


def convert_part(sample_path, out: Path, part: int, parts: int, jobs: int = 1, skip: Iterable[str] = (),
                 route: str = 'd3first', progress=print, only: Iterable[str] = ()) -> Path:
    """Converts part ``part`` of ``parts`` of the sample's games (contiguous slices in (set, seed) order), ``jobs``
    games at once, into ``<out>.parts/part-I-of-K/``: ``step-SSS.npz`` (every converted visit's rows of the step,
    in game order) and ``visits.jsonl.gz`` (every visit: converted with its rows, or dropped with the reason).
    ``only``: the doors converted (default every door but ``skip``)."""
    from multiprocessing import get_context                 # pylint: disable=import-outside-toplevel
    from .demos import write_demos                           # pylint: disable=import-outside-toplevel
    header, rows = read_sample(sample_path)
    games = part_games(sample_games(header, rows, skip, route, only), part, parts,
                       key=lambda g: (g[2][0]['set'], int(g[2][0]['seed'])))
    started = time.time()
    results = {}
    with get_context('spawn').Pool(max(1, jobs)) as pool:
        for n, (i, visits) in enumerate(pool.imap_unordered(_convert_task, list(enumerate(games))), 1):
            results[i] = visits
            kept = sum(arrays is not None for _, arrays, _ in visits)
            progress(f"{visits[0][0]['set']} seed {visits[0][0]['seed']}: {kept} of {len(visits)} visits converted "
                     f"({n}/{len(games)}, {time.time() - started:.0f}s)")
    lines, by_step = [], defaultdict(list)
    for i in sorted(results):
        for row, arrays, drop in results[i]:
            line = {key: row[key] for key in ('set', 'seed', 'step', 'index', 'room', 'entry', 'specialist')}
            if arrays is None:
                line.update(reason=drop[0], detail=drop[1])
            else:
                line['rows'] = int(arrays['actions'].shape[0])
                by_step[row['step']].append(arrays)
            lines.append(line)
    folder = demos_part_dir(out, part, parts)
    folder.mkdir(parents=True, exist_ok=True)
    for step, parts_of in by_step.items():
        write_demos(folder / f'step-{step:03d}.npz', {k: np.concatenate([a[k] for a in parts_of])
                                                       for k in parts_of[0]})
    write_lines(folder / 'visits.jsonl.gz', [
        {'type': 'part', 'part': part, 'parts': parts, 'sample': str(Path(sample_path).resolve()),
         'code': code_info(), 'route': route, 'skip': sorted(skip), 'only': sorted(only), 'games': len(games),
         'seconds': round(time.time() - started)}, *lines])
    return folder


def _convert_task(task) -> tuple:
    index, game = task
    return index, convert_game(game)


def merge_demos(sample_path, out: Path, route: str = 'd3first') -> dict:
    """Joins the parts (refused when one is missing or converted another sample, skip list or route) into ``out``:
    one file a route step (``demos_file``: the step's door; its converted visits' rows in (set, seed) order) and
    ``mined-demos.json``, the tally: per step its room, door, family, file, visits sampled, converted and dropped by
    reason (with up to three examples), rows; per family its steps' files, the demos block of its task."""
    from .arrivals import door_of_step                       # pylint: disable=import-outside-toplevel
    from .demos import write_demos                           # pylint: disable=import-outside-toplevel
    root = Path(f'{out}{DEMOS_PARTS_SUFFIX}')
    found = sorted(root.glob('part-*-of-*/visits.jsonl.gz'))
    if not found:
        raise IndexError_(f'{root}: no parts')
    heads, lines = [], []
    for path in found:
        it = read_lines(path)
        heads.append(next(it))
        lines.extend(it)
    parts = heads[0]['parts']
    sample = str(Path(sample_path).resolve())
    got = sorted(h['part'] for h in heads)
    only = heads[0].get('only') or []
    if got != list(range(parts)) or any((h['parts'], h['sample'], h['skip'], h['route'], h.get('only') or [])
                                        != (parts, sample, heads[0]['skip'], route, only) for h in heads):
        raise IndexError_(f'{root}: parts {got} of {parts}, or parts of another sample, skip list, door list or route')
    _, rows = read_sample(sample_path)
    steps = _native.route_steps(route)
    sampled = Counter(r['step'] for r in rows if not only or door_of_step(steps[r['step']]) in only)
    tally = {}
    for step in sorted(sampled):
        s = steps[step]
        door = door_of_step(s)
        tally[step] = {'step': step, 'room': room_label(s['level'], s['room'], s['in_cave']), 'door': door,
                       'entry': s['entry'], 'exit': s['exit'], 'family': s['specialist'],
                       'skipped': door in heads[0]['skip'], 'sampled': sampled[step], 'converted': 0,
                       'dropped': Counter(), 'examples': defaultdict(list), 'rows': 0, 'file': None}
    for line in lines:
        t = tally[line['step']]
        if 'reason' in line:
            t['dropped'][line['reason']] += 1
            if len(t['examples'][line['reason']]) < EXAMPLES:
                t['examples'][line['reason']].append(f"{line['set']} seed {line['seed']}: {line['detail']}")
        else:
            t['converted'] += 1
            t['rows'] += line['rows']
    out.mkdir(parents=True, exist_ok=True)
    for step, t in tally.items():
        pieces = [p.parent / f'step-{step:03d}.npz' for p in found]
        pieces = [p for p in pieces if p.is_file()]
        if not pieces:
            continue
        loaded = []
        for piece in pieces:
            with np.load(piece) as data:
                loaded.append({k: data[k] for k in data.files if k != 'action_schema'})
        arrays = {k: np.concatenate([a[k] for a in loaded]) for k in loaded[0]}
        if arrays['actions'].shape[0] != t['rows']:
            raise IndexError_(f"step {step}: {arrays['actions'].shape[0]} rows in the parts' files, "
                              f"{t['rows']} in their visits")
        t['file'] = demos_file(t['door'])
        write_demos(out / t['file'], arrays, task_switches(t['family'], route))
    families = defaultdict(lambda: {'files': [], 'groups': []})
    for t in tally.values():
        if t['file']:
            families[t['family']]['files'].append(t['file'])
            families[t['family']]['groups'].append(t['door'])
    result = {'kind': 'mined-demos', 'sample': sample, 'route': route, 'skip': heads[0]['skip'], 'only': only,
              'code': heads[0]['code'], 'parts': parts,
              'seconds': sum(h['seconds'] for h in heads), 'reasons': DROP_REASONS,
              'steps': [{**t, 'dropped': dict(t['dropped']), 'examples': dict(t['examples'])}
                        for t in tally.values()],
              'families': dict(sorted(families.items()))}
    write_json_atomic(out / DEMOS_TALLY, result)
    return result


def demos_table(tally: dict) -> str:
    """The tally as markdown: per family, then per route step."""
    reasons = [r for r in DROP_REASONS if any(t['dropped'].get(r) for t in tally['steps'])]
    head = ['visits', 'converted', *[f'dropped: {r}' for r in reasons], 'rows']

    def cells(ts):
        n = [sum(t['sampled'] for t in ts), sum(t['converted'] for t in ts),
             *[sum(t['dropped'].get(r, 0) for t in ts) for r in reasons], sum(t['rows'] for t in ts)]
        return [_n(x) for x in n]

    by_family = defaultdict(list)
    for t in tally['steps']:
        by_family[t['family']].append(t)
    lines = ['| family | steps | ' + ' | '.join(head) + ' |', '|---|---:|' + '---:|' * len(head)]
    for family, ts in sorted(by_family.items()):
        lines.append(f'| {family} | {len(ts)} | ' + ' | '.join(cells(ts)) + ' |')
    lines.append('| **all** | ' + f"{len(tally['steps'])} | " + ' | '.join(cells(tally['steps'])) + ' |')
    lines += ['', '| step | room | from→to | family | file | ' + ' | '.join(head) + ' |',
              '|---:|---|---|---|---|' + '---:|' * len(head)]
    for t in tally['steps']:
        name = f"`{t['file']}`" if t['file'] else ('kept scripted' if t['skipped'] else 'none')
        lines.append(f"| {t['step']} | {t['room']} | {t['entry']}→{t['exit']} | {t['family']} | {name} | "
                     + ' | '.join(cells([t])) + ' |')
    return '\n'.join(lines) + '\n'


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
    lines += strata_section(mined, samples[chosen_n], chosen_n)
    reasons = Counter()
    for s in steps:
        reasons.update(mined.summary[s]['reasons'])
    lines += ['', '## Failures over every step', '', '| reason | visits |', '|---|---:|']
    lines += [f'| {r} | {k:,} |' for r, k in reasons.most_common()]
    if scripted:
        lines += scripted_section(mined, route, scripted, samples[chosen_n], chosen_n)
    lines += ['', f"## The criteria (version {head['criteria_version']}), as the index judges them", '']
    lines += [f"- **{name}**: {text}." for name, text in head['criteria'].items()]
    lines += ['', '**The sampling rule** (`sample_step`): a step\'s visits are split into strata (the route\'s '
              'objective was to fight in the room or to cross it; a heart or a fairy lay in reach while Link was hurt, '
              'or none did), N is shared among them as every visit of the step splits (largest remainder), and each '
              'stratum is sampled as a room of its own; a stratum with fewer qualifying visits than its share is '
              'taken whole and the rest of its share goes back to the others as their visits split (marked '
              '**short** above). In a stratum the cuts are the 10th and 20th percentiles of '
              'its through visits (left by the step\'s own exit, hits and all; deaths, retreats and '
              'wrong exits are counted as visits but not in the cuts), over all the sets given. Its share comes from '
              'the qualifying visits at or under the 10% cut if there are enough, else at or under the 20% cut, '
              'else from every qualifying visit; each tier holds at most one visit a game (a seed), its best '
              'by the order below among its visits in the tier. Within the tier the hearts x bombs groups on entry '
              'keep their share (largest remainder); in each group the clock is at most 5% of its picks (rounded '
              'half up), and the picks hold at least one clock visit wherever the tier has any; the order inside a '
              'group is fewer waits + reversals, then fewer frames, then a fixed hash of the game. A tier no larger '
              'than its share is taken whole, clocks and all.']
    lines += ['', '## Appendix: qualifying visits by hearts and bombs on entry', '']
    for s in steps:
        rows = mined.rows.get(s, [])
        if rows:
            lines.append(f"- {s} {mined.summary[s]['room']}: {_groups(rows)}")
    return '\n'.join(lines) + '\n'


def strata_section(mined: Mined, picked: dict, n: int) -> list:
    """The report's strata: every route step whose visits are of more than one stratum, a row a stratum."""
    lines = ['', f'## The strata (N = {n})', '',
             "Every route step whose visits are of more than one stratum (`stratum`: the route's objective was to "
             "fight in the room or to cross it; `+drop`: a heart or a fairy lay in reach while Link was hurt). Due: "
             "the stratum's part of N as all the step's visits split. Sampled: what it gives; **short** where it "
             "holds fewer qualifying visits than its due (the rest of its due went to the step's other strata: there "
             "the games must supply more). p10 / p20: of the stratum's own through visits. Tier: where its sample "
             "comes from.", '',
             '| step | room | stratum | visits | of the step | through | p10 / p20 frames | qualifying | due | sampled '
             '| tier |', '|---|---|---|---:|---:|---:|---|---:|---:|---|---|']
    for step in sorted(picked):
        strata = picked[step].get('strata') or {}
        if len(strata) < 2:
            continue
        total = sum(s['visits'] for s in strata.values())
        for name, s in strata.items():
            cuts = '-' if s['cut10'] is None else f"{s['cut10']:.0f} / {s['cut20']:.0f}"
            lines.append(f"| {step} | {mined.summary[step]['room']} | {name} | {s['visits']:,} | "
                         f"{_share(s['visits'], total)} | {s['through']:,} | {cuts} | {s['qualifying']:,} | "
                         f"{s['due']} | {s['chosen']}{' **short**' if s['short'] else ''} | "
                         f"{s['tier'] if s['share'] else '-'} |")
    return lines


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
        if name == 'sample':
            p.add_argument('--scanned', action='append', default=[], metavar='WORK/NAME',
                           help="a rewrite's work folder (`triforce.demo_rewrite scan`; repeatable): of the visits it found "
                                'a defect in, a step takes at most half its sample')
        if name == 'report':
            p.add_argument('--scripted', default=None, metavar='DIR',
                           help='a demonstration snapshot (data/demos/<name>) to compare with')
    d = sub.add_parser('demos', help="convert one part of a sample's visits into demonstration rows")
    d.add_argument('sample', help='the sample (SAMPLE.jsonl, `sample`)')
    d.add_argument('--out', required=True, metavar='DIR',
                   help='the build folder: this part goes under DIR.parts/, demos-merge writes DIR')
    d.add_argument('--part', default='0/1', help="I/K: the I-th (0-based) of K slices of the sample's games")
    d.add_argument('--jobs', type=int, default=1, help='games converted at once (processes)')
    d.add_argument('--skip', action='append', default=[], metavar='DOOR',
                   help="a route step's door (0_5dn) whose visits are not converted (its scripted files stay)")
    d.add_argument('--only', action='append', default=[], metavar='DOOR',
                   help="convert this door's visits alone (repeatable; the merge tallies those doors alone)")
    dm = sub.add_parser('demos-merge', help="join the parts into one file a route step and the tally")
    dm.add_argument('sample')
    dm.add_argument('--out', required=True, metavar='DIR')
    dm.add_argument('--table', default=None, metavar='FILE.md', help='the tally as markdown tables')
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
        elif args.command in ('demos', 'demos-merge'):
            route = SetFiles(read_sample(args.sample)[0]['sets'][0]).route
            if args.command == 'demos':
                part, parts = (int(x) for x in args.part.split('/'))
                print(convert_part(args.sample, Path(args.out), part, parts, args.jobs, args.skip, route,
                                   progress=lambda t: print(t, flush=True), only=args.only))
            else:
                tally = merge_demos(args.sample, Path(args.out), route)
                if args.table:
                    Path(args.table).write_text(demos_table(tally))
                print(Path(args.out) / DEMOS_TALLY)
        else:
            mined = Mined(args.sets, args.criteria_version, log=lambda text: print(text, file=sys.stderr, flush=True))
            route = Route(mined.sets[0][0].route, args.route_steps)
            if args.command == 'report':
                scripted = scripted_visits(Path(args.scripted), route) if args.scripted else None
                Path(args.out).write_text(report(mined, route, scripted, args.n))
            else:
                from .demo_rewrite import defective     # pylint: disable=import-outside-toplevel
                marred = frozenset().union(*(defective(folder) for folder in args.scanned))
                picked = sample(mined, args.n, args.clock_share, args.per_game, marred)
                header = {'kind': 'visit-sample', 'n': args.n, 'clock_share': args.clock_share,
                          'per_game': args.per_game, 'scanned': args.scanned, 'criteria_version': mined.sets[0][1]['criteria_version'],
                          'code': code_info(), 'sets': [str(f.records) for f, _ in mined.sets],
                          'steps': {str(s): {k: v for k, v in t.items() if k != 'chosen'} for s, t in picked.items()}}
                rows = [{**r, 'sample_tier': (t['strata'][r['stratum']] if 'strata' in t else t)['tier']}
                        for _, t in sorted(picked.items()) for r in t['chosen']]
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
