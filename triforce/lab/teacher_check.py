"""A teacher's exit check (TeacherCheck, Dec 12; docs/lab.md "A teacher's exit check").

    python -m triforce.lab.teacher_check NEW (--base OLD [--base-code ROOT] | --base-records FILE|RUN)
        [--rooms 3x7b,9x30] [--families zol,gibdo] [--hearts full,half] [--episodes 100] [--seed 2000]
        [--act MODE] [--parallel 16] [--out DIR] [--keep-replays] [--no-file] [--plan] [--draws new|base]
                                                                                              (a queue job)
    python -m triforce.lab.teacher_check --judge DIR                                          (re-judges DIR)
    python -m triforce.lab.teacher_check --stamp-draws RECORD.json --base-code ROOT           (no play)

The owner, Dec 12: "There should be exit criteria which says 'hey this teacher is acting weird, go look at it before
calling the teacher done'."  ``lab.health``, ``lab.watch`` and the fixed-hearts reads catch a teacher that fails,
collapses or wins less; every problem 2.0.4.0's teachers brought won as often and played worse (3x7b's walk past the
door, the trap rooms' hits, 9x16's stalled fight, more hits in Dungeon 8 and 7x1b, 6x78's bomb drops left).  This
check plays the new teacher NEW and the previous generation's teacher OLD on the same start states, seed and fixed
hearts, in the act mode the team plays (``registry.ACT_RULE``), and flags every room entry where NEW plays outside
OLD's range.  It is diagnostic only: nothing it finds changes play.

**The play.**  Each family of NEW's run (``run.json`` ``families``), each seed start state of its task
(``lab.collect.task_yaml``; ``--rooms`` / ``--families`` narrow them) at each ``--hearts`` level (``full`` 1.0 of max,
``half`` 0.5, or a fraction), ``--episodes`` a state from ``--seed``, as one ``eval-batch`` a side with ``--replays``.
A side plays on its own code: OLD's networks don't load on newer code (the observation schema), so ``--base-code
ROOT`` (a worktree of OLD's generation, e.g. main for 2.0.3.0's teachers) plays OLD there, each side's task overlay
extending that checkout's own task yaml with the same ``start_states`` list (the same seeds a state) and fixed hearts
(``hp``, no fitted-table draw).  ``--base-records`` (a file, or a store run whose filed records are merged by their
seed, episodes and act, ``merge_records``: the latest set holding every state asked for, else refused,
``choose_base``) plays only NEW, on the record's states, seed, episodes and hearts.  Every check files NEW's record
with its run in the store
(kind ``teacher-check``; the base's too when it was played): the next generation's ``--base-records``.

**The same drawn starts, or no comparison** (the lead, Dec 22).  The same states, seeds and hearts are not yet the
same starts: each side's resets are drawn by its own checkout's task, and 2.0.5.0's darknut drew a full bag for half
of 3x5b W's resets and exactly 4 or 8 bombs at 3x59 N where 2.0.6.0's follows the arrivals, so 2.0.6.0's check read
835 frames against 488 there for the same play.  Before anything is played, each side's own code says what its
overlay draws (``resolved_draws``: its ``ram_randomization`` as resolved; ``relevant_draws``: what bears on the
rooms played).  Alike: played as they are.  Otherwise one side's draws are pinned on the other's overlay and
resolved again (``settle_draws``: the new side's where the base's code takes them, else the base's; ``--draws``
names the side), and both sides play those; when no pin makes them alike the check is refused and names each draw
that differs.  A record keeps what its resets drew (``draws``) and the card says whose draws both played;
``--base-records`` of a record without them (filed before Dec 22) is refused, until ``--stamp-draws RECORD
--base-code ROOT`` has written them from the checkout the record was played on.  ``--plan`` prints all of it
without playing.

**A record** holds one row a visit (the start room's first visit of each episode): frames, hits, hearts lost, the
decisions decoded (MOVE reversals: two decisions in a row moving opposite ways, W-E, N-S or diagonal, any length;
WAITs, and the frames they take, ``wait_frames``: each WAIT at its length, then the frames the replay shows; those
waiting on an event Link set going, a tree burning, a bomb wall, the recorder's pond or a kill's drop, not counted:
``event_waits``), the ending, bombs laid, 10th-kill tries, cheated bombs, the room's drops taken and
left, and from the replay (the bombs' RAM, frame by frame, the rule of ``~/zelda/research/darknut_bombs.py``:
asm:Damage_HandleWeaponHit@CheckDarknut, ``zelda-asm/c/bank1/weapon-damage-death.c``) the bombs that hurt nothing and
those a Darknut parried.  **WAIT is judged by its frames** (their share of the visit's frames), not its decisions
(Waiting, Dec 21: a one-frame wait for a Leever to surface read like idling); where a side's record has no WAIT
frames (filed before Dec 22, its replays gone) the decisions are judged and the metric's label says so.

**The judge** (``RULES``; each metric of a room entry and hearts level, NEW against OLD, at least ``MIN_VISITS`` a
side): a metric is flagged when it is worse by at least ``Z`` standard errors of the difference (two-sample: Welch for
means, pooled for shares, the ratio estimator for shares of sums, a bootstrap for the frame quantiles) **and** by a
floor (an absolute difference and, for frames and reversals, a ratio) large enough to matter.  With one test per
metric, room entry and hearts level, a teacher has hundreds; the floors keep the false alarms of the noise rare (the
calibration: docs/lab.md "A teacher's exit check").  A room is ``LOOK`` when any of its entries has a flag, the
teacher ``LOOK`` when any room is; each flagged entry gets its table, its 3 worst visits for each flag as replays in
``DIR/look/`` and a line saying what to look at.  Output: ``DIR/card.md`` and ``DIR/check.json``; exit 0 either way
(a ``LOOK`` is the card's, not a failed job)."""

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

SCHEMA = 1
RECORD_KIND = 'teacher-check'           # the store's kind of a filed record
SEED = 2000                             # the fixed-hearts reads' seed (lab.watch.PROBE_SEED)
EPISODES = 100                          # a start state's episodes, each side
HEARTS = {'full': 1.0, 'half': 0.5}
MIN_VISITS = 20                         # a room entry is judged with at least this many visits a side
Z = 2.5                                 # standard errors of the difference (2.0 flags 2.5% of a null's entries)
BOOTSTRAP = 400                         # resamples for a frame quantile's standard error
SHOWN_WORST = 3                         # replays kept a flag

# Metrics: (name, label, how, rule).  ``how``: 'mean' of a row value, 'share' of rows (0/1), 'ratio' of two sums,
# 'quantile'.  ``rule``: None (shown only) or (direction, absolute floor, ratio floor); direction +1: worse when
# higher, -1: worse when lower.  The floors (TeacherCheck's calibration, docs/lab.md "A teacher's exit check"):
FRAMES_P50 = (+1, 60.0, 1.20)           # the owner's 20% on the median, and at least one second
FRAMES_P90 = (+1, 120.0, 1.50)          # 50% on the long tail, and at least two seconds
HITS = (+1, 0.15, None)                 # hits a visit: one more hit in about 7 visits
LOST = (+1, 0.25, None)                 # hearts lost a visit
REVERSALS = (+1, 1.0, 2.0)              # "well above": twice the base's and one more a visit
WAIT_SHARE = (+1, 0.10, None)           # WAIT's share of the decisions
ENDING = (+1, 0.03, None)               # an ending kind's share of the visits
WINS = (-1, 0.03, None)
BOMBS_BAD = (+1, 0.15, None)            # bombs that hurt nothing, bombs parried, a visit
BOMBS_RULES = (+1, 0.10, None)          # 10th-kill tries, cheated bombs, a visit
SPOILED = (+1, 0.05, None)              # spoiled bombs' share of the bombs judged (SpoiledBombs: 3x59 10% -> 16%) ...
SWING = (+1, 0.10, None)                # ... and of those with a sword swing in the fuse ...
SPOILED_ROOM = 0.05                     # ... where either side spoils at least this share of its bombs ...
MIN_BOMBS = 20                          # ... judged with at least this many bombs a side
TAKEN = (-1, 0.15, None)                # a drop kind's share taken (of those dropped) ...
MIN_DROPS = 10                          # ... judged with at least this many drops a side
DROP_KINDS = ('bombs', 'hearts', 'rupees', 'fairies')

# joint actions (triforce/actions.py): kind * 32 + direction * 4 + duration; a byte, 255 past 255
MOVE, WAIT = 0, 1
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 7: 4, 5: 6, 6: 5}     # N S W E NW NE SW SE
# WAIT's lengths by its duration index (``_native.WAIT_DURATIONS``, action schema 4; tests/test_teacher_check.py)
# and the frames a WAIT decision takes: its length and the frame it is decided on.  Measured on 60 replays of
# gen7-patra/c1 (2,393 WAITs): length 0 took 1 or 2 frames, 4 took 5 or 6, 8 took 9 or 10 (one 7), 16 took 17 or 18.
WAIT_DURATIONS = (0, 4, 8, 16)
WAIT_FRAMES = tuple(length + 1 for length in WAIT_DURATIONS)

STATE_NAME = re.compile(r'^(?:[a-z0-9]+_)?(\d)_([0-9a-f]{2})([a-z]*)(?:_v\d+)?_\d+$')


# ------------------------------------------------------------------------------------------------ the plan

def parse_rooms(text: Optional[str]) -> Optional[set]:
    """``3x7b,9x30`` (the owner's notation; ``3:0x7b`` too) -> {(3, 0x7b), (9, 0x30)}; None: every room."""
    if not text:
        return None
    rooms = set()
    for part in text.split(','):
        part = part.strip().lower()
        found = re.fullmatch(r'(\d)(?:x|:0x)([0-9a-f]{1,2})', part)
        if not found:
            raise SystemExit(f"--rooms: {part!r} is not a room (3x7b or 3:0x7b)")
        rooms.add((int(found.group(1)), int(found.group(2), 16)))
    return rooms


def state_room(name: str) -> Optional[tuple]:
    """A start state's (level, room, entry) from its name (``d3first_3_7be_0`` -> (3, 0x7b, 'e'))."""
    found = STATE_NAME.match(name)
    return None if found is None else (int(found.group(1)), int(found.group(2), 16), found.group(3))


def parse_hearts(text: str) -> dict:
    """``full,half,0.25`` -> {'full': 1.0, 'half': 0.5, 'f0.25': 0.25}."""
    levels = {}
    for part in text.split(','):
        part = part.strip()
        if part in HEARTS:
            levels[part] = HEARTS[part]
            continue
        try:
            value = float(part)
        except ValueError:
            raise SystemExit(f"--hearts: {part!r} is not full, half or a fraction of max") from None
        if not 0 < value <= 1:
            raise SystemExit(f"--hearts: {part} is not a fraction of max (0 to 1)")
        levels[f'f{value:g}'] = value
    return levels


def room_label(level: int, room: int) -> str:
    return f"{level}x{room:02x}"


def resolve_teacher(text: str) -> dict:
    """A teacher as the CLI takes it (a store run ``FAMILY/RUN``, ``FAMILY/RUN@itN``, a run dir or a ``ckpt.pt``):
    {'name', 'checkpoint', 'run_dir' (the training run its families come from)}."""
    from . import health, watch      # pylint: disable=import-outside-toplevel
    from ..store import split_checkpoint  # pylint: disable=import-outside-toplevel
    name, iteration = split_checkpoint(text)
    if iteration == 'latest':
        raise SystemExit(f"{text}: name the checkpoint (@itN)")
    path = health.resolve_run(name)
    if iteration is not None:
        checkpoint = watch.checkpoint_path(path, iteration)
    else:
        checkpoint = path / 'ckpt.pt' if path.is_dir() else path
    if not checkpoint.is_file():
        raise SystemExit(f"{text}: no checkpoint at {checkpoint}")
    run_dir, _ = health.locate(checkpoint)
    return {'name': text, 'checkpoint': str(checkpoint.resolve()), 'run_dir': str(run_dir)}


def teacher_families(teacher: dict) -> list:
    """The policy keys (``family@route``) the teacher's run trained."""
    from .watch import run_tasks  # pylint: disable=import-outside-toplevel
    return list(run_tasks(Path(teacher['run_dir'])))


_STATES_SCRIPT = """
import json, sys
from pathlib import Path
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist
out = {}
for key in sys.argv[1:]:
    path = task_yaml(key)
    states = sorted(Path(p).stem for p in load_specialist(path).resolve_start_states(None))
    out[key] = {'yaml': str(Path(path).resolve()) if Path(path).is_file() else path, 'states': states}
print(json.dumps(out))
"""


def code_tasks(root: Path, keys: Iterable[str]) -> dict:
    """{key: {'yaml': the task yaml of ``root``'s checkout, 'states': its seed start states}}, asked of that checkout's
    own code (a subprocess in it)."""
    keys = list(keys)
    found = subprocess.run([str(root / '.venv' / 'bin' / 'python'), '-c', _STATES_SCRIPT, *keys], cwd=root,
                           capture_output=True, text=True, check=False)
    if found.returncode != 0:
        raise SystemExit(f"{root}: could not read the tasks of {', '.join(keys)}:\n{found.stderr.strip()}")
    return json.loads(found.stdout.strip().splitlines()[-1])


def plan(keys: list, new_tasks: dict, base_tasks: Optional[dict], rooms: Optional[set],
         families: Optional[set]) -> tuple[dict, list]:
    """{key: the start states both sides play} and the states left out (a note each)."""
    chosen, notes = {}, []
    for key in keys:
        family = key.split('@')[0]
        if families is not None and family not in families:
            continue
        states = []
        for state in new_tasks[key]['states']:
            where = state_room(state)
            if rooms is not None and (where is None or where[:2] not in rooms):
                continue
            if base_tasks is not None and state not in base_tasks.get(key, {}).get('states', ()):
                notes.append(f"{key} {state}: not a start state of the base's task (not compared)")
                continue
            states.append(state)
        if states:
            chosen[key] = states
    return chosen, notes


FIXED_DRAWS = ('hp', 'full_hp', 'chain_hp', 'chain_bombs')     # what every overlay sets itself
NOT_DRAWS = ('reasons',)                                        # a task's words about its draws


def overlay_text(task_yaml: str, family: str, label: str, fraction: float, states: list,
                 pins: Optional[dict] = None, own: Optional[dict] = None) -> str:
    """A side's task overlay: its checkout's task, the chosen start states in one order (the same seeds a state on
    both sides), fixed hearts and no fitted-table draw (the fixed-hearts reads' overlay).  ``pins``: the other side's
    resolved reset draws (``resolved_draws``), written over this task's key by key; a key of this task's ``own``
    draws that the other side lacks is nulled."""
    text = (f"# teacher_check: {family}'s task at fixed hearts ({label}: hp {fraction:g} of max), no fitted-table "
            f"draw: both codes draw alike\n"
            f"extends: {task_yaml}\n"
            f"start_states: [{', '.join(states)}]\n"
            f"ram_randomization:\n"
            f"  hp: [{fraction!r}, {fraction!r}]\n"
            f"  full_hp: null\n"
            f"  chain_hp: null\n"
            f"  chain_bombs: null\n")
    if pins is not None:
        text += "  # the other side's reset draws, pinned: both sides start alike (teacher_check --draws)\n"
        for key in sorted(set(pins) | set(own or {})):
            if key not in FIXED_DRAWS:
                text += f"  {key}: {json.dumps(pins.get(key))}\n"
    return text


def entry_name(key: str, label: str) -> str:
    return f"{key.split('@')[0]}-{label}"


def batch_command(root: Path, side_dir: Path, name: str, checkpoint: str, tasks: dict, chosen: dict, hearts: dict,
                  episodes: int, seed: int, act: str, parallel: int, pins: Optional[dict] = None,
                  own: Optional[dict] = None) -> list:
    """The side's ``eval-batch`` (written overlays under ``side_dir/tasks``; ``pins`` and ``own``: {key: draws},
    ``overlay_text``)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    (side_dir / 'tasks').mkdir(parents=True, exist_ok=True)
    args = [str(root / '.venv' / 'bin' / 'triforce'), 'eval-batch', name, '--parallel', str(parallel),
            '--eval-parallel', str(max(1, parallel // 2)), '--jobs', '2', '--logs-dir', str(side_dir / 'logs')]
    for key, states in chosen.items():
        family = key.split('@')[0]
        for label, fraction in hearts.items():
            entry = entry_name(key, label)
            path = side_dir / 'tasks' / f'{entry}.yaml'
            path.write_text(overlay_text(tasks[key]['yaml'], family, label, fraction, states,
                                         None if pins is None else pins[key], (own or {}).get(key)),
                            encoding='utf-8')
            args += ['--evaluate', f"{entry}: --specialist {path} --checkpoint {checkpoint} --act {act} "
                                   f"--episodes-per-state {episodes} --seed {seed} --clips on "
                                   f"--output {side_dir / 'evals' / (entry + '.json')} "
                                   f"--replays {side_dir / 'replays' / entry}"]
    return args


# ------------------------------------------------------------------------------------------------ the starts' draws

# The exit check of 2.0.6.0's darknut read 835 frames against 488 at 3x5b W for the same play (the lead, Dec 22):
# each side's starts came from its own checkout's task, and 2.0.5.0's drew a full bag for half of 3x5b W's resets and
# exactly 4 or 8 bombs at 3x59 N, where 2.0.6.0's follows the arrivals.  So before anything is played each side's
# code says what its overlay draws (``resolved_draws``); where the two differ in a room played, one side's draws are
# pinned on the other's overlay (``settle_draws``) and resolved again; if they still differ the check is refused and
# says which draws differ.

_DRAWS_SCRIPT = """
import json, sys
from triforce.specialist import load_specialist
out = {}
for item in sys.argv[1:]:
    key, _, path = item.partition('=')
    config = load_specialist(path)
    task = config.to_dict() if hasattr(config, 'to_dict') else json.loads(config.to_json())
    out[key] = task.get('ram_randomization') or {}
print(json.dumps(out))
"""

ROOM_KEY = re.compile(r'^\((\d+), 0x([0-9a-fA-F]{1,2})')


class DrawsError(Exception):
    """A checkout that cannot say what an overlay draws (the message is its own)."""


def resolved_draws(root: Path, tasks: dict, chosen: dict, pins: Optional[dict] = None,
                   own: Optional[dict] = None) -> dict:
    """{key: the ``ram_randomization`` ``root``'s own code resolves for that key's overlay} (full hearts: the hearts
    level changes ``hp`` alone), asked of that checkout in a subprocess; ``pins`` and ``own`` as ``overlay_text``.
    ``DrawsError`` when its code refuses an overlay (a pinned draw it does not know)."""
    import tempfile  # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory(prefix='tcheck-draws-') as folder:
        items = []
        for key, states in chosen.items():
            path = Path(folder) / f"{entry_name(key, 'full')}.yaml"
            path.write_text(overlay_text(tasks[key]['yaml'], key.split('@')[0], 'full', 1.0, states,
                                         None if pins is None else pins[key], (own or {}).get(key)),
                            encoding='utf-8')
            items.append(f"{key}={path}")
        found = subprocess.run([str(root / '.venv' / 'bin' / 'python'), '-c', _DRAWS_SCRIPT, *items], cwd=root,
                               capture_output=True, text=True, check=False)
    if found.returncode != 0:
        raise DrawsError((found.stderr.strip().splitlines() or ['no output'])[-1])
    return json.loads(found.stdout.strip().splitlines()[-1])


def _room(text) -> Optional[tuple]:
    found = ROOM_KEY.match(text) if isinstance(text, str) else None
    return None if found is None else (int(found.group(1)), int(found.group(2), 16))


def relevant_draws(draws: dict, rooms: set) -> dict:
    """A task's resolved draws as they bear on the ``rooms`` played: a map keyed by room (``(3, 0x5b, W)``) or a
    list of rooms keeps the rooms played alone; a setting whose rooms are none of them goes with them (a map's
    ``<name>_share`` too); what is unset (None, empty) is dropped, so a draw one code lacks equals the other's
    default.  The hearts and the fitted-table draws every overlay fixes itself are left out."""
    def cut(value):
        if isinstance(value, dict):
            by_room = any(_room(key) for key in value)
            kept, had, held = {}, by_room, False
            for key, item in value.items():
                if by_room and _room(key) is not None and _room(key) not in rooms:
                    continue
                if isinstance(item, list) and item and all(_room(x) is not None for x in item):
                    had = True
                    item = [x for x in item if _room(x) in rooms]
                    held |= bool(item)
                else:
                    item = cut(item)
                    held |= by_room and item not in (None, {}, [])
                if item not in (None, {}, []):
                    kept[key] = item
            return None if had and not held else kept
        return value
    found = {key: cut(value) for key, value in draws.items() if key not in FIXED_DRAWS + NOT_DRAWS}
    found = {key: value for key, value in found.items() if value not in (None, {}, [])}
    return {key: value for key, value in found.items()
            if not (key.endswith('_share') and key[:-len('_share')] in draws and key[:-len('_share')] not in found)}


def draw_differences(new: dict, base: dict, chosen: dict) -> list:
    """Each reset draw that differs between the two sides in the rooms played: ``family key: new VALUE / base VALUE``
    (``new`` and ``base``: {key: resolved draws}; a key the base has no draws for is said so)."""
    lines = []
    for key, states in chosen.items():
        rooms = {where[:2] for where in map(state_room, states) if where is not None}
        family = key.split('@')[0]
        if key not in base:
            lines.append(f"{family}: the base says nothing of its draws")
            continue
        a, b = relevant_draws(new.get(key) or {}, rooms), relevant_draws(base[key] or {}, rooms)
        for name in sorted(set(a) | set(b)):
            if a.get(name) != b.get(name):
                lines.append(f"{family} {name}: new {json.dumps(a.get(name))} / base {json.dumps(b.get(name))}")
    return lines


def settle_draws(wanted: Optional[str], new: dict, base: dict, chosen: dict, resolve_new, resolve_base) -> dict:
    """Makes both sides' starts alike or refuses: {'drew': 'own' (the tasks draw alike in the rooms played) | 'new'
    | 'base' (that side's draws, pinned on the other's overlay), 'pins': {'new': {key: draws} or None, 'base': ...},
    'differed': the differences found before any pin}.  ``wanted``: None tries the new side's draws on the base's
    overlay, then the base's on the new one's; 'new' or 'base' only that.  ``resolve_new(pins)`` and
    ``resolve_base(pins)``: ``resolved_draws`` of a side with the other's draws pinned (``resolve_base`` None: the
    base is a stored record, which cannot be played again).  ``SystemExit`` (exit 1) naming each draw that differs
    when no pin makes them alike."""
    differed = draw_differences(new, base, chosen)
    if not differed:
        return {'drew': 'own', 'pins': {'new': None, 'base': None}, 'differed': []}
    tried = []
    for side in ([wanted] if wanted else ['new', 'base']):
        if side == 'new' and resolve_base is None:
            tried.append("the new side's draws: the base is a stored record, which cannot be played again")
            continue
        try:
            if side == 'new':
                left = draw_differences(new, resolve_base(new), chosen)
            else:
                left = draw_differences(resolve_new(base), base, chosen)
        except DrawsError as error:
            tried.append(f"the {side} side's draws: the other side's code refuses them ({error})")
            continue
        if not left:
            return {'drew': side, 'pins': {'new': base if side == 'base' else None,
                                           'base': new if side == 'new' else None}, 'differed': differed}
        tried.append(f"the {side} side's draws: pinned, the other side still draws otherwise ({'; '.join(left[:4])})")
    raise SystemExit("teacher_check: the two sides would not start alike, and a comparison of unlike starts reads "
                     "the draws as play (2.0.6.0's darknut: 835 frames against 488 at 3x5b W for the same play).\n"
                     "The reset draws that differ in the rooms asked for:\n  " + '\n  '.join(differed)
                     + "\nTried:\n  " + '\n  '.join(tried)
                     + "\nNarrow --rooms/--families to where they draw alike, or judge these rooms from the same "
                       "arrivals instead (`python -m triforce.lab.teacher play`: no reset draw on either side).")


# ------------------------------------------------------------------------------------------------ the record

def stalls(codes: Iterable[int]) -> list:
    """Each decision of a visit (joint action codes, 255 past the byte) as 'wait', 'reversal' (a MOVE opposite to the
    previous decision's MOVE) or None."""
    out, last_move = [], None
    for code in codes:
        kind, direction = code // 32, (code // 4) % 8
        if code == 255:
            kind = direction = -1
        reversal = kind == MOVE and last_move is not None and OPPOSITE.get(last_move) == direction
        out.append('wait' if kind == WAIT else 'reversal' if reversal else None)
        last_move = direction if kind == MOVE else None
    return out


def decode(actions_hex: str) -> tuple[int, int, int]:
    """(decisions, WAITs, MOVE reversals) of a visit's ``decisions.actions`` (one joint action a byte)."""
    found = stalls(bytes.fromhex(actions_hex or ''))
    return len(found), found.count('wait'), found.count('reversal')


def wait_frames(actions_hex: str) -> int:
    """The frames a visit's WAIT decisions take, each at its length (``WAIT_FRAMES``; the replay gives the frames
    they really took, ``event_waits``).  WAIT is counted in frames, not decisions (Waiting, Dec 21: a one-frame wait
    for a Leever to surface or a Wizzrobe to step into line read like idling when every WAIT counted alike)."""
    return sum(WAIT_FRAMES[code % 4] for code in bytes.fromhex(actions_hex or '')
               if code != 255 and code // 32 == WAIT)


def _drop_counts(record: dict, visit: dict) -> tuple[dict, dict]:
    """(dropped, taken) by ``DROP_KINDS`` in a visit: bombs by the bomb counters, hearts by the episode's heart
    tracker (one visit an episode), rupees and fairies by the visit's drops and pickups (taken no more than
    dropped)."""
    drops, picks = visit.get('drops') or {}, visit.get('pickups') or {}
    hearts = record.get('hearts') or {}
    dropped = {'bombs': int(visit.get('bomb_dropped', 0)), 'hearts': int(hearts.get('dropped', 0)),
               'rupees': int(drops.get('rupee', 0)) + int(drops.get('blue_rupee', 0)),
               'fairies': int(drops.get('fairy', 0))}
    taken = {'bombs': int(visit.get('bomb_drop_taken', 0)), 'hearts': int(hearts.get('taken', 0)),
             'rupees': int(picks.get('rupee', 0)) + int(picks.get('blue_rupee', 0)),
             'fairies': int(picks.get('fairy', 0))}
    return dropped, {kind: min(taken[kind], dropped[kind]) for kind in DROP_KINDS}


def visit_row(record: dict, family: str, hearts: str) -> Optional[dict]:
    """One episode's row: its start room's first visit (None when the episode has no visit of it)."""
    level, room = int(record['room'][0]), int(record['room'][1])
    visit = next((v for v in record.get('visits') or () if v['level'] == level and v['room'] == room
                  and not v.get('in_cave')), None)
    if visit is None:
        return None
    decisions, waits, reversals = decode((visit.get('decisions') or {}).get('actions') or '')
    dropped, taken = _drop_counts(record, visit)
    return {'family': family, 'hearts': hearts, 'state': record['start_state'], 'level': level, 'room': room,
            'entry': (record.get('entry') or '?').upper(), 'seed': int(record['seed']), 'ending': record['ending'],
            'success': bool(record['success']), 'frames': int(visit['frames']), 'hits': int(visit['hits']),
            'lost': round(float(visit['health_lost']), 3), 'decisions': decisions, 'waits': waits,
            'wait_frames': wait_frames((visit.get('decisions') or {}).get('actions') or ''),
            'reversals': reversals, 'bombs': int(visit.get('bomb_placed', 0)),
            'tenth': int(visit.get('bomb_tenth_tries', 0)), 'cheated': int(visit.get('cheated_bombs', 0)),
            'dropped': dropped, 'taken': taken, 'nothing': None, 'parried': None, 'judged': None, 'spoiled': None,
            'swing': None, 'exempt': None, 'replay': None}


def rows_of(path: Path, family: str, hearts: str) -> tuple[list, dict]:
    """(the rows, the evaluation's facts) of one evaluation output."""
    result = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = [row for row in (visit_row(r, family, hearts) for r in result['records']) if row is not None]
    facts = {key: result.get(key) for key in ('checkpoint', 'checkpoint_sha1', 'act', 'seed', 'episodes_per_state',
                                              'version', 'code', 'data')}
    return rows, facts


# The bombs' RAM (DarknutBombs' rule, ~/zelda/research/darknut_bombs.py, read again here): asm:ObjDir etc.
LEVEL, MODE, ROOM, DOORCMD = 0x10, 0x12, 0xEB, 0x54
OX, OY, ODIR, OSTATE = 0x70, 0x84, 0x98, 0xAC
OTYPE, OMETA, OHP, OINV = 0x34F, 0x405, 0x485, 0x4F0
MONSTER_SLOTS = range(1, 0x0C)
BOMB_SLOTS = (0x10, 0x11)
DARKNUTS = (0x0B, 0x0C)
BLAST_REACH = 0x18          # the blast's half box (sword-bomb-arrow-collision.c)


def _near(bx: int, by: int, mx: int, my: int) -> bool:
    """A bomb's blast reaches a monster: both axes under ``BLAST_REACH`` (8-bit distances, the game's)."""
    dx = (bx - mx) & 0xFF
    dy = (by - my) & 0xFF
    return min(dx, 256 - dx) < BLAST_REACH and min(dy, 256 - dy) < BLAST_REACH


def _live(ram: bytes) -> dict:
    return {i: (ram[OTYPE + i], ram[OX + i], ram[OY + i], ram[OHP + i], ram[OINV + i]) for i in MONSTER_SLOTS
            if ram[OTYPE + i] and ram[OMETA + i] == 0}


def scan_bombs(path: str, level: int, room: int) -> dict:
    """Each bomb Link lays in ``level``/``room`` in an evaluation replay, by its blast: {'bombs', 'nothing' (hurt no
    monster and opened no wall), 'parried' (a Darknut parried it: ``ObjDir[bomb] | ObjDir[darknut]`` vertical or
    horizontal, asm:Damage_HandleWeaponHit@CheckDarknut; it flashes, its HP stays)}.  A blast's hit: a monster in
    reach, not flashing the frame before, that dies, loses HP or starts flashing."""
    from .. import _native  # pylint: disable=import-outside-toplevel
    player = _native.ReplayPlayer(Path(path).read_bytes())
    prev = None
    live, bombs = {}, []
    while player.step(1, False):
        ram = player.ram()[:0x700].tobytes()
        if ram[LEVEL] != level or ram[ROOM] != room or ram[MODE] != 5:
            prev = None
            continue
        if prev is not None:
            before = _live(prev)
            for slot in BOMB_SLOTS:
                state, was = ram[OSTATE + slot], prev[OSTATE + slot]
                if state in (0x11, 0x12) and was not in (0x11, 0x12):
                    live[slot] = {'x': ram[OX + slot], 'y': ram[OY + slot], 'dir': ram[ODIR + slot], 'hurt': False,
                                  'parried': False}
                    bombs.append(live[slot])
            for slot, bomb in list(live.items()):
                state, was = ram[OSTATE + slot], prev[OSTATE + slot]
                if state == 0x13:
                    for i, (kind, px, py, hp, inv) in before.items():
                        if inv or ram[OTYPE + i] != kind:
                            continue
                        died = 0x10 <= ram[OMETA + i] <= 0x14
                        hurt = died or ram[OHP + i] < hp
                        if not (hurt or ram[OINV + i]):
                            continue
                        if not (_near(bomb['x'], bomb['y'], px, py) or
                                _near(bomb['x'], bomb['y'], ram[OX + i], ram[OY + i])):
                            continue
                        if hurt or kind not in DARKNUTS:
                            bomb['hurt'] = True
                        elif (bomb['dir'] | ram[ODIR + i]) in (0x03, 0x0C):
                            bomb['parried'] = True
                if was == 0x13 and state == 0x14:
                    bomb['hurt'] |= ram[DOORCMD] == 6 and prev[DOORCMD] != 6
                    del live[slot]
                elif state not in (0x12, 0x13):
                    del live[slot]
        prev = ram
    return {'bombs': len(bombs), 'nothing': sum(not b['hurt'] for b in bombs),
            'parried': sum(b['parried'] for b in bombs)}


# Waiting on an event Link set going (the owner, Dec 15: "If we are stalling but during that stall (or a few frames
# after) a tree disappears, a wall is broken open with a bomb (both in the overworld or dungeon), or specifically the
# ox42 pond drains, then don't count that stall"; and of a kill's drop: "That's not a stall, especially if the drop is
# bombs it's well worth it [...] waiting on a drop is fine").  The RAM (zelda-asm mechanics.md "Bomb walls" and "Push
# blocks and room secrets", flute-secret-pond.c, object-update-table.c, drop-items.c):
WORLD_FLAGS, SECRET_FOUND = 0x67F, 0x80     # asm:WorldFlags (the overworld's byte a room), its "secret found" bit
TILE_OBJ = 0x0B                             # the overworld tile object's slot ...
ROCK_WALL, TREE = 0x63, 0x64                # ... a rock wall (asm:RockWall_Update) or tree (asm:Tree_Update)
BLAST, FIRE_STANDING = 0x13, 0x22           # zelda-asm c/objects.h BombState_Blast, FireState_Standing (slots BOMB_SLOTS)
COLOR_CYCLE, POND_DONE = 0x51A, 0x0C        # asm:SecretColorCycle: 1 the recorder played, $C the pond's stairs
DOOR_DIR, OPENED_DOORS = 0x55, 0xEE         # asm:TriggeredDoorDir, asm:CurOpenedDoors
DYING, DROPPED_ITEM = range(0x10, 0x14), 0x60   # c/objects.h Metastate_Dying ($10-$13, the death sparkle), DroppedItem
CAVE_MODES = (0x09, 0x0B)                   # a cellar, a cave: another visit (``in_cave``)
EVENT_AFTER = 8                             # frames after an event a stall still waits on it (docs/lab.md)


def event_waits(path: str, level: int, room: int) -> dict:
    """The stalls of an evaluation replay's first visit of ``level``/``room`` that wait on an event Link set going:
    {'decisions' (the visit's, to check against the record's), 'waits' and 'reversals' (exempt), 'events' (each
    {'kind', 'from', 'frame'}, frames from the visit's first)}.  An event runs **from** the frame its bomb or fire
    entered its slot (ObjState nonzero), the recorder started the pond (SecretColorCycle 0 -> 1, asm:FluteSecret_Init)
    or the monster was killed (its ObjMetastate entered the death sparkle, $10) **to** the frame it came, in mode 5:

    - ``burn``, ``bomb-wall`` (overworld): the room's WorldFlags bit $80 set (asm:Secret_RevealAndFlagTileObj: the
      secret tile changes, the tile object goes) with a tree or rock wall in slot $0B the frame before and the fire
      standing or bomb blasting in slot $10 or $11;
    - ``pond``: the same bit set as SecretColorCycle reaches $C (asm:FluteSecret_RevealPondStairs: the drained pond's
      stairs);
    - ``bomb-wall`` (dungeon): TriggeredDoorCmd set on the frame a bomb's blast ends (state $13 -> $14,
      asm:Bomb_TryOpenWall), the wall opening when TriggeredDoorDir's bit enters CurOpenedDoors (8 frames later);
    - ``drop``: a slot dying the frame before holds a DroppedItem ($60) (asm:Obj_EndMetastate turns every death into
      one; asm:Drop_SetUpItem destroys it the same frame, ObjType 0, when the kill drops nothing: no event).

    A WAIT or reversal decision made from an event's start to ``EVENT_AFTER`` frames after it came is exempt."""
    from .. import _native  # pylint: disable=import-outside-toplevel
    data = Path(path).read_bytes()
    found = _native.Replay(data).decisions()
    decisions = [(int(frame), min(255, kind * 32 + direction * 4 + duration))
                 for frame, (kind, direction, duration) in zip(found['frame'], found['action'].tolist())]
    player = _native.ReplayPlayer(data)
    first = last = prev = flute = opening = None
    since = dict.fromkeys(BOMB_SLOTS)
    killed = dict.fromkeys(MONSTER_SLOTS)
    events = []
    while player.step(1, False):
        frame = player.frame - 1
        ram = player.ram()[:0x800].tobytes()
        if ram[LEVEL] != level or ram[ROOM] != room or ram[MODE] in CAVE_MODES:
            if first is not None:
                break
            continue
        first = frame if first is None else first
        last = frame
        for slot in BOMB_SLOTS:
            since[slot] = None if not ram[OSTATE + slot] else frame if since[slot] is None else since[slot]
        if ram[COLOR_CYCLE] == 1 and (prev is None or not prev[COLOR_CYCLE]):
            flute = frame
        if prev is not None and ram[MODE] == 5:
            event = None
            if level == 0 and ram[WORLD_FLAGS + room] & SECRET_FOUND and not prev[WORLD_FLAGS + room] & SECRET_FOUND:
                tile_obj = prev[OTYPE + TILE_OBJ]
                if prev[COLOR_CYCLE] < POND_DONE <= ram[COLOR_CYCLE] and flute is not None:
                    event = ('pond', flute)
                elif tile_obj in (ROCK_WALL, TREE):
                    state = BLAST if tile_obj == ROCK_WALL else FIRE_STANDING
                    slot = next((s for s in BOMB_SLOTS if state in (prev[OSTATE + s], ram[OSTATE + s])), None)
                    if slot is not None and since[slot] is not None:
                        event = ('bomb-wall' if tile_obj == ROCK_WALL else 'burn', since[slot])
            elif level != 0:
                if ram[DOORCMD] and not prev[DOORCMD]:
                    slot = next((s for s in BOMB_SLOTS if prev[OSTATE + s] == BLAST and ram[OSTATE + s] != BLAST),
                                None)
                    if slot is not None:
                        opening = (since[slot], ram[DOOR_DIR])
                if opening and ram[OPENED_DOORS] & opening[1] and not prev[OPENED_DOORS] & opening[1]:
                    event, opening = ('bomb-wall', opening[0]), None
            if event is not None:
                events.append({'kind': event[0], 'from': event[1], 'frame': frame})
            for slot in MONSTER_SLOTS:
                if (prev[OMETA + slot] in DYING and killed[slot] is not None and ram[OTYPE + slot] == DROPPED_ITEM
                        and ram[OMETA + slot] not in DYING):
                    events.append({'kind': 'drop', 'from': killed[slot], 'frame': frame})
        for slot in MONSTER_SLOTS:
            killed[slot] = (killed[slot] if killed[slot] is not None else frame) if ram[OMETA + slot] in DYING else None
        prev = ram
    # a decision at input frame F was made on the machine after frame F - 1, the frames counted here
    visit = [(frame, code) for frame, code in decisions if first is not None and first <= frame - 1 <= last]
    marks = stalls(code for _, code in visit)
    waits_on = [any(e['from'] <= frame <= e['frame'] + EVENT_AFTER for e in events) for frame, _ in visit]
    exempt = [mark for mark, waiting in zip(marks, waits_on) if mark and waiting]
    # a decision lasts to the next one's frame, the visit's last to the visit's last frame
    spans = [(visit[i + 1][0] if i + 1 < len(visit) else last + 1) - frame for i, (frame, _) in enumerate(visit)]
    return {'decisions': len(visit), 'waits': exempt.count('wait'), 'reversals': exempt.count('reversal'),
            'wait_frames': sum(span for mark, span in zip(marks, spans) if mark == 'wait'),
            'wait_frames_exempt': sum(span for mark, span, waiting in zip(marks, spans, waits_on)
                                      if mark == 'wait' and waiting),
            'events': [{key: e[key] - first if key != 'kind' else e[key] for key in e} for e in events]}


def exempt_stalls(row: dict, found: dict) -> bool:
    """Takes a row's stalls that waited on an event (``event_waits``) out of its counts, in place of an earlier scan's,
    and puts the WAIT frames the replay counted, less those waiting on an event, in place of the decisions' lengths;
    False (the row as it was) when the replay's visit is not the record's (another count of decisions)."""
    if found['decisions'] != row['decisions']:
        return False
    earlier = row.get('exempt') or {}
    row['waits'] += earlier.get('waits', 0) - found['waits']
    row['reversals'] += earlier.get('reversals', 0) - found['reversals']
    if 'wait_frames' in found:
        row['wait_frames'] = found['wait_frames'] - found['wait_frames_exempt']
    row['exempt'] = found
    return True


# Spoiled bombs (SpoiledBombs, Dec 12: ~/zelda/research/spoiled-bombs/report.md; Bombs68's `judge_bombs` and
# `classify`, bombs68_analyze.py and tables.py, read again here for one evaluation visit): each BOMB decision's
# look-ahead is re-run as change.rs `predict` does it (from the machine at the step's end: no input, hearts $FF, the
# other weapon slots cleared, until the bomb's slot is free) and each hit the blast was predicted to make is judged on
# the real frames.  A bomb is **spoiled** when a predicted hit was lost to the sword: the monster flashing on every
# blast frame it was in the box, killed first by another weapon, or out of reach after a sword or shot hit shoved it.
NOT_MONSTERS = {0x19, 0x29, 0x2E, 0x2F, 0x35, 0x36, 0x37}
SWORD_DAMAGE = {0: 0, 1: 1, 2: 2, 3: 4}
SWINGS = ('SWORD', 'BEAMS')
LOOK_AHEAD_FRAMES = 400


def _row(ram) -> dict:
    ram = bytes(ram[:0x700])
    return {'type': ram[0x34F:0x35B], 'hp': [h >> 4 for h in ram[0x485:0x491]], 'meta': ram[0x405:0x411],
            'inv': ram[0x4F0:0x4FC], 'attr': ram[0x4BF:0x4CB], 'x': ram[0x70:0x83], 'y': ram[0x84:0x97],
            'st': ram[0xAC:0xBF], 'sword': ram[0x657], 'level': ram[0x10], 'room': ram[0xEB]}


def _monster(kind: int) -> bool:
    return 1 <= kind <= 0x48 and kind not in NOT_MONSTERS


def _dying(r: dict, s: int) -> bool:
    return 0x10 <= r['meta'][s] <= 0x13


def _drops(a: dict, b: dict) -> list:
    """(slot, damage, killed) between consecutive frames, as change.rs observe_damage reads them."""
    out = []
    for s in range(1, 12):
        if not _monster(a['type'][s]) or _dying(a, s):
            continue
        if b['type'][s] != a['type'][s]:
            out.append((s, max(a['hp'][s], 1), True))
        elif a['hp'][s] > b['hp'][s]:
            out.append((s, a['hp'][s] - b['hp'][s], _dying(b, s)))
        elif _dying(b, s):
            out.append((s, max(a['hp'][s], 1), True))
    return out


def _overlaps(r: dict, bomb: int, s: int) -> bool:
    """asm:Bomb_CheckBombOrFireVsMonster: bomb state $13 and both middles under $18 apart on each axis."""
    if r['st'][bomb] != 0x13:
        return False
    mx, my = r['x'][s] + (4 if r['attr'][s] & 0x40 else 8), r['y'][s] + 8
    return abs(r['x'][bomb] + 8 - mx) < BLAST_REACH and abs(r['y'][bomb] + 8 - my) < BLAST_REACH


def _by(a: dict, b: dict, s: int, damage: int, killed: bool) -> str:
    """Which of Link's weapons made slot s's drop on the frame a -> b (Bombs68's `attribute`)."""
    who = []
    if any(_overlaps(a, bomb, s) or _overlaps(b, bomb, s) for bomb in BOMB_SLOTS):
        who.append('bomb')
    if a['st'][0x0D] == 2 or b['st'][0x0D] == 2:
        who.append('sword')
    if (a['st'][0x0E] and not a['st'][0x0E] & 1) or (b['st'][0x0E] and not b['st'][0x0E] & 1):
        who.append('shot')
    if not who:
        return 'other'
    if 'bomb' in who and len(who) > 1 and not killed:
        sword = SWORD_DAMAGE.get(a['sword'], 1)
        if damage == sword and 'sword' in who:
            return 'sword'
        if damage >= 4:
            return 'bomb'
    return '+'.join(who)


def _predict(native, game, state: bytes, slot: int) -> list:
    """change.rs `predict` for the bomb in ``slot``: the slots its blast was seen to hurt (Bombs68's `look_ahead`)."""
    game.restore(native.Snapshot.from_state_file(state))
    for address in (0xBA, 0xBB, 0xBC, 0xBD, 0xBE):
        if address != (0xBC if slot == 0x10 else 0xBD):
            game.write(address, 0)
    prev = start = _row(game.ram())
    if not any(_monster(start['type'][s]) and not _dying(start, s) for s in range(1, 12)):
        return []
    hit = set()
    for _ in range(LOOK_AHEAD_FRAMES):
        if prev['st'][slot] not in (0x12, 0x13, 0x14) or (prev['level'], prev['room']) != (start['level'],
                                                                                            start['room']):
            break
        game.write(0x66F, 0xFF)
        game.press(0, 1)
        cur = _row(game.ram())
        hit |= {s for s, _, _ in _drops(prev, cur) if _overlaps(prev, slot, s) or _overlaps(cur, slot, s)}
        prev = cur
    return sorted(hit)


def bomb_fates(path: str) -> dict:
    """An evaluation replay's bombs (its start room, the episode's one visit) by SpoiledBombs' judgement: {'judged'
    (BOMB decisions that laid a bomb), 'spoiled', 'flash' (spoiled by the flash alone, the report's headline column),
    'swing' (a SWORD or BEAMS decision between the bomb's placement and its blast)}."""
    from .. import _native  # pylint: disable=import-outside-toplevel
    data = Path(path).read_bytes()
    replay = _native.Replay(data)
    decisions = replay.decisions() if callable(replay.decisions) else replay.decisions
    frames = [int(f) for f in decisions['frame']]
    labels = [c['chosen'][0] for c in replay.choices(1)]
    events = replay.events() if callable(replay.events) else replay.events
    left = next((e['frame'] for e in events if e['type'] == 'room'), None)
    last = min(left, replay.frames) if left is not None else replay.frames
    steps = [(f, frames[i + 1] if i + 1 < len(frames) else last, label)
             for i, (f, label) in enumerate(zip(frames, labels)) if f < last]
    out = {'judged': 0, 'spoiled': 0, 'flash': 0, 'swing': 0}
    need = sorted({end for _, end, label in steps if label.startswith('BOMB') and end < last})
    if not steps or not need:
        return out
    states = {frame: found[0] for frame, found in _native.replay_cut_states(data, need).items()}
    f0 = steps[0][0]
    player = _native.ReplayPlayer(data)
    player.seek(f0)
    trace = [_row(player.ram())]
    for _ in range(f0, last):
        player.step(1, False)
        trace.append(_row(player.ram()))
    row = lambda f: trace[min(f, last) - f0]     # noqa: E731
    game = _native.Game(look_ahead=False)
    for index, (frame, end, label) in enumerate(steps):
        if not label.startswith('BOMB') or end not in states:
            continue
        a, b = row(frame), row(end)
        placed = [s for s in BOMB_SLOTS if a['st'][s] not in (0x11, 0x12) and b['st'][s] in (0x11, 0x12)]
        if not placed:
            continue
        slot, blast, blast_end, freed = placed[0], None, None, None
        for f in range(end, last + 1):
            state = row(f)['st'][slot]
            if blast is None and state == 0x13:
                blast = f
            if blast is not None and blast_end is None and state == 0x14:
                blast_end = f
            if (blast is not None and state not in (0x13, 0x14)) or (blast is None and state not in (0x11, 0x12)):
                freed = f
                break
        stop = freed or last
        real = [(f, s, killed, _by(row(f - 1), row(f), s, damage, killed))
                for f in range(frame + 1, stop + 1) for s, damage, killed in _drops(row(f - 1), row(f))]
        spoiled = flash = False
        for s in _predict(_native, game, states[end], slot):
            if any(h[1] == s and 'bomb' in h[3] and h[0] > end for h in real):
                continue                                            # landed
            window = blast_end or stop
            kind = row(end)['type'][s]
            dead = [h for h in real if h[1] == s and h[2] and h[0] > end]
            overlap = ([f for f in range(blast, window + 1) if _overlaps(row(f), slot, s) and row(f)['type'][s] == kind]
                       if blast else [])
            if dead and dead[0][0] <= window and (blast is None or dead[0][0] < blast or not overlap):
                spoiled |= 'bomb' not in dead[0][3]                 # killed first by the sword or a shot
            elif overlap and all(row(f)['inv'][s] for f in overlap):
                spoiled = flash = True                              # the sword's flash
            elif not overlap:
                spoiled |= any(h[1] == s and h[0] > end and ('sword' in h[3] or 'shot' in h[3]) and h[0] <= window
                               for h in real)                       # shoved out of reach
        fuse_end = blast or freed or last
        out['judged'] += 1
        out['spoiled'] += spoiled
        out['flash'] += flash
        out['swing'] += any(label2.split()[0] in SWINGS and end <= f < fuse_end for f, _, label2 in steps[index + 1:])
    return out


def _scan_task(args):
    path, level, room, bombs, waits = args
    try:
        found = {}
        if bombs:
            found.update(scan_bombs(path, level, room), **{f'fate_{k}': v for k, v in bomb_fates(path).items()})
        if waits:
            found['exempt'] = event_waits(path, level, room)
        return found
    except Exception as error:      # pylint: disable=broad-except  # a broken replay is reported, not fatal
        return {'error': repr(error)}


def replay_of(replays: Path, seed: int) -> Optional[Path]:
    """An evaluation replay by its episode's seed (``evaluate --replays``: ``<seed>-<ending>.tfreplay``)."""
    found = sorted(replays.glob(f'{seed:08d}-*.tfreplay')) if replays.is_dir() else []
    return found[0] if found else None


def _scan(todo: list, procs: int) -> int:
    """Runs ``_scan_task`` on each (row, path, bombs, waits) and puts what it finds in the row; returns the failures."""
    if not todo:
        return 0
    import multiprocessing  # pylint: disable=import-outside-toplevel
    failed = 0
    with multiprocessing.Pool(max(1, min(procs, len(todo)))) as pool:
        tasks = [(path, row['level'], row['room'], bombs, waits) for row, path, bombs, waits in todo]
        for (row, *_), found in zip(todo, pool.imap(_scan_task, tasks)):
            if 'error' in found:
                failed += 1
                continue
            if 'bombs' in found:
                row['bombs'], row['nothing'], row['parried'] = found['bombs'], found['nothing'], found['parried']
                row['judged'], row['spoiled'] = found['fate_judged'], found['fate_spoiled']
                row['swing'] = found['fate_swing']
            if 'exempt' in found and not exempt_stalls(row, found['exempt']):
                failed += 1
    return failed


def attach_replays(rows: list, replays: Path, procs: int = 12) -> int:
    """Each row's replay (relative to the side's folder) and, from the RAM (a pool of ``procs``): for every visit of
    a start state where any visit laid a bomb, its bombs: ``bombs`` becomes the bombs the RAM saw laid (the engine's
    ``bomb_placed`` can miss one: 1 for 2 in gen3-darknut/s2's 5x05 seed 2005), ``nothing`` and ``parried`` theirs;
    for every visit with a WAIT or reversal, the stalls that waited on an event (``event_waits``, ``exempt``).
    Returns the scans that failed (their rows keep ``nothing`` and ``parried`` None: not judged, and every stall)."""
    bombing = {row['state'] for row in rows if row['bombs']}
    todo = []
    for row in rows:
        path = replay_of(replays, row['seed'])
        if path is None:
            continue
        row['replay'] = str(path.relative_to(replays.parent.parent))
        bombs, waits = row['state'] in bombing, bool(row['waits'] or row['reversals'])
        if not bombs:
            row['nothing'] = row['parried'] = row['judged'] = row['spoiled'] = row['swing'] = 0
        if bombs or waits:
            todo.append((row, str(path), bombs, waits))
    return _scan(todo, procs)


def rescan_stalls(rows: list, side_dir: Path, procs: int = 12) -> tuple[int, int]:
    """``--judge``: the stalls waiting on an event of the rows not yet scanned for every kind (a record from before
    the exemption, Dec 15, before the drops, or before WAIT was counted in frames, Dec 22) whose replays are kept
    under ``side_dir``.  A row of such a record that never waited gets its WAIT frames, none.  Returns (rows scanned,
    failed)."""
    def stalled(row: dict) -> bool:             # the record's stalls before any exemption
        earlier = row.get('exempt') or {}
        return row['waits'] + row['reversals'] + earlier.get('waits', 0) + earlier.get('reversals', 0) > 0
    for row in rows:
        if row.get('wait_frames') is None and row['waits'] + (row.get('exempt') or {}).get('waits', 0) == 0:
            row['wait_frames'] = 0
    todo = [(row, str(side_dir / row['replay']), False, True) for row in rows
            if ('events' not in (row.get('exempt') or {}) or row.get('wait_frames') is None) and stalled(row)
            and row.get('replay') and (side_dir / row['replay']).is_file()]
    return len(todo), _scan(todo, procs)


def make_record(teacher: dict, facts: dict, hearts: dict, states: dict, rows: list, notes: list,
                draws: Optional[dict] = None, drew: Optional[dict] = None) -> dict:
    """A side's record.  ``draws``: {key: the reset draws its code resolved for the overlay it played} (what the
    next check's ``--base-records`` compares its own with); ``drew``: how the two sides' starts were made alike
    (``settle_draws``' 'drew' and 'differed')."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    return {'schema': SCHEMA, 'kind': RECORD_KIND, 'teacher': teacher['name'], 'checkpoint': teacher['checkpoint'],
            'checkpoint_sha1': facts.get('checkpoint_sha1'), 'version': facts.get('version'),
            'code': facts.get('code'), 'act': facts.get('act'), 'seed': facts.get('seed'),
            'episodes_per_state': facts.get('episodes_per_state'), 'hearts': hearts, 'states': states,
            'draws': draws, 'drew': drew,
            'notes': notes, 'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'rows': rows}


def load_records(text: str) -> list[dict]:
    """``--base-records``: a record file (one candidate), or a store run's filed records merged by their settings
    (``merge_records``); ``choose_base`` picks the one the check compares against once the states are chosen."""
    path = Path(text)
    if path.is_file():
        return [json.loads(path.read_text(encoding='utf-8'))]
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    if not paths.store_exists():
        raise SystemExit(f"{text}: no such record file (and no store)")
    head, iteration = store.split_checkpoint(text)
    run = f"{head}-it{iteration:06d}" if isinstance(iteration, int) else head
    filed = store.outputs(run=run, kind=RECORD_KIND)
    if not filed:
        raise SystemExit(f"{text}: no record file, and the store holds no {RECORD_KIND} record of {run}")
    return merge_records([json.loads((store.root() / row['path']).read_text(encoding='utf-8')) for row in filed], run)


def _settings(record: dict) -> tuple:
    return record['seed'], record['episodes_per_state'], record['act']


def merge_records(records: list, run: str) -> list[dict]:
    """A run's filed records (oldest first) merged by their settings (seed, episodes a state, act: NEW plays one of
    them, so rows of two are never compared in one check), each the latest row set of every family, state and hearts
    level filed at those settings; the settings whose latest record was filed last come last.  (Backlog 4894b557: a
    single merge at the latest record's settings let a newer record of other settings, gen4-walkers/s1's 4x12 at 200
    episodes, hide every older one.)"""
    groups: dict = {}       # settings -> their records, oldest first; re-inserted so the last filed settings come last
    for record in records:
        key = _settings(record)
        groups[key] = groups.pop(key, []) + [record]
    merged = []
    for same in groups.values():
        rows, states, hearts, draws = {}, defaultdict(set), {}, {}
        for record in same:                     # oldest first: a later record's row set replaces an earlier one's
            hearts.update(record['hearts'])
            for key, names in record['states'].items():
                states[key].update(names)
                if (record.get('draws') or {}).get(key) is not None:
                    draws[key] = record['draws'][key]
                else:
                    draws.pop(key, None)        # the latest rows of this key say nothing of their draws
            found = defaultdict(list)
            for row in record['rows']:
                found[(row['family'], row['state'], row['hearts'])].append(row)
            rows.update(found)
        merged.append(dict(same[-1], hearts=hearts, states={k: sorted(v) for k, v in states.items()},
                           rows=[row for found in rows.values() for row in found], draws=draws or None,
                           notes=[f"merged from {len(same)} filed record(s) of {run}"]))
    return merged


def choose_base(candidates: list, chosen: dict, source: str) -> dict:
    """The base record for the states ``chosen`` ({key: states}): of ``load_records``' candidates (one a settings),
    the latest filed that holds every one of them.  None does: ``SystemExit``, naming what each holds.  Refusing,
    not mixing settings or comparing fewer rooms than asked: a check that silently drops rooms reads as a PASS on
    them, and a NEW played at one record's seed and episodes is no comparison for another's rows."""
    wanted = {(key, state) for key, states in chosen.items() for state in states}
    for record in reversed(candidates):
        if wanted <= {(key, state) for key, states in record['states'].items() for state in states}:
            return record
    lines = []
    for record in candidates:
        held = {(key, state) for key, states in record['states'].items() for state in states}
        missing = sorted(wanted - held)
        seed, episodes, act = _settings(record)
        shown = ', '.join(f"{key.split('@')[0]} {state}" for key, state in missing[:6])
        lines.append(f"seed {seed}, {episodes} episodes, {act}: lacks {len(missing)} of {len(wanted)} ({shown}"
                     + (', ...' if len(missing) > 6 else '') + ')')
    raise SystemExit(f"--base-records {source}: no filed record set holds every start state asked for; narrow "
                     f"--rooms/--families to one set's states, or play the base (--base):\n  " + '\n  '.join(lines))


# ------------------------------------------------------------------------------------------------ the judge

def _mean_se(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    mean = float(values.mean()) if n else math.nan
    return mean, (float(values.std(ddof=1)) / math.sqrt(n) if n > 1 else math.inf)


def _ratio_se(top: np.ndarray, bottom: np.ndarray) -> tuple[float, float]:
    """sum(top) / sum(bottom) and its standard error (the ratio estimator)."""
    n, total = len(top), float(bottom.sum())
    if n < 2 or total <= 0:
        return math.nan, math.inf
    ratio = float(top.sum()) / total
    resid = top - ratio * bottom
    return ratio, math.sqrt(float((resid ** 2).sum()) / (n * (n - 1))) / (total / n)


def _quantile_se(values: np.ndarray, q: float, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) < 2:
        return math.nan, math.inf
    picks = rng.integers(0, len(values), size=(BOOTSTRAP, len(values)))
    boot = np.quantile(values[picks], q, axis=1)
    return float(np.quantile(values, q)), float(boot.std(ddof=1))


def metric_values(rows: list) -> dict:
    """The arrays a side's metrics are made of."""
    get = lambda name: np.array([r[name] for r in rows], dtype=float)  # noqa: E731
    out = {name: get(name) for name in ('frames', 'hits', 'lost', 'decisions', 'waits', 'reversals', 'bombs',
                                        'tenth', 'cheated')}
    # WAIT frames: None when a row has none on record (a record from before Dec 22 whose replays are gone)
    out['wait_frames'] = (np.array([r['wait_frames'] for r in rows], dtype=float)
                          if all(r.get('wait_frames') is not None for r in rows) else None)
    out['wins'] = np.array([r['success'] for r in rows], dtype=float)
    out['endings'] = [r['ending'] for r in rows]
    scanned = [r for r in rows if r['nothing'] is not None]
    out['scanned'] = len(scanned)
    out['nothing'] = np.array([r['nothing'] for r in scanned], dtype=float)
    out['parried'] = np.array([r['parried'] for r in scanned], dtype=float)
    for name in ('judged', 'spoiled', 'swing'):
        out[name] = np.array([r.get(name) or 0 for r in scanned], dtype=float)
    for kind in DROP_KINDS:
        out[f'dropped:{kind}'] = np.array([r['dropped'][kind] for r in rows], dtype=float)
        out[f'taken:{kind}'] = np.array([r['taken'][kind] for r in rows], dtype=float)
    return out


def _judge_one(rule: Optional[tuple], new: float, base: float, se: float) -> tuple[Optional[float], bool]:
    """(z, flagged) of one metric by its rule."""
    if any(map(math.isnan, (new, base))):
        return None, False
    diff = new - base
    z = diff / se if se > 0 and math.isfinite(se) else (math.copysign(math.inf, diff) if diff else 0.0)
    if rule is None:
        return z, False
    direction, floor, ratio = rule
    worse = diff * direction
    if worse < floor or z * direction < Z:
        return z, False
    if ratio is not None:
        if direction > 0 and base > 0 and new / base < ratio:
            return z, False
        if direction < 0 and new > 0 and base / new < ratio:
            return z, False
    return z, True


def compare(new_rows: list, base_rows: list, seed: int = 0) -> list:
    """Each metric of one room entry and hearts level: {'name', 'label', 'new', 'base', 'se', 'z', 'flag', 'rule',
    'n'} (``n``: the visits, scanned visits or drops it was taken over, new and base)."""
    rng = np.random.default_rng(seed)
    a, b = metric_values(new_rows), metric_values(base_rows)
    out = []

    def add(name, label, new, base, se, rule, n):
        z, flagged = _judge_one(rule, new, base, se)
        out.append({'name': name, 'label': label, 'new': new, 'base': base, 'se': se, 'z': z, 'flag': flagged,
                    'rule': rule, 'n': n})

    n = (len(new_rows), len(base_rows))
    for name, q, rule in (('p50', 0.5, FRAMES_P50), ('p90', 0.9, FRAMES_P90), ('p99', 0.99, None)):
        (x, sx), (y, sy) = _quantile_se(a['frames'], q, rng), _quantile_se(b['frames'], q, rng)
        add(name, f"frames {name}", x, y, math.hypot(sx, sy), rule, n)
    for name, label, rule in (('hits', 'hits a visit', HITS), ('lost', 'hearts lost a visit', LOST),
                              ('reversals', 'reversals a visit', REVERSALS), ('decisions', 'decisions a visit', None),
                              ('bombs', 'bombs laid a visit', None), ('tenth', '10th-kill tries a visit', BOMBS_RULES),
                              ('cheated', 'cheated bombs a visit', BOMBS_RULES)):
        (x, sx), (y, sy) = _mean_se(a[name]), _mean_se(b[name])
        add(name, label, x, y, math.hypot(sx, sy), rule, n)
    # WAIT in frames, not decisions (Waiting, Dec 21: a one-frame wait for a Leever to surface or a Wizzrobe to step
    # into line read like idling when every WAIT decision counted alike).
    (x, sx), (y, sy) = _ratio_se(a['waits'], a['decisions']), _ratio_se(b['waits'], b['decisions'])
    if a['wait_frames'] is not None and b['wait_frames'] is not None:
        add('wait_decisions', 'WAIT share of the decisions', x, y, math.hypot(sx, sy), None, n)
        (x, sx), (y, sy) = _ratio_se(a['wait_frames'], a['frames']), _ratio_se(b['wait_frames'], b['frames'])
        add('wait', 'WAIT share of the frames', x, y, math.hypot(sx, sy), WAIT_SHARE, n)
    else:
        add('wait', 'WAIT share of the decisions (a side has no WAIT frames on record)', x, y, math.hypot(sx, sy),
            WAIT_SHARE, n)
    if a['scanned'] and b['scanned']:
        for name, label in (('nothing', 'bombs hurting nothing a visit'), ('parried', 'bombs parried a visit')):
            (x, sx), (y, sy) = _mean_se(a[name]), _mean_se(b[name])
            add(name, label, x, y, math.hypot(sx, sy), BOMBS_BAD, (a['scanned'], b['scanned']))
        judged = (int(a['judged'].sum()), int(b['judged'].sum()))
        if min(judged):
            (x, sx), (y, sy) = _ratio_se(a['spoiled'], a['judged']), _ratio_se(b['spoiled'], b['judged'])
            add('spoiled', 'spoiled bombs (share)', x, y, math.hypot(sx, sy),
                SPOILED if min(judged) >= MIN_BOMBS else None, judged)
            # A swing in the fuse matters where the sword spoils bombs: judged where either side spoils SPOILED_ROOM
            # of its bombs (2x0e's Dodongo, which the sword can't flash, swings through 93% of fuses and spoils none).
            spoils = max(x, y) >= SPOILED_ROOM
            (x, sx), (y, sy) = _ratio_se(a['swing'], a['judged']), _ratio_se(b['swing'], b['judged'])
            add('swing', 'bombs with a swing in the fuse (share)', x, y, math.hypot(sx, sy),
                SWING if min(judged) >= MIN_BOMBS and spoils else None, judged)
    kinds = sorted({e for e in a['endings'] + b['endings']})
    shares = [('wins', 'wins', a['wins'], b['wins'], WINS)]
    for kind in kinds:
        if kind in ('exit-correct', 'triforce-collected'):
            continue
        shares.append((f'end:{kind}', f"ending {kind}", np.array([e == kind for e in a['endings']], dtype=float),
                       np.array([e == kind for e in b['endings']], dtype=float), ENDING))
    for name, label, x, y, rule in shares:
        p = (x.sum() + y.sum()) / (len(x) + len(y))
        se = math.sqrt(p * (1 - p) * (1 / len(x) + 1 / len(y))) if len(x) and len(y) else math.inf
        add(name, label, float(x.mean()), float(y.mean()), se, rule, n)
    for kind in DROP_KINDS:
        drops = (int(a[f'dropped:{kind}'].sum()), int(b[f'dropped:{kind}'].sum()))
        if min(drops) == 0:
            continue
        (x, sx), (y, sy) = (_ratio_se(a[f'taken:{kind}'], a[f'dropped:{kind}']),
                            _ratio_se(b[f'taken:{kind}'], b[f'dropped:{kind}']))
        add(f'taken:{kind}', f"{kind} drops taken", x, y, math.hypot(sx, sy),
            TAKEN if min(drops) >= MIN_DROPS else None, drops)
    return out


def worst_rows(rows: list, name: str) -> list:
    """The ``SHOWN_WORST`` visits that show a flag of ``name`` most."""
    if name in ('p50', 'p90', 'p99'):
        score = lambda r: r['frames']                                           # noqa: E731
    elif name == 'wait':
        score = lambda r: ((r['wait_frames'] / r['frames'] if r['frames'] else 0)   # noqa: E731
                           if r.get('wait_frames') is not None
                           else (r['waits'] / r['decisions'] if r['decisions'] else 0), r['frames'])
    elif name == 'wins':
        score = lambda r: (not r['success'], r['frames'])                       # noqa: E731
    elif name.startswith('end:'):
        score = lambda r: (r['ending'] == name[4:], r['frames'])                # noqa: E731
    elif name.startswith('taken:'):
        kind = name[6:]
        score = lambda r: (r['dropped'][kind] - r['taken'][kind], r['frames'])  # noqa: E731
    else:
        score = lambda r: (r[name] or 0, r['frames'])                           # noqa: E731
    return sorted(rows, key=score, reverse=True)[:SHOWN_WORST]


def group_rows(rows: list) -> dict:
    """{(family, level, room, entry, hearts): rows}."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['family'], row['level'], row['room'], row['entry'], row['hearts'])].append(row)
    return groups


def _fmt(value, name: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '-'
    if name in ('p50', 'p90', 'p99'):
        return f"{value:,.0f}"
    if name in ('wins', 'wait') or name.startswith(('end:', 'taken:')):
        return f"{value:.2f}"
    return f"{value:.2f}"


def look_line(label: str, metrics: list, files: list, level: int, room: int) -> str:
    """What to look at for a flagged room entry."""
    said = []
    for m in metrics:
        if not m['flag']:
            continue
        change = (f"{_fmt(m['new'], m['name'])} against {_fmt(m['base'], m['name'])}" +
                  (f" (+{m['new'] / m['base'] - 1:.0%})" if m['name'] in ('p50', 'p90') and m['base'] else ''))
        said.append(f"{m['label']} {change}")
    shown = ', '.join(f"`{f}`" for f in files[:SHOWN_WORST])
    return (f"{label}: {'; '.join(said)}. Watch {shown or 'its worst visits'} "
            f"(`tf replay targets FILE --room {level}:0x{room:02x} --decisions --masks`).")


def judge(new: dict, base: dict, out: Optional[Path] = None, new_root: Optional[Path] = None) -> dict:
    """NEW's record against the base's: every room entry and hearts level judged, the rooms' and the teacher's
    verdicts; with ``out`` and ``new_root`` (NEW's side folder) the worst visits' replays are copied to
    ``out/look/``."""
    new_groups, base_groups = group_rows(new['rows']), group_rows(base['rows'])
    entries, rooms = [], defaultdict(lambda: {'verdict': 'PASS', 'entries': []})
    for key in sorted(set(new_groups) | set(base_groups), key=lambda k: (k[1], k[2], k[3], k[0], k[4])):
        family, level, room, entry, hearts = key
        a, b = new_groups.get(key, []), base_groups.get(key, [])
        label = f"{room_label(level, room)} {entry} ({family}, {hearts})"
        found = {'key': list(key), 'label': label, 'room': room_label(level, room), 'n': [len(a), len(b)],
                 'metrics': [], 'flags': [], 'worst': {}, 'look': None}
        if len(a) < MIN_VISITS or len(b) < MIN_VISITS:
            found['verdict'] = 'NOT JUDGED'
            found['why'] = f"{len(a)} new and {len(b)} base visits (at least {MIN_VISITS} a side)"
        else:
            found['metrics'] = compare(a, b, seed=zlib.crc32(repr(key).encode()))
            found['flags'] = [m['name'] for m in found['metrics'] if m['flag']]
            found['verdict'] = 'LOOK' if found['flags'] else 'PASS'
        files = []
        for name in found['flags']:
            picked = worst_rows(a, name)
            found['worst'][name] = [{'seed': r['seed'], 'frames': r['frames'], 'replay': r['replay']} for r in picked]
            for rank, row in enumerate(picked, 1):
                if out is None or new_root is None or not row['replay']:
                    continue
                source = new_root / row['replay']
                target = (out / 'look' / f"{room_label(level, room)}{entry.lower()}-{family}-{hearts}" /
                          f"{name.replace(':', '-')}-{rank}-{source.name}")
                if source.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                if target.is_file():            # copied now, or by the play's judge (--judge after the prune)
                    files.append(str(target.relative_to(out)))
        if found['flags']:
            found['look'] = look_line(label, found['metrics'], list(dict.fromkeys(files)), level, room)
        entries.append(found)
        place = rooms[room_label(level, room)]
        place['entries'].append(label)
        if found['verdict'] == 'LOOK':
            place['verdict'] = 'LOOK'
    verdict = 'LOOK' if any(r['verdict'] == 'LOOK' for r in rooms.values()) else 'PASS'
    settings = {'z': Z, 'min_visits': MIN_VISITS, 'bootstrap': BOOTSTRAP, 'min_drops': MIN_DROPS,
                'rules': {'p50': FRAMES_P50, 'p90': FRAMES_P90, 'hits': HITS, 'lost': LOST,
                          'reversals': REVERSALS, 'wait': WAIT_SHARE, 'endings': ENDING, 'wins': WINS,
                          'nothing/parried': BOMBS_BAD, 'tenth/cheated': BOMBS_RULES, 'spoiled': SPOILED,
                          'swing': SWING, 'taken': TAKEN}}
    return {'schema': SCHEMA, 'verdict': verdict, 'new': _who(new), 'base': _who(base), 'settings': settings,
            'rooms': dict(sorted(rooms.items())), 'entries': entries}


def _who(record: dict) -> dict:
    return {key: record.get(key) for key in ('teacher', 'checkpoint_sha1', 'version', 'code', 'act', 'seed',
                                             'episodes_per_state', 'hearts', 'notes', 'drew')}


def starts_line(new: dict, base: dict) -> str:
    """The card's line on the starts: whether both sides drew alike, whose draws both played, or that nothing says."""
    drew = new.get('drew')
    if not drew:
        return ("- Starts: what each side's resets drew is not on record (a check from before Dec 22). Where the two "
                "tasks drew otherwise (2.0.6.0's darknut at 3x5b W and 3x59 N: other bombs), a flag is the draws', "
                "not the play's.")
    if drew['drew'] == 'own':
        return "- Starts: the same states, seeds and hearts, and both tasks draw the resets alike in the rooms played."
    whose = "the new side's" if drew['drew'] == 'new' else "the base's"
    return (f"- Starts: the same states, seeds and hearts; the two tasks draw the resets otherwise, so **both sides "
            f"played {whose} draws** (pinned on the other's overlay and checked): "
            + '; '.join(drew['differed'][:8]) + (', ...' if len(drew['differed']) > 8 else '') + '.')


def card(check: dict) -> str:
    """The Markdown card."""
    new, base = check['new'], check['base']
    looks = [e for e in check['entries'] if e['verdict'] == 'LOOK']
    unjudged = [e for e in check['entries'] if e['verdict'] == 'NOT JUDGED']
    lines = [f"# Teacher exit check: {new['teacher']} — **{check['verdict']}**", '',
             f"- New: `{new['teacher']}` (sha1 {str(new['checkpoint_sha1'])[:12]}, code {new['code']}).",
             f"- Base: `{base['teacher']}` (sha1 {str(base['checkpoint_sha1'])[:12]}, code {base['code']}).",
             f"- Act `{new['act']}`, seed {new['seed']}, {new['episodes_per_state']} episodes a start state, hearts "
             f"{', '.join(f'{k} {v:g}' for k, v in (new['hearts'] or {}).items())}.",
             f"- Rooms: {sum(r['verdict'] == 'LOOK' for r in check['rooms'].values())} LOOK of "
             f"{len(check['rooms'])}; room entries: {len(looks)} LOOK, {len(unjudged)} not judged, of "
             f"{len(check['entries'])}.", starts_line(new, base)]
    if new.get('code') != base.get('code'):
        lines.append(f"- The sides ran different code ({new.get('code')}, {base.get('code')}): a difference in time "
                     f"may be the engine's, not the teacher's (docs/lab.md \"Judging a teacher\": play both from the "
                     f"same arrivals on one checkout where the networks load).")
    lines.append('')
    for note in (new.get('notes') or []) + (base.get('notes') or []):
        lines.append(f"- Note: {note}")
    lines += ['', '## Rooms', '', '| room | verdict | entries |', '|---|---|---|']
    for room, found in check['rooms'].items():
        lines.append(f"| {room} | {found['verdict']} | {'; '.join(found['entries'])} |")
    if looks:
        lines += ['', '## What to look at', '']
        lines += [f"- {e['look']}" for e in looks]
    for found in looks:
        lines += ['', f"### {found['label']}", '', f"{found['n'][0]} new visits, {found['n'][1]} base.", '',
                  '| metric | new | base | z | flag |', '|---|---:|---:|---:|---|']
        for m in found['metrics']:
            z = '-' if m['z'] is None else ('inf' if math.isinf(m['z']) else f"{m['z']:+.1f}")
            lines.append(f"| {m['label']} | {_fmt(m['new'], m['name'])} | {_fmt(m['base'], m['name'])} | {z} | "
                         f"{'**LOOK**' if m['flag'] else ''} |")
        for name, rows in found['worst'].items():
            lines.append('')
            lines.append(f"Worst for {name}: " + ', '.join(f"seed {r['seed']} ({r['frames']:,} frames)" for r in rows))
    if unjudged:
        lines += ['', '## Not judged', '']
        lines += [f"- {e['label']}: {e['why']}" for e in unjudged]
    lines += ['', '## Rules', '',
              f"A metric is flagged when it is worse than the base by at least {Z:g} standard errors of the "
              f"difference and by its floor (direction, absolute, ratio): "
              + '; '.join(f"{k} {v}" for k, v in check['settings']['rules'].items())
              + f"; drops judged with at least {MIN_DROPS} a side; room entries with at least {MIN_VISITS} visits "
                f"a side.", '']
    return '\n'.join(lines)


def write_check(out: Path, check: dict):
    from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
    write_json_atomic(out / 'check.json', check)
    (out / 'card.md').write_text(card(check), encoding='utf-8')


# ------------------------------------------------------------------------------------------------ the command

def play_side(root: Path, side_dir: Path, name: str, teacher: dict, tasks: dict, chosen: dict, hearts: dict,
              episodes: int, seed: int, act: str, parallel: int, log, pins: Optional[dict] = None,
              own: Optional[dict] = None) -> tuple[list, dict]:
    """Plays one side (its ``eval-batch`` in ``root``) and reads its rows, replays and bombs.  ``pins`` and ``own``:
    the other side's reset draws to play and its own (``overlay_text``)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    command = batch_command(root, side_dir, name, teacher['checkpoint'], tasks, chosen, hearts, episodes, seed, act,
                            parallel, pins, own)
    (side_dir / 'batch.sh').write_text(' '.join(shlex.quote(c) for c in command) + '\n', encoding='utf-8')
    log(f"[teacher-check] {name}: {sum(len(s) for s in chosen.values())} states x {len(hearts)} hearts x "
        f"{episodes} in {root}")
    done = subprocess.run(command, cwd=root, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{name}: eval-batch failed (exit {done.returncode}); its logs: {side_dir / 'logs'}")
    rows, facts = [], {}
    for key in chosen:
        for label in hearts:
            entry = entry_name(key, label)
            found, facts = rows_of(side_dir / 'evals' / f'{entry}.json', key.split('@')[0], label)
            failed = attach_replays(found, side_dir / 'replays' / entry)
            if failed:
                log(f"[teacher-check] {name} {entry}: {failed} replay scans failed (their bombs not judged, their "
                    f"stalls all counted)")
            rows += found
    return rows, facts


def file_record(path: Path, run: str, log):
    """Files a record with its run in the store (kind ``RECORD_KIND``)."""
    from .. import paths, store  # pylint: disable=import-outside-toplevel
    if not paths.store_exists():
        return
    head, iteration = store.split_checkpoint(run)
    try:
        identity = store.parse_run(head).identity
        if isinstance(iteration, int):
            identity = f"{identity}-it{iteration:06d}"
        store.get_run(store.parse_run(identity))
    except (store.StoreError, paths.MissingError):
        log(f"[teacher-check] {run} is not a store run: its record stays at {path}")
        return
    filed = store.file_output(path, RECORD_KIND, run=identity, name=f"{identity}/{path.parent.name}/{path.name}")
    log(f"[teacher-check] filed {path.name} with {identity}: {filed}")


def default_out(new: str, rooms: Optional[str], families: Optional[str]) -> Path:
    from .. import paths  # pylint: disable=import-outside-toplevel
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', new.strip('/'))
    for part in (rooms, families):
        if part:
            name += '-' + re.sub(r'[^A-Za-z0-9]+', '', part)[:40]
    return paths.ROOT / 'target' / 'teacher-check' / name


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.lab.teacher_check', description=__doc__.split('\n\n')[0])
    parser.add_argument('new', nargs='?', help="the new teacher: a store run FAMILY/RUN[@itN], a run dir or ckpt.pt")
    parser.add_argument('--base', help="the previous generation's teacher (played on --base-code)")
    parser.add_argument('--base-code', type=Path,
                        help="the checkout --base plays on (its own generation's code; default this checkout)")
    parser.add_argument('--base-records', help="a stored base record (a file, or a store run's filed records)")
    parser.add_argument('--rooms', help="only these rooms (3x7b,9x30)")
    parser.add_argument('--families', help="only these families (zol,gibdo)")
    parser.add_argument('--hearts', default='full,half', help="hearts levels: full, half or a fraction of max")
    parser.add_argument('--episodes', type=int, default=EPISODES, help="episodes a start state, each side")
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--act', help="act mode (default registry.ACT_RULE, the team's)")
    parser.add_argument('--parallel', type=int, default=16, help="cores a side's eval-batch takes")
    parser.add_argument('--out', type=Path, help="output folder (default target/teacher-check/<new>[-<rooms>])")
    parser.add_argument('--keep-replays', action='store_true', help="keep every replay (default: the looks' only)")
    parser.add_argument('--no-file', action='store_true', help="file no record in the store")
    parser.add_argument('--plan', action='store_true', help="print what would be played and exit")
    parser.add_argument('--draws', choices=('new', 'base'),
                        help="where the two tasks draw the resets otherwise: the side whose draws both play (default: "
                             "the new side's where the base's code takes them, else the base's)")
    parser.add_argument('--stamp-draws', type=Path, metavar='RECORD',
                        help="write into a record filed before Dec 22 what its resets drew, asked of --base-code (the "
                             "checkout it was played on); no play")
    parser.add_argument('--judge', type=Path, metavar='DIR',
                        help="judge DIR's records again (no play; kept replays scanned for stalls waiting on an event)")
    args = parser.parse_args(argv)
    log = lambda text: print(text, file=sys.stderr, flush=True)  # noqa: E731

    if args.judge is not None:
        out = args.judge
        new, base = (json.loads((out / f'{side}.record.json').read_text(encoding='utf-8')) for side in ('new', 'base'))
        from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
        for side, record in (('new', new), ('base', base)):
            scanned, failed = rescan_stalls(record['rows'], out / side)
            if scanned:
                write_json_atomic(out / f'{side}.record.json', record)
                log(f"[teacher-check] {side}: {scanned} visits scanned for stalls waiting on an event, {failed} failed")
        check = judge(new, base, out, out / 'new')
        write_check(out, check)
        print(card(check))
        return 0
    if args.stamp_draws is not None:
        from .. import paths  # pylint: disable=import-outside-toplevel
        return stamp_draws(args.stamp_draws, (args.base_code or paths.ROOT).resolve(), log)
    if not args.new or (args.base is None) == (args.base_records is None):
        parser.error("name NEW and one of --base or --base-records")

    from .. import paths, registry  # pylint: disable=import-outside-toplevel
    act = args.act or registry.ACT_RULE
    rooms = parse_rooms(args.rooms)
    families = None if not args.families else {f.strip() for f in args.families.split(',')}
    teacher = resolve_teacher(args.new)
    keys = teacher_families(teacher)
    new_root = paths.ROOT
    base_record = base_teacher = base_root = candidates = None
    if args.base_records:
        candidates = load_records(args.base_records)
        base_tasks = {key: {'states': sorted({s for c in candidates for s in c['states'].get(key, [])})}
                      for key in keys}
    else:
        hearts, episodes, seed = parse_hearts(args.hearts), args.episodes, args.seed
        base_teacher = resolve_teacher(args.base)
        base_root = (args.base_code or new_root).resolve()
        base_tasks = code_tasks(base_root, keys)
    new_tasks = code_tasks(new_root, keys)
    chosen, notes = plan(keys, new_tasks, base_tasks, rooms, families)
    if not chosen:
        raise SystemExit("nothing to play: no start state of NEW's tasks is left (--rooms, --families, the base's)")
    if candidates is not None:
        base_record = choose_base(candidates, chosen, args.base_records)
        hearts = dict(base_record['hearts'])
        if args.hearts != parser.get_default('hearts'):
            wanted = parse_hearts(args.hearts)
            hearts = {k: v for k, v in hearts.items() if k in wanted}
        episodes, seed, act = base_record['episodes_per_state'], base_record['seed'], base_record['act']
    out = (args.out or default_out(args.new, args.rooms, args.families)).resolve()
    states = sum(len(s) for s in chosen.values())
    sides = 1 if base_record is not None else 2
    log(f"[teacher-check] {teacher['name']} against {args.base or args.base_records}: {states} start states x "
        f"{len(hearts)} hearts levels x {episodes} episodes, {sides} side(s) = {states * len(hearts) * episodes * sides}"
        f" episodes; out {out}")
    for key, found in chosen.items():
        log(f"  {key}: {' '.join(found)}")
    for note in notes:
        log(f"  note: {note}")
    # The same drawn starts for both sides, or no comparison (``settle_draws``).
    resolve_base = None
    try:
        new_draws = resolved_draws(new_root, new_tasks, chosen)
        if base_record is None:
            base_draws = resolved_draws(base_root, base_tasks, chosen)
            resolve_base = lambda pins: resolved_draws(base_root, base_tasks, chosen, pins, base_draws)  # noqa: E731
        else:
            base_draws = {key: draws for key, draws in (base_record.get('draws') or {}).items() if key in chosen}
            unknown = [key.split('@')[0] for key in chosen if key not in base_draws]
            if unknown:
                raise SystemExit(
                    f"--base-records {args.base_records}: the record does not say what its resets drew for "
                    f"{', '.join(unknown)} (filed before Dec 22), so nothing shows that both sides start alike. "
                    f"Play the base (--base OLD --base-code ROOT), or stamp the record from the checkout it was "
                    f"played on (`python -m triforce.lab.teacher_check --stamp-draws RECORD.json --base-code ROOT`; "
                    f"its code: {base_record.get('code')}).")
    except DrawsError as error:
        raise SystemExit(f"teacher_check: a checkout could not say what its task draws: {error}") from None
    settled = settle_draws(args.draws, new_draws, base_draws, chosen,
                           lambda pins: resolved_draws(new_root, new_tasks, chosen, pins, new_draws), resolve_base)
    if settled['drew'] == 'own':
        log("  starts: both tasks draw the resets alike in these rooms")
    else:
        log(f"  starts: the tasks draw otherwise; both sides play the {settled['drew']} side's draws:")
        for line in settled['differed']:
            log(f"    {line}")
    in_force = {'own': None, 'new': new_draws, 'base': base_draws}[settled['drew']]
    drew = {'drew': settled['drew'], 'differed': settled['differed']}
    if args.plan:
        return 0

    from ..jobs import progress, require_job  # pylint: disable=import-outside-toplevel
    require_job()
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%m%d%H%M%S')}"
    progress(0, sides, unit='sides')
    new_rows, new_facts = play_side(new_root, out / 'new', f"tcheck-new-{stamp}", teacher, new_tasks, chosen, hearts,
                                    episodes, seed, act, args.parallel, log, settled['pins']['new'], new_draws)
    new_record = make_record(teacher, new_facts, hearts, chosen, new_rows, notes, in_force or new_draws, drew)
    from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
    write_json_atomic(out / 'new.record.json', new_record)
    progress(1, sides, unit='sides')
    if base_record is None:
        base_rows, base_facts = play_side(base_root, out / 'base', f"tcheck-base-{stamp}", base_teacher, base_tasks,
                                          chosen, hearts, episodes, seed, act, args.parallel, log,
                                          settled['pins']['base'], base_draws)
        base_record = make_record(base_teacher, base_facts, hearts, chosen, base_rows, [], in_force or base_draws,
                                  drew)
        write_json_atomic(out / 'base.record.json', base_record)
        progress(2, sides, unit='sides')
    else:
        played = {(k.split('@')[0], s) for k, ss in chosen.items() for s in ss}
        base_record = dict(base_record, rows=[r for r in base_record['rows'] if (r['family'], r['state']) in played
                                              and r['hearts'] in hearts])
        write_json_atomic(out / 'base.record.json', base_record)
    check = judge(new_record, base_record, out, out / 'new')
    write_check(out, check)
    if not args.keep_replays:
        for side in ('new', 'base'):
            shutil.rmtree(out / side / 'replays', ignore_errors=True)
    if not args.no_file:
        file_record(out / 'new.record.json', teacher['name'], log)
        if base_teacher is not None:
            file_record(out / 'base.record.json', base_teacher['name'], log)
    print(card(check))
    log(f"[teacher-check] {check['verdict']}: {out / 'card.md'}")
    return 0


def stamp_draws(path: Path, root: Path, log) -> int:
    """``--stamp-draws RECORD --base-code ROOT``: writes into a record filed before the draws were kept what its
    resets drew, asked of ``root``, the checkout it was played on (refused when that checkout's code is not the
    record's: another commit may draw otherwise)."""
    from ..events import write_json_atomic  # pylint: disable=import-outside-toplevel
    record = json.loads(path.read_text(encoding='utf-8'))
    found = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=root, capture_output=True, text=True,
                           check=False).stdout.strip()
    if found != record.get('code'):
        raise SystemExit(f"--stamp-draws: {root} is at {found or 'no commit'}, and {path} was played on "
                         f"{record.get('code')}: ask the checkout it was played on (--base-code)")
    keys = list(record['states'])
    try:
        record['draws'] = resolved_draws(root, code_tasks(root, keys), record['states'])
    except DrawsError as error:
        raise SystemExit(f"--stamp-draws: {root} could not say what its tasks draw: {error}") from None
    record['notes'] = (record.get('notes') or []) + [
        f"its resets' draws were written in {time.strftime('%Y-%m-%d')} from {root} ({found}), after it was played"]
    write_json_atomic(path, record)
    log(f"[teacher-check] {path}: the draws of {', '.join(key.split('@')[0] for key in keys)} written")
    return 0


if __name__ == '__main__':
    sys.exit(main())
