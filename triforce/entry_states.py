"""Pre-entry start states: write the game's start state, generate the rest along the route, audit any start
state, and install a finished build into the states dir.

    python -m triforce.entry_states start [--out DIR]
    python -m triforce.entry_states build [--chains 0,1,2] [--iterations 3000] [--patience 200] [--out DIR]
                                          [--start-step N --source STATE] [--last-step N] [--route NAME]
                                          [--skip-fights 5:0x05:E,...]
    python -m triforce.entry_states path --source STATE --rooms 1:0x33,1:0x23,1:0x22 [--chain 2] [--route NAME]
                                         [--out DIR]
    python -m triforce.entry_states walk --route NAME [--iterations 3000] [--patience 200] [--attempts 6]
                                         [--delay 16610] [--out DIR] [--start-step N --source CARRIED] [--last-step N]
    python -m triforce.entry_states install DIR [--partial]
    python -m triforce.entry_states audit [--dir DIR | --specialist NAME ... | --states GLOB ...] [--loads 9]
    python -m triforce.entry_states idle [--out DIR]

Every subcommand but ``start`` is a job of the machine's queue (``jobs.require_job``: outside ``triforce job`` and
without a terminal it refuses): ``triforce job run --agent A --task T --subtask S --desc '...' --timeout 2h --
python -m triforce.entry_states build ...``.  Its progress (``triforce job list``, the training GUI) is the route
steps crossed of each chain's total (``build``), the rooms entered (``path``), the states audited (``audit``) and the
files written (``install``, ``idle``).

``start``, ``build`` and ``path`` write into a staging directory (``--out``, default
``target/entry-states/<yymmdd-HHMMSS>``), never straight into the live states dir: each file's manifest entry is
merged into ``<out>/entry_states.json`` as soon as the file is written, and ``<out>/build.json`` records the
command and the steps that failed.  They exit 1 when a crossing on the way failed (the log names the first step
not rebuilt).  ``install DIR`` copies a finished build's states into the states dir and merges its manifest
(``--partial`` installs a build that failed part-way).

A start state saved after the game created the room's monsters always replays the same spawn layout, and if Link
had already been in the room it may spawn fewer monsters, or none (room entry, docs/ram-catalog.md).

``start`` plays the corpus base movie (``corpus/movies/power_on_to_start.tfmovie``: power-on, register ``LINK``,
start) to the first controllable frame (mode 5, overworld room 0x77) and writes it as ``start.state``.

``build`` plays the route from the game's ``start`` state (or from ``--source``, the entry state of route step
``--start-step``), one room at a time: Go-Explore (``triforce._native.Explorer``) finds a way through the room to
the route's next room through an objective-correct exit, so it takes the sword, keys, boomerang, heart container
and triforce the objective asks for.  The replay of that path keeps the last frame before the next room's entry,
with Link's hearts refilled and the room's kill history cleared.  That file is the next step's start state, so
every state carries the progress (max hearts, keys, items, triforce pieces) the route really has at that point.
Each chain is seeded differently.  Files are ``<level>_<room><entry>[_v<visit>]_<chain>.state`` in the states dir:
entry is the route side n/s/e/w, ``c`` for coming out of a cave or dungeon stairs, ``cave`` for a cave interior;
``_v<visit>`` marks the route's second, third, ... entry into the room from that side (``RouteStep.visit``; the
first visit has none).  The route's alternate rooms are generated from the step they branch off.
``entry_states.json`` records the route step, specialist and exploration cost of every file.  Phase X (two routes): a
route with a start-state namespace (routes.yaml ``states: NS``, ``d3first``) has its states as ``NS_<name>``
(``d3first_3_7cs_0.state``) in the same states dir and manifest; ``--route`` names them, a bare ``--source`` is the
route's (``--route d3first --source 3_7cs_0`` reads ``d3first_3_7cs_0``), and ``audit`` checks each state by its
namespace's route (``--route R``: R's states only, and R's MISSING ones).  ``d2first`` keeps its bare names.

``walk`` (round 44, the owner, Nov 25: "We should only need 1 save state per 'door/entry' to a room", "The layout
that spawns should be real, not fake") builds a route with its own start states (``d3first``): ONE state per door,
all from one walk of the whole route from console power on (``Game.boot``: controller inputs alone; the name and
the file-select delay are the corpus golden's), the machine carried from door to door with no redraw, no fresh room
and no refill.  Each room is crossed by the explorer started from the carried machine exactly as saved
(``Explorer(exact_starts=True)``), its paths held to the step's routes.yaml ``clear:`` (``KillSpec``: no kill on a
crossing, every monster on a fight to the end, N on a partial fight); a fight it cannot end is ended by the game's
own deaths (``sparkle_fight``, with the sword kill's counters; a Zol or Vire the sword splits is split the game's way
first), and a room still not passed (a boss the sparkle does not end: Gleeok) is played once more with Link's hearts
filled (``filled_source``), recorded as such; a crossing that costs hearts is kept only if no attempt costs fewer.
The replay of the found path from the same machine gives the next door's pre-entry frame: kept as
``<out>/carry/<name>`` and written as ``<out>/<name>`` (chain 0) with Link's hearts filled to his containers, the
file's one write.  A stretch's plain way is walked as a branch from the door where the ways part.
``<out>/walk.json`` records the power-on, the commit, the command and each door's
bytes (``door_facts``: ``$524``, ``$525``, the chase state, the dividers, the drop cycle, the help-drop counters, the
kills since the last hit, the room history, the level's banked kills, hearts, inventory) and file hash; ``install``
puts it beside the states as ``<ns>_walk.json`` and removes the namespace's other states (and their manifest
entries).  ``build`` and ``path`` refuse such a route.

``audit`` loads each start state several times the way training does (natural RNG state, spawn draws, fresh room).
It reports the room each state really loads into, whether it was saved before entry, the monsters spawned versus
the room's full count (``game.yaml``, Zoras excluded: they are not part of the room's monster list), the number
of distinct spawn layouts at the first controllable frame, and Link's hearts.  Edge-spawn overworld rooms bring
their monsters in later from the screen edges (RNG-driven), so they show one layout here but still vary.  It flags
the owner's start-state rules: a name that isn't ``<level>_<room><entry>[_v<visit>]_<chain>`` with chain 0-2 (NAME), the
wrong room (MISNAMED) or entry side (ENTRY, Link's position and facing at the first controllable frame), saved after
entry (POST-ENTRY), fewer monsters than the room's full count (SHORT), max hearts not the route's at that step (counted
along the stretch way the step is on) or 16 on a route whose own containers do not come to it (HEARTS: the 100%
route's do, from Level 7's heart on), less than full health (HP), no route step and no manifest entry
(OFFROUTE), a boss room entered other than by the route's fight entry (BOSS-ENTRY), and (round 44) a state of a route
with its own start states that its walk record does not list with these very bytes (UNWALKED: chain 1 or 2, a
rebuilt or edited file).  A walked state loads with its room memory as saved, as its route's tasks load it, and is held
to no full count.  Auditing a whole directory (the default) also lists route states missing for one of the route's
chains (MISSING: 0-2 on ``d2first``, 0 alone on a walked route), a walked route without its record or one naming no
commit or power-on (WALK-RECORD) and files no specialist uses (ORPHAN).  It exits 1 when anything is flagged.  What a
reset draws on top of a state (the spawn cycle, the chase state, the dividers, the random phase) is the start rule's
audit, not this one (round 43, ``crates/env/src/start_states.rs``).

A walked route that changed after its walk (2.0.3.0: ``d3first`` without the red ring's stretch and 0x47's heart,
decided while no walk could run) has doors that wait for the next walk (``pending_walk``): a door whose walk record
names another step than the route now gives its name, or that comes at or after a door the walk reached by a crossing
the route has changed (its recorded ``clear``; 2.0.5.0: 1:0x44 crossed without its kills), was walked on the route
before the change, from a machine the new route never brings there (its containers, bombs, kills, items):
PENDING-WALK, its only flag, until the walk rebuilds
it; a door whose name is no step of the route any more is RETIRED, removed by the walk's ``install``.  Both keep the
audit from being clean, and a task that would start from one is refused (``triforce.inputs.check_pending_walk``).

``idle`` writes the power-on idle states (``<states>/power_on_v2/idle_<frames>.state``: the machine after 2000,
4000, ..., 130000 idle frames on the file-select screen), which let a power-on run skip most of its delay.
Regenerate them whenever the state format or the emulator's behaviour changes.
"""

import argparse
import fcntl
import glob
import json
import os
import re
import shlex
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from . import jobs
from .actions import Action
from ._native import (DEFAULT_ROUTE, IDLE_STATES_DIR, ZCORE_TIMING, AcceptSpec, Explorer, Game, Snapshot,
                      game_rooms, power_on_idle_states, state_info)
from ._native import route_alternates, route_namespace, route_state
from ._native import route_steps as native_route_steps
from ._native import routes as native_routes
from ._native import specialist_for, state_namespace
from .events import write_json_atomic
from .paths import BASE_MOVIE, STATES_DIR, scratch
from .route_tasks import burn_entrances
from .specialist import SpecialistConfig, list_specialists, load_specialist
from .zelda_enums import ActionKind, Direction, MapLocation

MANIFEST = 'entry_states.json'
BUILD_RECORD = 'build.json'
STAGING_ROOT = scratch('entry-states')
CHAINS = (0, 1, 2)
START_STATE = 'start'
# Not part of the room's monster list at entry: Zoras (spawned by water rooms) and the overworld Boulders (object type
# $20 = decimal 32, named '32' natively and 'Unknown_32' in game.yaml), which the boulder spawner (type $1F) drops
# later (asm:Boulder_UpdateSpawner).  Hazards (the spawner, $1F = decimal 31 = game.yaml 'Unknown_31', Bubbles, traps)
# are not enemies at all: a state's enemy list leaves them out (zelda's object classifier, review F067); nor are
# persons, such as Dungeon 7's Grumble Goriya in 7:0x28 ($36 = decimal 54, game.yaml 'Unknown_54'; round 26).
# Round 29: the people of a dungeon room (object types $4B-$52, game.yaml `Unknown_75`..`Unknown_82`: 9:0x66's old
# man, who leaves for the eight pieces; 9:0x06's, who stands and is no monster) are not counted either, nor Zelda in
# 9:0x32 ($37 = decimal 55, game.yaml 'Unknown_55': scenery with one trigger; her init makes the four guard fires on
# the room's first update, after the entry state).
NOT_ROOM_MONSTERS = ('Zora', 'Unknown_32', '32', 'Unknown_31', 'Bubble', 'BlueBubble', 'RedBubble', 'Trap',
                     'Unknown_54', 'Unknown_55') + tuple(f'Unknown_{t}' for t in range(0x4B, 0x53))
BASE_HEARTS = 3                      # Link's containers at the start; each heart container on the route adds one

# RAM (docs/ram-catalog.md; zelda::room_entry, zelda::room_state).
MODE, IS_UPDATING_MODE, LEVEL, ROOM, NEXT_ROOM = 0x12, 0x11, 0x10, 0xEB, 0xEC
LEVEL_KILL_COUNTS, ROOM_FLAGS_OW, ROOM_FLAGS_UW = 0x560, 0x67F, 0x6FF
TRANSITION_MODES = (0x02, 0x03, 0x06, 0x07, 0x0A, 0x10)     # always lead to EnterRoom
ENTER_MODES = (0x04, 0x09, 0x0B, 0x0C)                      # init is EnterRoom
WORLD_FLAGS_ADDR = 0x6BAF                                   # pointer to the level's 128 room flag bytes
CONTAINERS_ADDR = 0x66F                                     # hearts_and_containers
FLAG_ITEM_TAKEN = 0x10
MODE_PLAY = 5


@dataclass(frozen=True)
class RouteStep:
    """One room visit on the route."""
    index: int
    level: int
    room: int
    in_cave: bool
    entry: str                 # S/N/E/W, 'cave' (out of a cave or dungeon stairs) or 'start'
    exit: str
    specialist: str
    way: Optional[str] = None  # 'clips' / 'plain': a step of one way of a routes.yaml stretch (None: both ways')
    visit: int = 1             # the route's visit to the room from that side (zelda::game_map::route_visits)
    treasure: Optional[str] = None  # routes.yaml `treasure:` (None: take it; `skip`, `refuse`: leave it)
    namespace: Optional[str] = None  # the route's start-state namespace (routes.yaml `states:`, phase X; None: bare)
    # routes.yaml `clear:` (round 44): True (every monster dies), False (none), an int (that many die), None (absent).
    clear: object = None

    def planned_kills(self) -> dict:
        """The kills the walk lets the explorer make in the room (``Explorer.explore``'s ``max_kills``, ``exit_kills``,
        ``clear``): none on a crossing, exactly N in a partial fight, every monster in a fight to the end."""
        if self.clear is True:
            return {'clear': True}
        if self.clear is False:
            return {'max_kills': 0}
        if isinstance(self.clear, int):
            return {'max_kills': self.clear, 'exit_kills': self.clear}
        raise ValueError(f"route step {self.index} {self.level}:0x{self.room:02x} has no `clear:` (routes.yaml)")

    @property
    def location(self) -> MapLocation:
        """The room as a MapLocation."""
        return MapLocation(self.level, self.room, self.in_cave)

    def filename(self, chain: int) -> str:
        """Entry-state file name for this step (in its route's namespace: ``d3first_3_7cs_0.state``)."""
        return namespaced(self.namespace,
                          f"{state_stem(self.level, self.room, self.in_cave, self.entry, self.visit)}_{chain}.state")


# The file-name side of each routes.yaml entry that isn't a room edge.
ENTRY_SIDES = {'cave': 'c', 'recorder': 'r'}


def state_stem(level: int, room: int, in_cave: bool, entry: str, visit: int = 1) -> str:
    """A state name without its chain (docs/architecture.md "Start states"): ``<level>_<room><side>[_v<visit>]``,
    side n/s/e/w, ``c`` out of a cave or dungeon stairs, ``r`` set down by the whirlwind (round 26), ``cave`` a cave or
    cellar interior; a later visit of the route to the room from that side (2, 3, ...) adds ``_v<visit>``, the first
    has none."""
    side = 'cave' if in_cave else ENTRY_SIDES.get(entry, entry.lower())
    return f"{level}_{room:02x}{side}" + (f"_v{visit}" if visit > 1 else '')


def namespaced(namespace: Optional[str], name: str) -> str:
    """A state name in a route's start-state namespace (phase X; ``zelda::game_map::namespaced_state``):
    ``d3first_3_7cs_0`` for namespace ``d3first``, the bare name without one; ``start`` is every route's."""
    return f"{namespace}_{name}" if namespace and name not in (START_STATE, f'{START_STATE}.state') else name


def namespace_route(namespace: Optional[str]) -> str:
    """The route whose start states a namespace holds (its first in routes.yaml; ``DEFAULT_ROUTE`` for bare names)."""
    if namespace is None:
        return DEFAULT_ROUTE
    for name in native_routes():
        if route_namespace(name) == namespace:
            return name
    raise ValueError(f"no route of routes.yaml has the start-state namespace {namespace!r} (`states:`)")


def _step(index: int, raw: dict, namespace: Optional[str] = None) -> RouteStep:
    return RouteStep(index, raw['level'], raw['room'], bool(raw['in_cave']), raw['entry'], raw['exit'],
                     raw['specialist'], raw.get('way'), raw['visit'], raw.get('treasure'), namespace, raw.get('clear'))


def route_steps(route: str = DEFAULT_ROUTE) -> List[RouteStep]:
    """The route's room visits in order (in its start-state namespace, phase X)."""
    namespace = route_namespace(route) if route in native_routes() else None
    return [_step(i, raw, namespace) for i, raw in enumerate(native_route_steps(route))]


def alternate_steps(steps: List[RouteStep]) -> List[tuple]:
    """(index of the step it branches from, RouteStep) for each alternate room: the step before the replaced room.
    The alternate's own index is the replaced step's (same place on the route).  routes.yaml's alternates stand in
    for steps of the default route: a route with its own start-state namespace (phase X) has none."""
    if steps and steps[0].namespace is not None:
        return []
    result = []
    for alt in route_alternates():
        level, room, _ = alt['replaces'][0]
        index = next((s.index for s in steps if (s.level, s.room) == (level, room)), None)
        if index is not None:
            result.append((index - 1, _step(index, alt['with'][0])))
    return result


# --- RAM helpers (pre-entry frames, room flags) ---

def is_pre_entry(read: Callable[[int], int]) -> bool:
    """True while the game hasn't yet created the next room's monsters."""
    mode = read(MODE)
    return mode in TRANSITION_MODES or (mode in ENTER_MODES and read(IS_UPDATING_MODE) == 0)


def pending_room(read: Callable[[int], int]) -> Optional[tuple]:
    """(level, room) whose kill history EnterRoom is about to read, when RAM tells."""
    mode = read(MODE)
    if mode in (0x06, 0x07):
        return read(LEVEL), read(NEXT_ROOM)
    if mode in (0x03, 0x04) and is_pre_entry(read):
        return read(LEVEL), read(ROOM)
    return None


def make_room_fresh(game: Game, level: int, room: int):
    """Clears a room's saved kills so EnterRoom spawns its full monster count (`zelda::room_entry::make_room_fresh`:
    values a room the run never cleared holds; with them clear the room history decides nothing, so it stays)."""
    if level == 0:
        game.write(ROOM_FLAGS_OW + room, game.read(ROOM_FLAGS_OW + room) & 0xF8)
    else:
        game.write(ROOM_FLAGS_UW + room, game.read(ROOM_FLAGS_UW + room) & 0x3F)
        game.write(LEVEL_KILL_COUNTS + room, 0)


def room_flags(state, room: int) -> int:
    """Room flag byte of ``room`` in the current level's block (asm:RoomFlags_Get); ``state`` is a GameState."""
    addr = state.read(WORLD_FLAGS_ADDR) | (state.read(WORLD_FLAGS_ADDR + 1) << 8)
    return state.read(addr + (room & 0x7F)) if 0 < addr < 0x800 else 0


# --- start ---

def write_start_state(out: str = STATES_DIR, max_frames: int = 600) -> str:
    """Plays the base movie to the first controllable frame (mode 5) and writes ``<out>/start.state``."""
    game = Game(seed=0)
    state = game.play_movie(str(BASE_MOVIE))
    for _ in range(max_frames):
        if state.mode == MODE_PLAY:
            break
        state = game.press(0, 1)
    if state.mode != MODE_PLAY or state.full_location != (0, 0x77, False):
        raise RuntimeError(f"{BASE_MOVIE} doesn't reach the overworld start (mode {state.mode}, "
                           f"room {state.full_location})")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'{START_STATE}.state')
    game.save_state_file(path)
    return path


def write_idle_states(out: Optional[str] = None) -> List[str]:
    """Writes the power-on idle states (``_native.power_on_idle_states``) as ``<out>/<name>.state``, atomically;
    ``out`` defaults to ``<states dir>/power_on_v2`` (``power_on`` in the console's first timing), where power-on
    runs look for them.  Returns the paths."""
    out = out or os.path.join(STATES_DIR, IDLE_STATES_DIR)
    os.makedirs(out, exist_ok=True)
    paths = []
    for name, data in power_on_idle_states():
        path = os.path.join(out, f'{name}.state')
        tmp = f'{path}.{os.getpid()}.tmp'
        with open(tmp, 'wb') as file:
            file.write(data)
        os.replace(tmp, path)
        paths.append(path)
        jobs.progress(len(paths), unit='files')
    return paths


# --- build ---

def step_config(step: RouteStep, source: str, route: str = DEFAULT_ROUTE,
                rooms: Optional[dict] = None, fresh_rooms: bool = True) -> SpecialistConfig:
    """A one-room task from ``source``: leave this step's room through an objective-correct exit (or pick up the
    triforce).  Bombs are usable only in a ``requires_bombs`` room, where the bomb rule keeps Link from running out
    (elsewhere ``never``, not even the 10th kill's, so a built state carries the bombs the route does): a boss's
    (Dodongo, Manhandla) as a weapon (``free``), a wall's (0x2c's and 0x67's rock walls, the dungeon bomb walls) only
    where the bomb opens it (``required``, round 22).  The grid-point skips (CLIP) follow the step's family's
    ``clips:`` switch, as in a chain: 4:0x21 entered from S is left only by the ladder clip, and with them the screen
    wraps game.yaml names as a step's way (``wrap_way``: 0x1e, 0x31).  The run-time switch is no draw: on, off on a step
    of a stretch's plain way (round 22).  The recorder and food follow the family
    (round 24), and the arrows (round 27: Gohma dies to nothing else); the candle too, and it is offered where the step
    burns the tree over its cave (``route_tasks.burn_entrances``: the 100% route's 0x48, whose family never held one).
    ``fresh_rooms=False``: the walk's (round 44), whose starts load as saved."""
    rooms = route_rooms(route) if rooms is None else rooms
    bombs = 'never'
    if rooms.get(step.location.as_tuple(), {}).get('requires_bombs'):
        bombs = 'free' if step.specialist.startswith('boss-') else 'required'
    family = load_specialist(step.specialist)
    clips = {'enabled': family.clips.enabled, 'off_share': 1.0 if step.way == 'plain' else 0.0,
             'wrap_ways': family.clips.enabled}
    # The recorder, food, candle and arrows as the family has them (round 24: Digdogger needs the recorder).
    items = {'bombs': bombs,
             **{kind: getattr(family.items, kind) for kind in ('recorder', 'food', 'candle', 'arrows')}}
    burns = step.exit == 'cave' and not step.in_cave and (step.level, step.room) in burn_entrances()
    items['candle'] = items['candle'] or burns
    # Phase X: the source is the route's (a bare name is not also looked for in another route's namespace).
    return SpecialistConfig(name=f'entry-step-{step.index}', rooms=[step.location], start_states=[source],
                            success=['exit-correct', 'triforce-collected'], max_steps=3000,
                            items=items, fresh_rooms=fresh_rooms, route=route, clips=clips, state_routes=[route])


def refill_hearts(game: Game):
    """Sets Link's hearts to his container count (training randomizes hp at reset anyway)."""
    containers = game.read(CONTAINERS_ADDR) >> 4
    game.set_value('hearts_and_containers', (containers << 4) | containers)
    game.set_value('partial_hearts', 0xFF)


def follow_to(snapshot: Snapshot, target: MapLocation, states_dir: str = STATES_DIR, max_steps: int = 30) -> tuple:
    """From ``snapshot`` (e.g. the triforce pickup, which ends the episode before the game moves Link out of the
    dungeon), WAITs until Link enters ``target``; returns (pre-entry Snapshot or None, final GameState)."""
    game = Game(seed=0, states_dir=str(states_dir))
    state = game.restore(snapshot)
    game.capture_pre_entry = True
    for _ in range(max_steps):
        if state.full_location == target or state.game_over:
            break
        state = game.act('WAIT 8').state
    return (game.last_pre_entry if state.full_location == target else None), state


def step_accept(step: RouteStep, target: RouteStep, initial, rooms: dict) -> AcceptSpec:
    """What a crossing of ``step`` into ``target`` from ``initial`` (the source as loaded) must hold: the room's key
    taken where the step takes it, and every carried key kept but the one the direct door into ``target`` costs when
    it is locked (opening an unrelated side door is not an allowed cost)."""
    source_room = rooms.get((step.level, step.room, step.in_cave))
    # Only dungeon rooms hold keys as room treasure. game.yaml also lists 'key' for overworld 0x5a (its room-item
    # byte), which no exploration can satisfy.
    # A key the step leaves (`treasure: skip`, round 24: Dungeon 5's 0x47, 0x26 and 0x66 on entry) is not required.
    key_required = (step.level != 0 and source_room is not None and source_room['treasure'] == 'key'
                    and step.treasure not in ('skip', 'refuse'))
    minimum_keys = initial.keys + int(key_required and not room_flags(initial, step.room) & FLAG_ITEM_TAKEN)
    direction = step.location.get_direction_to(target.location)
    if step.level == target.level and step.in_cave == target.in_cave and direction != Direction.NONE:
        minimum_keys = max(0, minimum_keys - int(initial.is_door_locked(direction.name)))
    return AcceptSpec(target.location.as_tuple(), min_keys=minimum_keys,
                      item_taken_room=(step.level, step.room) if key_required else None)


def cross_room(step: RouteStep, target: RouteStep, source: str, seed: int, iterations: int, patience: int,
               attempts: int = 3, states_dir: str = STATES_DIR, rooms: Optional[dict] = None,
               objective: bool = False, route: str = DEFAULT_ROUTE) -> tuple:
    """Explores until Link enters ``target``, including intended off-route destinations.

    Require the source key pickup and carried-key balance, allowing only the target door's key cost.
    Check discovery and replay.  With ``objective`` (on-route steps) discovery also needs the step's own success
    (an objective-correct exit or the triforce), so Link takes the sword, keys, boomerang, heart container and
    triforce the route asks for; without it any path into ``target`` counts (alternates, ``path``).
    Returns (pre-entry Snapshot or None, stats).
    """
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    stats = {'env_steps': 0, 'attempts': 0, 'seconds': 0.0}
    rooms = route_rooms(route) if rooms is None else rooms
    game = Game(seed=0, states_dir=str(states_dir), route=route if route in native_routes() else None)
    initial = game.load(source, randomize_rng=False, fresh_room=True)
    accept = step_accept(step, target, initial, rooms)

    for attempt in range(attempts):
        explorer = Explorer(step_config(step, source, route, rooms), seed=seed * 1000 + attempt,
                            states_dir=str(states_dir))
        result = explorer.explore(source, iterations, 25, patience, accept=None if objective else accept)
        stats['env_steps'] += result.env_steps
        stats['attempts'] += 1
        stats['seconds'] += result.seconds
        if not result.success:
            continue
        _, pre_entry = explorer.replay(result, capture_pre_entry=True)
        state = explorer.state
        if objective and state.full_location != target.location:
            pre_entry, state = follow_to(explorer.snapshot(), target.location, states_dir)
        # A treasure the step refuses (`treasure: refuse`, 5:0x65 westbound: the owner's "never") stays in its room,
        # and so does one it leaves (`treasure: skip`; round 27: chain 2's explorer took 6:0x29's key in passing and
        # every state after it held a key more than a run does), unless an earlier visit took it.
        left = step.treasure in ('refuse', 'skip') and not room_flags(initial, step.room) & FLAG_ITEM_TAKEN
        refused = left and room_flags(state, step.room) & FLAG_ITEM_TAKEN
        if accept.accepts(state) and pre_entry is not None and not refused:
            stats.update(steps=len(result.actions), health=result.health, ending=result.ending)
            return pre_entry, stats
    return None, stats


def make_snapshot_fresh(game: Game):
    """In the game's current (pre-entry) state, clears the pending room's kill history, so the file itself spawns
    the full room for any loader."""
    pending = pending_room(game.read)
    if pending is not None:
        make_room_fresh(game, *pending)


def write_entry_state(game: Game, pre_entry: Snapshot, path: str, expected: MapLocation):
    """Writes a pre-entry snapshot with full hearts and a fresh room; checks that it loads into ``expected``."""
    game.restore(pre_entry)
    refill_hearts(game)
    make_snapshot_fresh(game)
    game.save_state_file(path)
    state = game.load(path, fresh_room=True, seed=0)
    if state.full_location != expected:
        raise RuntimeError(f"{path} loads into {state.full_location}, expected {expected.as_tuple()}")


OBJ_METASTATE = 0x405                # ObjMetastate (asm:Obj_EndMetastate): $10 starts a death sparkle
OBJ_STATE = 0xAC                     # ObjState per slot (asm:Zol_UpdateState, asm:Vire_Update): 1 = hit, flying off
DEATH_SPARKLE = 0x10
FIGHT_SKIP_FRAMES = 600
OBJ_TYPE, DROPPED_ITEM, MONSTER_SLOTS = 0x34F, 0x60, range(1, 12)     # ObjType; a death's slot becomes a drop ($60)
ROOM_KILLS = 0x34F                   # RoomKills (ObjType slot 0): the room's kills so far (asm:Damage_KillMonster)
DROP_SETTLE_FRAMES = 8


def fight_skipped_source(source: str, out_dir: str, states_dir: str = STATES_DIR) -> str:
    """A source whose room fight is skipped by the game's own death (round 24, ``build --skip-fights``): loaded from
    the pre-entry ``source`` (its room fresh), every monster put into its death sparkle as it comes out (ObjMetastate
    $10, asm:Obj_EndMetastate: the game counts the kill and clears the room, so its own treasure appears), the hearts
    kept, until the room is empty; written as ``<out_dir>/<source's name>`` (the same route entry), a controllable
    state the explorer goes on from.  What the dead monsters drop is removed (round 26: six kills at once left 4
    bombs and rupees lying in 7:0x1a, which the explorer took: a state after a skipped fight holds what the route's
    ledger gives a run that fought, the room's treasure and no luck).  Stands in for a fight beyond the explorer
    (the Olive Garden's six Blue Darknuts, 7:0x1a and 7:0x1b's Goriyas), so the rooms after it get states now; those
    states are marked ``fight_skipped`` and are to be replaced by played ones."""
    game = Game(seed=0, states_dir=str(states_dir))
    state = game.load(source, randomize_rng=False, fresh_room=True)
    hearts = (game.read(CONTAINERS_ADDR), game.read(CONTAINERS_ADDR + 1))
    for _ in range(FIGHT_SKIP_FRAMES):
        for enemy in state.enemies:
            if not enemy['dying']:
                game.write(OBJ_METASTATE + enemy['index'], DEATH_SPARKLE)
        game.write(CONTAINERS_ADDR, hearts[0])
        game.write(CONTAINERS_ADDR + 1, hearts[1])
        state = game.press('NONE', 1)
        if not state.enemies and game.read(0x34D):           # IsRoomAllDead
            break
    else:
        raise RuntimeError(f"{source}: the room's monsters did not die in {FIGHT_SKIP_FRAMES} frames")
    for _ in range(DROP_SETTLE_FRAMES):
        for slot in MONSTER_SLOTS:
            if game.read(OBJ_TYPE + slot) == DROPPED_ITEM:
                game.write(OBJ_TYPE + slot, 0)
        game.press('NONE', 1)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.basename(source if source.endswith('.state') else f'{source}.state'))
    game.save_state_file(path)
    return path


def build_chain(chain: int, out: str, iterations: int, patience: int, log: Callable = print, start_step: int = 0,
                source: str = START_STATE, states_dir: str = STATES_DIR, route: str = DEFAULT_ROUTE,
                command: Optional[str] = None, skip_fights: Optional[set] = None, attempts: int = 3,
                last_step: Optional[int] = None) -> tuple:
    """Plays ``route`` from ``source`` (the entry state of route step ``start_step``; the game's 'start' by
    default), writing the entry state of every later step on the clip way through the route's stretches (and of
    alternates; a plain way's states are built with ``path``, round 22).  Each written file's entry is merged
    into ``<out>/entry_states.json`` right away, so an interrupted build keeps every file it wrote listed.  Returns
    (manifest entries, the file name of the first on-route step not rebuilt or None).  ``skip_fights`` (a set of
    (level, room, entry)) crosses those steps' rooms with their fight skipped (``fight_skipped_source``): the states
    from there on are marked ``fight_skipped`` in the manifest.  ``last_step`` ends the build with that step's state
    (round 28: the rooms after it are played by a scripted rule, whose won run gives the next state)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    game, rooms = Game(seed=chain, states_dir=str(states_dir), route=route), route_rooms(route)
    skipped = False
    steps = route_steps(route)
    alternates = alternate_steps(steps)
    # The clip way through every stretch (round 22): its steps follow each other.
    way = [s for s in steps if s.way in (None, 'clips')]
    first = next(i for i, s in enumerate(way) if s.index >= start_step)
    crossings = [(step, target) for step, target in zip(way[first:], way[first + 1:])
                 if last_step is None or target.index <= last_step]
    os.makedirs(out, exist_ok=True)
    manifest = []
    for crossed, (step, target) in enumerate(crossings):
        jobs.progress(crossed, len(crossings), 'steps', label=f'chain {chain}')
        goals = [(target, True)] + [(alt, False) for origin, alt in alternates if origin == step.index]
        next_source = None
        crossing = source
        if skip_fights and (step.level, step.room, step.entry) in skip_fights:
            crossing = fight_skipped_source(source, os.path.join(out, 'fight-skipped', str(chain)), states_dir)
            skipped = True
        for goal, on_route in goals:
            started = time.time()
            pre_entry, stats = cross_room(step, goal, crossing, chain, iterations, patience, attempts=attempts,
                                          states_dir=states_dir, rooms=rooms, objective=on_route, route=route)
            label = f"[chain {chain}] step {step.index} {step.level}:0x{step.room:02x} -> {goal.filename(chain)}"
            if pre_entry is None:
                log(f"{label}: FAILED after {stats['attempts']} attempts ({stats['env_steps']} env steps)")
                if on_route:
                    log(f"[chain {chain}] not rebuilt from step {goal.index} ({goal.filename(chain)}) on")
                    return manifest, goal.filename(chain)
                continue
            path = os.path.join(out, goal.filename(chain))
            write_entry_state(game, pre_entry, path, goal.location)
            entry = {'file': os.path.basename(path), 'chain': chain, 'route': route, 'route_step': goal.index,
                     'from_step': step.index, 'specialist': goal.specialist, 'level': goal.level,
                     'room': f"0x{goal.room:02x}", 'in_cave': goal.in_cave, 'entry': goal.entry,
                     'exit': goal.exit, 'alternate': not on_route, **stats}
            if skipped:
                entry['fight_skipped'] = True
            _merge_manifest(out, [entry], command)
            manifest.append(entry)
            log(f"{label}: {stats['steps']} steps, {stats['env_steps']} env steps, {time.time() - started:.0f}s")
            if on_route:
                next_source = path
        source = next_source
    jobs.progress(len(crossings), len(crossings), 'steps', label=f'chain {chain}')
    return manifest, None


def build(chain_ids: List[int], out: str, iterations: int, patience: int, start_step: int = 0,
          source: str = START_STATE, states_dir: str = STATES_DIR, command: Optional[str] = None,
          route: str = DEFAULT_ROUTE, skip_fights: Optional[set] = None, attempts: int = 3,
          last_step: Optional[int] = None) -> tuple:
    """Runs one route chain per id (one thread each; exploration runs natively without the GIL); every written file
    is merged into ``<out>/entry_states.json`` as it is written (a rebuilt file replaces its old entry; ``command``,
    the invocation, is recorded in each entry).  ``source`` may hold ``{chain}`` (round 27: each chain goes on from
    its own state of ``start_step``, ``DIR/7_2bw_{chain}.state``).  Returns (manifest entries, the first file not
    rebuilt per failed chain); ``<out>/build.json`` records both."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def run(chain):
        return build_chain(chain, out, iterations, patience, log=lambda text: print(text, flush=True),
                           start_step=start_step, source=source.replace('{chain}', str(chain)),
                           states_dir=states_dir, route=route, command=command,
                           skip_fights=skip_fights, attempts=attempts, last_step=last_step)

    with ThreadPoolExecutor(max_workers=len(chain_ids)) as pool:
        parts = list(pool.map(run, chain_ids))
    manifest = [entry for part, _ in parts for entry in part]
    failed = [first for _, first in parts if first is not None]
    _write_build_record(out, command, manifest, failed)
    return manifest, failed


def _write_build_record(out: str, command: Optional[str], manifest: List[dict], failed: List[str]):
    write_json_atomic(os.path.join(out, BUILD_RECORD), {'command': command, 'files': [e['file'] for e in manifest],
                                                        'failed': failed}, indent=1)


# --- walk (round 44): one state per door, by real play from console power on ---

WALK_CHAIN = 0                       # a walked route has one state per door, named as chain 0
WALK_RECORD = 'walk.json'            # the walk's record in its staging dir; installed as <states dir>/<ns>_walk.json
WALK_BOOT = ('LINK', 16610)          # the power-on: the corpus's golden-d3first-51-networks (its name and delay)
WALK_SEED = 44
# What each door's record holds (zelda-asm/docs/ram.md): the bytes that descend from the play before the door.
SPAWN_CYCLE, EDGE_CELL, DROP_CYCLE = 0x524, 0x525, 0x52A
HELP_DROP_COUNT, HELP_DROP_BOMB, WORLD_KILL_COUNT = 0x50, 0x51, 0x627
ROOM_HISTORY, LONG_TIMER_CYCLE, FRAME_COUNTER = 0x621, 0x26, 0x15
CHASE_FLAG, CHASE_TARGET, CHASE_TIMER = 0x60, (0x61, 0x62), 0x4A   # IsChasingOtherTarget, ChaseTarget, ChaseLongTimer
# Monsters a weak hit splits instead of killing (zelda-asm enemies.md "Zol", "Vire"): the sword that kills them
# outright (1 wood, 2 white, 3 magic).  Their split deaths are uncounted Gels and Red Keese, so a sparkle (a counted
# death) would hold a room memory no game with that sword can make: the walk never sparkles them.
SPLITTERS = {0x13: 2, 0x12: 3}


def walk_state_name(step: RouteStep) -> str:
    """A walked state's file name: ``<ns>_<stem>_0.state`` (one state per door)."""
    return step.filename(WALK_CHAIN)


def door_facts(game: Game) -> dict:
    """The bytes of the machine ``game`` holds (a pre-entry frame) that the play before it decides: the spawn cycle
    and edge cell, the drop cycle and help-drop counters, the kills since the last hit, the room history, the chase
    state and dividers, hearts, the level's banked kills and the pending room's flags."""
    read = game.read
    facts = {'spawn_cycle': read(SPAWN_CYCLE), 'edge_cell': read(EDGE_CELL), 'drop_cycle': read(DROP_CYCLE),
             'help_drop_count': read(HELP_DROP_COUNT), 'help_drop_bomb': read(HELP_DROP_BOMB),
             'world_kill_count': read(WORLD_KILL_COUNT), 'room_history': [read(ROOM_HISTORY + i) for i in range(6)],
             'long_timer_cycle': read(LONG_TIMER_CYCLE), 'frame_counter': read(FRAME_COUNTER),
             'chase_flag': read(CHASE_FLAG), 'chase_target': [read(a) for a in CHASE_TARGET],
             'chase_timer': read(CHASE_TIMER), 'hearts': [read(CONTAINERS_ADDR), read(CONTAINERS_ADDR + 1)]}
    if read(LEVEL):
        facts['level_kill_counts'] = {f"0x{r:02x}": v for r in range(0x80) if (v := read(LEVEL_KILL_COUNTS + r))}
    pending = pending_room(read)
    if pending is not None:
        addr = read(WORLD_FLAGS_ADDR) | (read(WORLD_FLAGS_ADDR + 1) << 8)
        facts['pending'] = [pending[0], pending[1]]
        facts['pending_flags'] = read(addr + (pending[1] & 0x7F)) if 0 < addr < 0x800 else None
    return facts


def sparkle_fight(source: str, kills: Optional[int], out_dir: str, states_dir: str = STATES_DIR,
                  route: Optional[str] = None) -> str:
    """A fight the explorer could not end, ended by the game's own deaths (round 44, the walk's fallback): ``source``
    loaded exactly as saved, then each monster put into its death sparkle as it comes out (ObjMetastate $10,
    asm:Obj_EndMetastate: the game counts the kill, steps the drop cycle, decides the drop and banks the room as it
    would), with the two counters of the sword's kill that the sparkle skips (asm:Damage_KillMonster:
    WorldKillCount + 1, HelpDropCount + 1 up to $0A); ``kills`` of them (None: every one), Link's hearts as they are,
    the drops left lying.  A Zol or Vire the sword in hand splits (``SPLITTERS``) is split the game's way instead: its
    state set to 1, as a weak hit does (asm:Zol_State1Slide, asm:Vire_Update: it flies on until blocked, then splits,
    the split uncounted and dropping nothing), and its child Gels or Red Keese die by the sparkle (deaths the game
    does not count either); a partial fight (``kills``) refuses one.  Written as ``<out_dir>/<source's name>``, a
    controllable state the explorer goes on from."""
    game = Game(seed=0, states_dir=str(states_dir), route=route if route in native_routes() else None)
    state = game.load(source, randomize_rng=False, fresh_room=False)
    killed = 0
    for _ in range(FIGHT_SKIP_FRAMES):
        for enemy in state.enemies:
            slot = enemy['index']
            if enemy['dying'] or (kills is not None and killed >= kills):
                continue
            if state.sword < SPLITTERS.get(enemy['id'], 0):
                if kills is not None:
                    raise RuntimeError(f"{source}: a {enemy['name']} the sword {state.sword} splits in a partial "
                                       "fight: its split makes more monsters than the count")
                if game.read(OBJ_METASTATE + slot) == 0 and game.read(OBJ_STATE + slot) == 0:
                    game.write(OBJ_STATE + slot, 1)
                continue
            game.write(OBJ_METASTATE + slot, DEATH_SPARKLE)
            game.write(WORLD_KILL_COUNT, min(game.read(WORLD_KILL_COUNT) + 1, 0xFF))
            if game.read(HELP_DROP_COUNT) < 0x0A:
                game.write(HELP_DROP_COUNT, game.read(HELP_DROP_COUNT) + 1)
            killed += 1
        state = game.press('NONE', 1)
        if (kills is None and not state.enemies and game.read(0x34D)) or \
                (kills is not None and killed >= kills and not any(e['dying'] for e in state.enemies)):
            break
    else:
        raise RuntimeError(f"{source}: the room's monsters did not die in {FIGHT_SKIP_FRAMES} frames")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.basename(source if source.endswith('.state') else f'{source}.state'))
    game.save_state_file(path)
    # A boss the sparkle cannot end the game's way leaves Link frozen (Ganon, who dies only by the silver arrow:
    # at 9x42 Link stays stunned past the 2000-frame wait): the load that waits for control raises here, so the walk
    # goes on to the next stage.
    Game(seed=0, states_dir=str(states_dir)).load(path, randomize_rng=False, fresh_room=False, controllable=False)
    return path


def filled_source(source: str, out_dir: str, states_dir: str = STATES_DIR, route: Optional[str] = None) -> str:
    """The walk's last resort (round 44): ``source`` loaded exactly as saved, Link's hearts filled to his containers
    (the one byte every walked file holds filled anyway), written as ``<out_dir>/<source's name>`` for the explorer to
    play the room again from.  For a room the walk cannot pass at the hearts it carries: a boss the death sparkle does
    not end (Gleeok's heads are cut, not killed: zelda-asm `enemies.md`), a crossing every attempt dies in.  The
    record's ``how`` says so for the door after it."""
    game = Game(seed=0, states_dir=str(states_dir), route=route if route in native_routes() else None)
    game.load(source, randomize_rng=False, fresh_room=False)
    refill_hearts(game)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.basename(source if source.endswith('.state') else f'{source}.state'))
    game.save_state_file(path)
    return path


def play_script(source: str, actions: List[str], target: RouteStep, states_dir: str = STATES_DIR,
                route: Optional[str] = None, clips: bool = True) -> tuple:
    """``actions`` (option texts) played from ``source`` loaded exactly as saved, clips allowed or not, until Link
    enters ``target``'s room.  Returns (pre-entry Snapshot or None, final GameState, the most monsters the room counted
    dead on the way: ``RoomKills``)."""
    game = Game(seed=0, states_dir=str(states_dir), route=route if route in native_routes() else None)
    state = game.load(source, randomize_rng=False, fresh_room=False)
    game.set_clips_allowed(clips)
    game.capture_pre_entry = True
    killed = 0
    for text in actions:
        if state.full_location == target.location or state.game_over:
            break
        killed = max(killed, game.read(ROOM_KILLS))
        state = game.act(text).state
    return (game.last_pre_entry if state.full_location == target.location else None), state, killed


def walk_crossing(step: RouteStep, target: RouteStep, source: str, route: str, rooms: dict, iterations: int,
                  patience: int, attempts: int, states_dir: str = STATES_DIR, clips: Optional[bool] = None,
                  fights_dir: Optional[str] = None, parallel: int = 3, script: Optional[List[str]] = None) -> tuple:
    """One room of the walk: from ``source`` (the carried machine, loaded exactly as saved) the explorer finds a
    way to the step's objective-correct exit that kills what the step's ``clear:`` says and no more (``KillSpec``);
    the replay of that way from the same machine gives the next door's pre-entry frame, kept only when it holds the
    route's keys (``step_accept``, as ``build``'s crossings: the room's key taken where the step takes it, no key spent
    but on the direct door out; walk58: 4:0x31's N key door opened on the W->E crossing put 7 Dungeon 4 states a key
    below the ledger; a refused way counts as ``refused`` in the failures).  A fight to the end or a
    partial fight the explorer cannot end is ended by ``sparkle_fight`` first (``how: sparkle``) and crossed from
    there; a room still not passed is played by the explorer once more with Link's hearts filled (``filled_source``,
    ``how: explorer, hearts filled``).  Attempt 0 runs alone, the rest (each its own seed) ``parallel`` at a time;
    after a batch with an unhurt way the most healthy way of the attempts so far is kept (the lowest attempt on a
    tie), else the next batch runs: no refill on the walk otherwise, so the hearts a room costs are carried on.
    Deterministic whatever the threads' timing.  With ``script`` (a step's actions given to the walk, `walk --script`:
    round 44, 9x61's block clip, a way the explorer did not find) the step is played by those actions alone, which
    must reach the target unhit-or-not with no more kills than ``clear:`` allows.  Returns (pre-entry Snapshot or None,
    stats)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    stats = {'env_steps': 0, 'attempts': 0, 'seconds': 0.0, 'how': 'explorer'}
    if script is not None:
        pre_entry, state, killed = play_script(source, script, target, states_dir, route, clips is not False)
        allowed = {True: None, False: 0}.get(step.clear, step.clear)
        if pre_entry is None or (allowed is not None and killed > allowed):
            raise RuntimeError(f"step {step.index}: the script does not reach {target.location.as_tuple()} "
                               f"(ends in {state.full_location}, {killed} killed, {allowed} allowed)")
        return pre_entry, {**stats, 'how': 'script', 'steps': len(script), 'health': state.health,
                           'actions': list(script), 'attempts': 1}
    kills = step.planned_kills()
    plan = [(source, kills, 'explorer')]
    if fights_dir is not None:
        if step.clear is not False:
            plan.append(('sparkle', kills, 'sparkle'))
        plan.append(('hearts', kills, 'explorer, hearts filled'))
    initial = Game(seed=0, states_dir=str(states_dir)).load(source, randomize_rng=False, fresh_room=False)
    left = step.treasure in ('refuse', 'skip') and not room_flags(initial, step.room) & FLAG_ITEM_TAKEN
    accept = step_accept(step, target, initial, rooms)

    def attempt(start: str, spec: dict, how: str, number: int) -> tuple:
        explorer = Explorer(step_config(step, start, route, rooms, fresh_rooms=False),
                            seed=WALK_SEED * 100000 + step.index * 100 + number, states_dir=str(states_dir),
                            exact_starts=True)
        result = explorer.explore(start, iterations, 25, patience, clips=clips, **spec)
        found = None
        if result.success:
            _, pre_entry = explorer.replay(result, capture_pre_entry=True)
            state = explorer.state
            if state.full_location != target.location:
                pre_entry, state = follow_to(explorer.snapshot(), target.location, states_dir)
            if pre_entry is not None and not (left and room_flags(state, step.room) & FLAG_ITEM_TAKEN) \
                    and accept.accepts(state):
                played = [Action.from_indices(*indices) for indices in result.actions]
                skips = [str(action) for action in played if action.kind == ActionKind.CLIP]
                found = (result.health, -number, pre_entry,
                         dict(steps=len(result.actions), health=result.health, ending=result.ending, how=how,
                              attempt=number, skips=skips))
        return result, found

    for start, spec, how in plan:
        try:
            if start == 'sparkle':
                start = sparkle_fight(source, None if step.clear is True else step.clear, fights_dir, states_dir,
                                      route)
            elif start == 'hearts':
                start = filled_source(source, os.path.join(fights_dir, 'hearts'), states_dir, route)
        except RuntimeError as error:
            stats[f'{how}_error'] = str(error)
            continue
        best = None
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            # Attempt 0 alone first (most rooms are crossed unhurt by it), then `parallel` at a time.
            for batch in [range(0, 1)] + [range(f, min(f + parallel, attempts)) for f in range(1, attempts, parallel)]:
                for result, found in pool.map(lambda n, s=start, p=spec, h=how: attempt(s, p, h, n), batch):
                    stats['env_steps'] += result.env_steps
                    stats['attempts'] += 1
                    stats['seconds'] += result.seconds
                    if not result.success:
                        stats.setdefault('failures', {}).update(dict(result.failures))
                    elif found is None:
                        failures = stats.setdefault('failures', {})
                        failures['refused'] = failures.get('refused', 0) + 1
                    if found is not None and (best is None or found[:2] > best[:2]):
                        best = found
                if best is not None and best[0] >= initial.health:
                    break
        if best is not None:
            stats.update(best[3])
            return best[2], stats
    return None, stats


def _walked_by() -> dict:
    """The commit the walk runs from, whether the tree has edits, and the console's timing (its record says so)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = os.popen(f"git -C {shlex.quote(root)} rev-parse HEAD").read().strip()
        dirty = bool(os.popen(f"git -C {shlex.quote(root)} status --porcelain --untracked-files=no").read().strip())
    except OSError:
        head, dirty = '', True
    return {'commit': head, 'dirty': dirty, 'timing': ZCORE_TIMING}


def _sha256(path: str) -> str:
    import hashlib    # pylint: disable=import-outside-toplevel
    with open(path, 'rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


def walk_boot(out: str, name: str = WALK_BOOT[0], delay: int = WALK_BOOT[1], route: Optional[str] = None) -> str:
    """Console power on, ``name`` registered, ``delay`` idle frames on the file-select screen, the game started
    (``Game.boot``: controller inputs alone, no memory written): ``<out>/boot/start.state``, the walk's first
    machine (the game start; the shared ``start.state`` is the base movie's and stays)."""
    game = Game(seed=0, route=route if route in native_routes() else None)
    game.boot(name, delay)
    path = os.path.join(out, 'boot', f'{START_STATE}.state')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    game.save_state_file(path)
    return path


def _stretch_parts(route: str) -> dict:
    """Each stretch's first clip-way step -> its plain way's steps (indices) and its rejoin (round 22)."""
    from ._native import route_stretches    # pylint: disable=import-outside-toplevel
    return {s['clips'][0]: (list(s['plain']), s['rejoin']) for s in route_stretches(route)}


def walk_record_v2(record: dict) -> dict:
    """A walk record in its current form (``walks`` by id, each door naming its walk): the first form (one walk,
    its power-on, commit, command and resumptions at the top level) moved into ``walks``."""
    if 'walks' in record:
        return record
    walk_id = record.pop('walk')
    this = {key: record.pop(key) for key in ('boot', 'commit', 'dirty', 'command', 'resumed') if key in record}
    for door in record['doors'].values():
        door.setdefault('walk', walk_id)
    return {'route': record.pop('route'), 'current': walk_id, **record, 'walks': {walk_id: this}}


def walk(route: str, out: str, iterations: int, patience: int, attempts: int = 6, start_step: int = 0,
         source: Optional[str] = None, last_step: Optional[int] = None, boot: tuple = WALK_BOOT,
         states_dir: str = STATES_DIR, command: Optional[str] = None, log: Callable = print,
         parallel: int = 3, segment: Optional[dict] = None, scripts: Optional[Dict[int, List[str]]] = None) -> tuple:
    """Walks ``route`` once from console power on (``walk_boot``), or from ``source``: a carried state of
    ``start_step`` from an earlier walk's ``<out>/carry`` (a resumption), or, with ``segment``, a segment's first
    machine (the lead, Nov 25: the legs and dungeons after the first walked in parallel, each from its start door's
    state checked against the route and set to it, ``segment`` saying what was checked and set), carrying the
    machine from door to door with no redraw, no fresh room and no refill: at every door of the clip way (and of each
    stretch's plain way, walked as a branch from the door where the ways part) it saves the pre-entry frame as the
    game holds it (``<out>/carry/<name>``) and the state file ``<out>/<name>``, the same bytes with Link's hearts
    filled to his containers (the one write: a run arrives hurt, this is the valid upper end, and a training load
    draws them anyway).  Every room is played by ``walk_crossing`` (the step's ``clear:`` kills, ``parallel``
    attempts at a time).  ``<out>/walk.json`` records the walk (``walks[<id>]``: the power-on or the segment's start,
    the commit, the command, each resumption) and every door's facts (``door_facts``), file hash and walk id;
    ``<out>/entry_states.json`` the manifest entries.  Returns (manifest entries, the first file not built or None)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, too-many-statements
    rooms, steps = route_rooms(route), route_steps(route)
    if any(s.clear is None for s in steps):
        raise ValueError(f"route {route} has steps without `clear:` (routes.yaml): the walk plays each step's kills")
    os.makedirs(os.path.join(out, 'carry'), exist_ok=True)
    record_path = os.path.join(out, WALK_RECORD)
    if os.path.exists(record_path):
        with open(record_path, encoding='utf-8') as file:
            record = walk_record_v2(json.load(file))
        if source is None or segment is not None:
            raise ValueError(f"{out} holds a walk already: resume it with --start-step and --source (a carried state)")
        this = record['walks'][record['current']]
        walked_on = this.get('timing', 'V1')
        if walked_on != ZCORE_TIMING:
            raise ValueError(f"{out} was walked on a {walked_on} console, this process's are {ZCORE_TIMING}")
        # A resumption at or after this one was on the abandoned branch.
        this['resumed'] = [r for r in this.get('resumed', []) if r['start_step'] < start_step]
        this['resumed'].append({'start_step': start_step, 'source': os.path.basename(source), **_walked_by(),
                                'command': command})
        # The doors after the resumption point belong to the abandoned branch: they go (file, carried state, manifest
        # entry), so the record holds one walk, every door descending from the next.
        stale = [name for name, door in record['doors'].items() if door['route_step'] > start_step]
        for name in stale:
            del record['doors'][name]
            for path in (os.path.join(out, name), os.path.join(out, 'carry', name)):
                if os.path.exists(path):
                    os.remove(path)
        manifest_path = os.path.join(out, MANIFEST)
        if stale and os.path.exists(manifest_path):
            with open(manifest_path, encoding='utf-8') as file:
                entries = [e for e in json.load(file) if e['file'] not in stale]
            write_json_atomic(manifest_path, entries, indent=1)
        write_json_atomic(record_path, record, indent=1)
    else:
        if source is not None and segment is None:
            raise ValueError("a walk starts at power on: --source resumes an earlier walk's --out (its walk.json)")
        walk_id = time.strftime('%y%m%d-%H%M%S') + (f"-s{start_step}" if segment is not None else '')
        start = {'segment': {**segment, 'start_step': start_step, 'source': os.path.basename(source),
                             'sha256': _sha256(source)}} if segment is not None else \
            {'boot': {'name': boot[0], 'delay': boot[1]}}
        record = {'route': route, 'current': walk_id, 'hearts': 'filled to the containers in each state file only',
                  'walks': {walk_id: {**start, **_walked_by(), 'command': command}}, 'doors': {}}
    if source is None:
        source = walk_boot(out, *boot, route=route)
    game = Game(seed=0, states_dir=str(states_dir), route=route)
    parts = _stretch_parts(route)
    way = [s for s in steps if s.way in (None, 'clips')]
    first = next(i for i, s in enumerate(way) if s.index >= start_step)
    crossings = [(step, target) for step, target in zip(way[first:], way[first + 1:])
                 if last_step is None or target.index <= last_step]
    manifest = []

    def door(step: RouteStep, target: RouteStep, at: str, clips: Optional[bool]) -> Optional[str]:
        started = time.time()
        pre_entry, stats = walk_crossing(step, target, at, route, rooms, iterations, patience, attempts, states_dir,
                                         clips, os.path.join(out, 'fights'), parallel,
                                         (scripts or {}).get(step.index))
        label = f"step {step.index} {step.level}:0x{step.room:02x} {step.entry}->{step.exit} clear {step.clear}"
        if pre_entry is None:
            log(f"{label} -> {walk_state_name(target)}: FAILED ({stats})")
            return None
        name = walk_state_name(target)
        carry, path = os.path.join(out, 'carry', name), os.path.join(out, name)
        state = game.restore(pre_entry)
        game.save_state_file(carry)
        facts = {**door_facts(game), 'bombs': state.bombs, 'keys': state.keys, 'rupees': state.purse}
        refill_hearts(game)
        game.save_state_file(path)
        loaded = game.load(path, randomize_rng=False, fresh_room=False)
        if loaded.full_location != target.location:
            raise RuntimeError(f"{path} loads into {loaded.full_location}, expected {target.location.as_tuple()}")
        entry = {'file': name, 'chain': WALK_CHAIN, 'route': route, 'route_step': target.index,
                 'from_step': step.index, 'specialist': target.specialist, 'level': target.level,
                 'room': f"0x{target.room:02x}", 'in_cave': target.in_cave, 'entry': target.entry,
                 'exit': target.exit, 'way': target.way, 'walk': record['current'], **stats}
        _merge_manifest(out, [entry], command)
        manifest.append(entry)
        record['doors'][name] = {'route_step': target.index, 'exit': target.exit, 'from_step': step.index,
                                 'how': stats['how'], 'walk': record['current'], 'clear': step.clear,
                                 'sha256': _sha256(path), **facts}
        write_json_atomic(record_path, record, indent=1)
        log(f"{label} -> {name}: {stats['how']}, {stats['steps']} steps, {stats['env_steps']} env steps, "
            f"{''.join(f'{skip}, ' for skip in stats.get('skips', ()))}"
            f"$524 {facts['spawn_cycle']}, drop cycle {facts['drop_cycle']}, hearts {facts['hearts']}, "
            f"{time.time() - started:.0f}s")
        return carry

    for crossed, (step, target) in enumerate(crossings):
        jobs.progress(crossed, len(crossings), 'steps', label='walk')
        if step.index in parts:        # a stretch's plain way: a branch from the door where the ways part
            plain, rejoin = parts[step.index]
            at = source
            for index, next_index in zip(plain, plain[1:] + [rejoin]):
                if next_index == rejoin:
                    break
                at = door(steps[index], steps[next_index], at, False)
                if at is None:
                    return manifest, walk_state_name(steps[next_index])
        source = door(step, target, source, None)
        if source is None:
            return manifest, walk_state_name(target)
    jobs.progress(len(crossings), len(crossings), 'steps', label='walk')
    return manifest, None


def _merge_manifest(out: str, manifest: List[dict], command: Optional[str] = None):
    """Adds ``manifest`` to ``<out>/entry_states.json`` (a rebuilt file replaces its old entry), with ``command``
    stamped on each new entry when given.  Holds an exclusive lock on ``<out>/entry_states.json.lock`` so
    concurrent ``build``/``path`` runs into one directory don't lose each other's entries, and replaces the file
    atomically."""
    if command is not None:
        for entry in manifest:
            entry['command'] = command
    path = os.path.join(out, MANIFEST)
    with open(path + '.lock', 'w', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = []
        if os.path.exists(path):
            with open(path, encoding='utf-8') as file:
                old = json.load(file)
        new_files = {entry['file'] for entry in manifest}
        merged = [entry for entry in old if entry['file'] not in new_files] + manifest
        write_json_atomic(path, sorted(merged, key=lambda e: (e['chain'], e['route_step'], e['file'])), indent=1)


def read_manifest(directory) -> Dict[str, dict]:
    """``<directory>/entry_states.json`` by file name (empty without one)."""
    path = os.path.join(directory, MANIFEST)
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as file:
        return {entry['file']: entry for entry in json.load(file)}


def route_step_index(route: str, location: MapLocation, entry: str, after: Optional[int] = None) -> Optional[int]:
    """Index of the first step of ``route`` in ``location`` entered from ``entry`` (N/S/E/W, cave, start); with
    ``after`` (the step a walk along the route comes from) the first after it, the next visit, when there is one."""
    matching = [s.index for s in route_steps(route) if s.entry == entry and s.location == location]
    return next((i for i in matching if after is None or i > after), matching[0] if matching else None)


def path_route_fields(route: Optional[str], level: int, room: int, entry: str, after: Optional[int] = None) -> dict:
    """Manifest fields for a path-built state: its step on ``route`` (``route_step``, the first after the step
    ``after`` the walk comes from: ``route_step_index``; -1 and ``off_route`` when the route doesn't enter that room
    from that side, or no route is given)."""
    index = route_step_index(route, MapLocation(level, room, False), entry, after) if route else None
    fields = {'route': route} if route else {}
    return {**fields, 'route_step': -1 if index is None else index, 'off_route': index is None}


def _manifest_step(out: str, source: str, states_dir: Optional[str] = None) -> Optional[int]:
    """The route step a manifest state sits on (``route_step``, else its off-route ``from_step``), or None.  Looks in
    ``<out>``'s manifest, then in ``states_dir``'s (where a source given by name comes from)."""
    name = os.path.basename(source)
    name = name if name.endswith('.state') else f'{name}.state'
    entry = read_manifest(out).get(name)
    if entry is None and states_dir is not None:
        entry = read_manifest(states_dir).get(name)
    if entry is None:
        return None
    return entry['route_step'] if entry['route_step'] >= 0 else entry.get('from_step')


def path_entry(current: MapLocation, target: MapLocation) -> str:
    """The routes.yaml entry side of ``target`` reached from ``current``: across the overworld/dungeon boundary
    ``cave`` (out of a dungeon onto the overworld) or ``S`` (into a dungeon's entrance room); within a level the side
    facing ``current``.  Raises ValueError for rooms of one level that aren't adjacent."""
    if target.level != current.level:
        return 'cave' if target.level == 0 else 'S'
    direction = target.get_direction_to(current)
    if direction == Direction.NONE:
        raise ValueError(f"{current.level}:0x{current.value:02x} and 0x{target.value:02x} are not adjacent rooms")
    return direction.name


PATH_BACKTRACKS = 3     # re-crossings of the previous room (new explore seed) when the next crossing fails


def build_path(source: str, rooms: List[MapLocation], chain: int, out: str, iterations: int, patience: int,
               log: Callable = print, route: Optional[str] = None, states_dir: str = STATES_DIR,
               command: Optional[str] = None) -> tuple:
    """Walks ``rooms`` in order from ``source`` (a state in the room before the first of them), writing each room's
    entry state.  Go-Explore only has to enter the next room, whatever the objective wants, so this works for rooms
    off a route (e.g. Dungeon 1's north rooms toward the bow) and for a route the objective doesn't follow.  With
    ``route``, manifest entries record their step on it (``path_route_fields``: the next step entering the room from
    that side after the step the walk comes from, whose visit names the file), and the explored env follows it where
    a step has Link's room, entry and progress (round 24: through a maze, whose loops end a try unless the objective
    leads through the sequence, as the 0x1b ``exit: maze`` step does); otherwise ``route_step: -1``.
    Off-route entries record ``from_step``, the route step they were reached from (for route-progress checks).
    The entry side is ``path_entry``'s (a dungeon's entrance room is entered S, the overworld out of a dungeon
    ``cave``).  Each written file's entry is merged into ``<out>/entry_states.json`` right away.

    Where Link enters a room decides which exits he can reach (the overworld tree mazes have separate lanes), so
    when a crossing fails, the previous room is crossed again with a new explore seed (up to ``PATH_BACKTRACKS``
    times) before giving up.  Returns (manifest entries, the files not built: empty when every room was entered)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    played = route if route in native_routes() else None
    game, room_info = Game(seed=chain, states_dir=str(states_dir), route=played), route_rooms(played)
    sources = [source]
    currents = [MapLocation(*game.load(source, fresh_room=True, seed=0).full_location)]
    route_list = route_steps(route) if route else []
    goals, route_fields, after = [], [], _manifest_step(out, source, states_dir)
    for current, target in zip(currents + list(rooms), rooms):
        entry = path_entry(current, target)
        fields = path_route_fields(route, target.level, target.value, entry, after)
        if fields['off_route'] and after is not None:
            fields['from_step'] = after
        visit = 1 if fields['off_route'] else route_list[fields['route_step']].visit
        goals.append(RouteStep(-1, target.level, target.value, False, entry, '?',
                               specialist_for(target.as_tuple(), played) or 'none', visit=visit,
                               namespace=route_namespace(route) if route in native_routes() else None))
        route_fields.append(fields)
        after = after if fields['off_route'] else fields['route_step']
    manifest: List[dict] = []
    retries = [0] * len(rooms)
    os.makedirs(out, exist_ok=True)
    i = 0
    while i < len(rooms):
        jobs.progress(i, len(rooms), 'rooms')
        target, current, goal = rooms[i], currents[i], goals[i]
        here_tag = specialist_for(current.as_tuple(), played) or 'none'
        exit_side = current.get_direction_to(target).name
        step = RouteStep(-1, current.level, current.value, False, '?', exit_side, here_tag)
        started = time.time()
        seed = chain + 1000 * retries[i]
        pre_entry, stats = cross_room(step, goal, sources[i], seed, iterations, patience, states_dir=states_dir,
                                      rooms=room_info, route=route or DEFAULT_ROUTE)
        label = f"[path] {current.level}:0x{current.value:02x} -> {goal.filename(chain)}"
        if pre_entry is None:
            if i > 0 and retries[i - 1] < PATH_BACKTRACKS:
                retries[i - 1] += 1
                log(f"{label}: FAILED after {stats['attempts']} attempts ({stats['env_steps']} env steps); "
                    f"re-crossing into 0x{rooms[i - 1].value:02x} with explore seed {chain + 1000 * retries[i - 1]}")
                i -= 1
                del sources[i + 1:], currents[i + 1:], manifest[i:]
                continue
            log(f"{label}: FAILED after {stats['attempts']} attempts ({stats['env_steps']} env steps)")
            break
        path = os.path.join(out, goal.filename(chain))
        write_entry_state(game, pre_entry, path, goal.location)
        fields = route_fields[i]
        entry = {'file': os.path.basename(path), 'chain': chain, 'from': sources[i],
                 'specialist': goal.specialist, 'level': goal.level, 'room': f"0x{goal.room:02x}", 'in_cave': False,
                 'entry': goal.entry, 'exit': None, 'alternate': False, **fields, **stats, 'explore_seed': seed}
        _merge_manifest(out, [entry], command)
        manifest.append(entry)
        log(f"{label}: {stats['steps']} steps, {stats['env_steps']} env steps, {time.time() - started:.0f}s")
        sources.append(path)
        currents.append(target)
        i += 1
    jobs.progress(len(manifest), len(rooms), 'rooms', force=True)
    failed = [goal.filename(chain) for goal in goals[len(manifest):]]
    if failed:
        log(f"[path] not built: {', '.join(failed)}")
    _write_build_record(out, command, manifest, failed)
    return manifest, failed


def install(staged: str, states_dir: str = STATES_DIR, partial: bool = False) -> List[str]:
    """Copies a staged build's states into ``states_dir`` (each through a temp file and ``os.replace``) and merges
    their manifest entries into its ``entry_states.json``.  Refuses a build without ``build.json`` (still running or
    killed) or one with failed steps unless ``partial``.  A walk's build (round 44: ``walk.json`` beside it) installs
    its record as ``<states dir>/<ns>_walk.json`` (a partial install of the same walk merges its doors) and, unless
    ``partial``, replaces the route's states: every other state file of its namespace and its manifest entry go (one
    state per door, all from one walk).  Returns the installed file names."""
    record_path = os.path.join(staged, BUILD_RECORD)
    if not os.path.exists(record_path):
        raise RuntimeError(f"{staged} has no {BUILD_RECORD}: the build is still running or was stopped")
    with open(record_path, encoding='utf-8') as file:
        record = json.load(file)
    if record['failed'] and not partial:
        raise RuntimeError(f"{staged}: the build failed at {', '.join(record['failed'])}; --partial installs the "
                           "states it wrote anyway")
    if os.path.exists(os.path.join(staged, WALK_RECORD)):
        _merged_walk(staged, states_dir)        # refused before a file is copied
    staged_manifest = read_manifest(staged)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(staged, '*.state')))
    os.makedirs(states_dir, exist_ok=True)
    for done, name in enumerate(names, 1):
        tmp = os.path.join(states_dir, f'.{name}.{os.getpid()}.tmp')
        shutil.copyfile(os.path.join(staged, name), tmp)
        os.replace(tmp, os.path.join(states_dir, name))
        jobs.progress(done, len(names), 'files')
    _merge_manifest(states_dir, [staged_manifest[name] for name in names if name in staged_manifest])
    if os.path.exists(os.path.join(staged, WALK_RECORD)):
        _install_walk(staged, states_dir, partial)
    return names


def walk_record_path(namespace: str, states_dir: str = STATES_DIR) -> str:
    """A walked route's record in the states dir (round 44): ``<states dir>/<ns>_walk.json``."""
    return os.path.join(states_dir, f'{namespace}_{WALK_RECORD}')


def read_walk_record(namespace: str, states_dir: str = STATES_DIR) -> Optional[dict]:
    """The installed walk record of a namespace, or None."""
    path = walk_record_path(namespace, states_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def _merged_walk(staged: str, states_dir: str) -> tuple:
    """A staged walk's record merged into the installed one (a door from this build replaces the door of that name; a
    walk no door names any more is dropped), and the doors whose name is no step of the route any more, left out of it.
    Refuses walks of two console timings: a route's states come from one real walk."""
    with open(os.path.join(staged, WALK_RECORD), encoding='utf-8') as file:
        walked = walk_record_v2(json.load(file))
    old = read_walk_record(route_namespace(walked['route']), states_dir)
    merged = walk_record_v2(old) if old is not None else {'route': walked['route'], 'walks': {}, 'doors': {}}
    merged['doors'].update(walked['doors'])
    steps = RouteIndex(walked['route']).by_name
    retired = sorted(name for name in merged['doors'] if state_label(name).rsplit('_', 1)[0] not in steps)
    for name in retired:
        del merged['doors'][name]
    merged['walks'].update(walked['walks'])
    used = {door['walk'] for door in merged['doors'].values()}
    merged['walks'] = {key: value for key, value in merged['walks'].items() if key in used}
    timings = {walk.get('timing', 'V1') for walk in merged['walks'].values()}
    if len(timings) > 1:
        raise RuntimeError(f"{staged}: the installed doors it leaves and its own were walked on consoles of two "
                           f"timings ({', '.join(sorted(timings))}): install the whole route's walk")
    merged.pop('current', None)
    merged['hearts'] = walked.get('hearts', merged.get('hearts'))
    return merged, retired


def _install_walk(staged: str, states_dir: str, partial: bool):
    """``install``'s part for a walk (round 44): its record merged into ``<ns>_walk.json`` (``_merged_walk``) and,
    unless ``partial``, the route's other states removed: what remains is one state per door, each from a walk the
    record names.  A door of an earlier walk whose name is no step of the route any more (2.0.3.0: ``pending_walk``'s
    ``retired``) leaves the record with its file and manifest entry, on a segment's install too."""
    merged, retired = _merged_walk(staged, states_dir)
    namespace = route_namespace(merged['route'])
    for name in retired:
        if os.path.exists(os.path.join(states_dir, name)):
            os.remove(os.path.join(states_dir, name))
    write_json_atomic(walk_record_path(namespace, states_dir), merged, indent=1)
    manifest_path = os.path.join(states_dir, MANIFEST)

    def keep_manifest(kept) -> None:
        if os.path.exists(manifest_path):
            with open(manifest_path, encoding='utf-8') as file:
                entries = json.load(file)
            write_json_atomic(manifest_path, [e for e in entries if kept(e['file'])], indent=1)

    if partial:
        keep_manifest(lambda name: name not in retired)
        return
    keep = set(merged['doors'])
    stale = sorted(p for p in glob.glob(os.path.join(states_dir, f'{namespace}_*.state'))
                   if os.path.basename(p) not in keep and state_namespace(state_label(p)) == namespace)
    for path in stale:
        os.remove(path)
    keep_manifest(lambda name: state_namespace(state_label(name)) != namespace or name in keep)


# --- audit ---

STATE_NAME = re.compile(r'^(?:[a-z][a-z0-9-]*_)?(\d)_([0-9a-f]{2})(n|s|e|w|c|r|cave)(?:_v([2-9]|[1-9]\d+))?_([0-2])$')
HEARTS_NEVER = 16                    # no route state (the owner), but where the route's own containers come to 16


def route_rooms(route: Optional[str]) -> dict:
    """game.yaml's rooms as ``route`` plays them (its own rooms over the others, phase X); a route the engine does
    not have (a test's) or None: the rooms every route plays alike."""
    return game_rooms(route if route in native_routes() else None)


def full_monster_counts() -> dict:
    """(level, room) -> monsters a fresh entry creates, from game.yaml (Zoras excluded).  Overworld caves have none of
    their own; an underworld cellar (in_cave, its own room id) has its Keese."""
    return {(level, room): sum(n for name, n in info['enemies'].items() if name not in NOT_ROOM_MONSTERS)
            for (level, room, in_cave), info in game_rooms().items() if not in_cave or level != 0}


def state_label(path: str) -> str:
    """'/x/1_44w_0.state' -> '1_44w_0'."""
    name = os.path.basename(str(path))
    return name[:-len('.state')] if name.endswith('.state') else name


def parse_state_name(label: str) -> Optional[tuple]:
    """'1_44w_0' -> (1, 0x44, 'w', 0, 1), '0_1be_v2_1' -> (0, 0x1b, 'e', 1, 2): (level, room, side, chain, visit);
    None unless the name is ``[<namespace>_]<level>_<room><entry>[_v<visit>]_<chain>`` with chain 0-2 and visit 2 or
    more (phase X: a route's start-state namespace before it, ``d3first_1_44w_0``, which ``state_namespace`` reads)."""
    match = STATE_NAME.match(label)
    if match is None:
        return None
    return int(match[1]), int(match[2], 16), match[3], int(match[5]), int(match[4] or 1)


def _named_room(label: str) -> Optional[tuple]:
    namespace = state_namespace(label)
    parts = (label[len(namespace) + 1:] if namespace else label).split('_')
    try:
        return int(parts[0]), int(parts[1][:2], 16)
    except (IndexError, ValueError):
        return None


def _known_namespace(label: str) -> bool:
    """A bare name, or one in the start-state namespace of a route of routes.yaml (phase X)."""
    namespace = state_namespace(label)
    return namespace is None or any(route_namespace(name) == namespace for name in native_routes())


WHIRLWIND_RELEASE_X = 0x80          # the whirlwind sets Link down here, facing E (asm:Whirlwind_Update_Full)
OBJ_TYPE, OBJ_WHIRLWIND = 0x34F, 0x2E   # object types by slot; the whirlwind's (`zelda::whirlwind::OBJ_WHIRLWIND`)
DOOR_COLUMN_X, SHUTTER_ENTRY_Y = 0x78, 0x5D     # a dungeon's N and S doors; Link's first Y past a shutting N door


def entry_side(state) -> str:
    """The side Link entered his room from, as a file name spells it (n/s/e/w, ``c`` out of a cave, cellar or
    level, ``r`` set down by the whirlwind, ``cave`` inside one), read at the first controllable frame: Link faces into
    the room from the edge he came through; coming out of a cave or cellar he faces S away from the top edge; the
    whirlwind brings him in from the W edge facing E, as a walk in from the W does, but with the whirlwind in the
    room (a built ``r`` state's first playable frame: X 0, carried for 87 more frames), and lets him go at X $80; a
    dock warp (the whirlwind over a raft dock: the game scrolls up from the level's stand-in room) sets him down
    facing N with the whirlwind still in the room, so on the overworld a whirlwind in the room facing E or N means
    ``r``. Through a dungeon's N door whose shutter closes behind him the game walks Link a square further in
    (6:0x39 from N: Y $5D on the door's column X $78, where an open doorway leaves him at $4D; round 27)."""
    level, _, in_cave = state.full_location
    if in_cave:
        return 'cave'
    link = state.link
    whirlwind_here = any(state.read(OBJ_TYPE + slot) == OBJ_WHIRLWIND for slot in range(1, 12))
    if level == 0 and ((link['direction'] == 'E' and (link['x'] == WHIRLWIND_RELEASE_X or whirlwind_here))
                       or (link['direction'] == 'N' and whirlwind_here)):
        return 'r'
    facing = {'E': 'w', 'W': 'e', 'N': 's'}.get(link['direction'])
    if facing is not None:
        return facing
    if link['direction'] == 'S':
        if level != 0 and link['x'] == DOOR_COLUMN_X and link['y'] <= SHUTTER_ENTRY_Y:
            return 'n'
        return 'n' if link['y'] <= (61 if level == 0 else 77) else 'c'
    return '?'


def route_hearts(route_step: int, route: str = DEFAULT_ROUTE) -> int:
    """Max hearts at route step ``route_step``: the start's plus one per heart-container room the route went
    through before it (bosses, the 0x2c cave)."""
    return RouteIndex(route).hearts(route_step)


class RouteIndex:
    """What the audit knows about the route: each state name's step (``<level>_<room><entry>[_v<visit>]`` of a route
    step or an alternate), the max hearts per step and the boss rooms."""

    def __init__(self, route: str = DEFAULT_ROUTE):
        self.route = route
        rooms = route_rooms(route)
        self.steps = route_steps(route)
        self.alternates = [alt for _, alt in alternate_steps(self.steps)]
        self.by_name: Dict[str, int] = {}
        for step in self.steps[1:] + self.alternates:
            self.by_name.setdefault(step.filename(0)[:-len('_0.state')], step.index)
        self._containers = [step for step in self.steps
                            if rooms[step.location.as_tuple()]['treasure'] == 'heart-container']
        self.max_hearts = BASE_HEARTS + len({s.location.as_tuple() for s in self._containers})
        self.boss_rooms = {step.location.as_tuple() for step in self.steps if step.specialist.startswith('boss-')}
        self._manifests: Dict[str, Dict[str, dict]] = {}
        self._pending: Dict[str, Dict[str, str]] = {}
        self._others: Dict[str, 'RouteIndex'] = {}

    def of_state(self, path: str) -> 'RouteIndex':
        """The index a state is audited by: this one, or (round 27) that of the route its manifest entry names when
        that is another route that extends this one (a scouting route's state, built with ``build --route``: on the
        default route its step does not exist, and a heart container before it would not be counted), or (phase X)
        that of the route whose start-state namespace the name is in (``d3first_3_7cs_0``: ``d3first``'s steps,
        hearts and boss rooms)."""
        entry = self.manifest_entry(path)
        name = entry.get('route') if entry else None
        namespace = state_namespace(state_label(path))
        own = route_namespace(self.route) if self.route in native_routes() else None
        if (not name or name not in native_routes()) and namespace != own:
            try:
                name = namespace_route(namespace)
            except ValueError:         # a namespace no route has: NAME (audit_state)
                return self
        if not name or name == self.route or name not in native_routes():
            return self
        if name not in self._others:
            self._others[name] = RouteIndex(name)
        return self._others[name]

    def hearts(self, route_step: int) -> int:
        """Max hearts at ``route_step``: one per heart-container room before it along the way it is on.  A stretch
        lists its clip way before its plain way, so a plain-way step counts the shared steps and the plain way's, not
        the clip way's (a heart room on both ways counts once either way); a clip-way or shared step counts the shared
        steps and the clip way's (both ways give the same hearts by the rejoin)."""
        way = self.steps[route_step].way if route_step < len(self.steps) else None
        ways = (None, way or 'clips')
        return BASE_HEARTS + len({s.location.as_tuple() for s in self._containers
                                  if s.index < route_step and s.way in ways})

    def manifest_entry(self, path: str) -> Optional[dict]:
        """The file's entry in its directory's manifest."""
        directory = os.path.dirname(os.path.abspath(path))
        if directory not in self._manifests:
            self._manifests[directory] = read_manifest(directory)
        return self._manifests[directory].get(os.path.basename(path))

    def pending(self, path: str) -> Optional[str]:
        """``'rebuild'`` or ``'retired'`` for a door of this route that waits for its next walk (``pending_walk``),
        else None."""
        directory = os.path.dirname(os.path.abspath(path))
        if directory not in self._pending:
            self._pending[directory] = pending_walk(self.route, directory, self)
        return self._pending[directory].get(os.path.basename(path))

    def step_of(self, path: str) -> Optional[int]:
        """The route step a state sits on: its manifest ``route_step`` (an off-route entry: the step after its
        ``from_step``), else the step its name spells, else None.  ``start`` is step 0.  A door that waits for the
        route's next walk (``pending``) sits on the step its name spells on the route as it stands (its records
        number the route it was walked on), a retired one on none."""
        label = state_label(path)
        if label == START_STATE:
            return 0
        pending = self.pending(path)
        if pending is not None:
            return self.by_name.get(label.rsplit('_', 1)[0]) if pending == 'rebuild' else None
        entry = self.manifest_entry(path)
        if entry is not None:
            if entry['route_step'] >= 0:
                return entry['route_step']
            if entry.get('from_step') is not None:
                return entry['from_step'] + 1
        return self.by_name.get(label.rsplit('_', 1)[0]) if parse_state_name(label) else None


def audit_state(game: Game, path: str, loads: int = 9, full: Optional[dict] = None,
                index: Optional[RouteIndex] = None, walked: Optional[bool] = None) -> dict:
    """Loads ``path`` ``loads`` times like training does; see module doc.  A walked state (round 44: ``walked`` not
    None, a route with its own start states) loads with its room memory as saved, as that route's tasks do
    (``fresh_rooms: false``): the room makes what real play left in it, so it is held to no full count (SHORT).
    ``format`` is the file's ``TFZSTATE`` version and ``watch`` the version of the watch it carries (None: none;
    ``_native.state_info``): a door's reset never reads it, a state inside a room starts with it."""
    # pylint: disable=too-many-locals, too-many-arguments, too-many-positional-arguments
    info = {}
    if os.path.isfile(path):
        with open(path, 'rb') as file:
            info = state_info(file.read())
    game.load(path, randomize_rng=False, controllable=True)
    pre_entry = is_pre_entry(game.read)
    layouts, counts, state = set(), set(), None
    for k in range(loads):
        state = game.load(path, fresh_room=walked is None, seed=k)
        monsters = sorted((e['x'], e['y']) for e in state.enemies
                          if not e['dying'] and e['name'] not in NOT_ROOM_MONSTERS)
        layouts.add(tuple(monsters))
        counts.add(len(monsters))
    level, room, in_cave = state.full_location
    full = full if full is not None else full_monster_counts()
    index = (index if index is not None else RouteIndex()).of_state(path)
    expected = 0 if in_cave and level == 0 else full.get((level, room))     # an overworld cave has no monsters
    label = state_label(path)
    parsed = parse_state_name(label)
    side = entry_side(state)
    route_step = index.step_of(path)
    boss_entry_ok = (tuple(state.full_location) not in index.boss_rooms or parsed is None
                     or label.rsplit('_', 1)[0] in index.by_name)
    return {'state': label, 'path': str(path), 'level': level, 'room': f"0x{room:02x}",
            'in_cave': in_cave, 'name_ok': label == START_STATE or (parsed is not None and _known_namespace(label)),
            'named_room_matches': _named_room(label) in (None, (level, room)),
            'entry': side, 'entry_matches': parsed is None or parsed[2] == side,
            'pre_entry': pre_entry, 'monsters_min': min(counts), 'monsters_max': max(counts),
            'full_count': expected, 'layouts': len(layouts),
            'full': walked is not None or expected is None or min(counts) >= expected,
            'health': state.health, 'hearts': state.max_health, 'route_step': route_step,
            'expected_hearts': None if route_step is None else index.hearts(route_step),
            'max_route_hearts': index.max_hearts, 'boss_entry_ok': boss_entry_ok,
            'triforce': state.triforce_pieces, 'format': info.get('version'), 'watch': info.get('watch'),
            'pending': index.pending(path)}


def audit(paths: List[str], loads: int = 9, states_dir: str = STATES_DIR, route: str = DEFAULT_ROUTE) -> List[dict]:
    """Audits many start states with one game (the states done are the job's progress)."""
    game, full, index = Game(seed=0, states_dir=str(states_dir)), full_monster_counts(), RouteIndex(route)
    records = {}
    rows = []
    for path in paths:
        walked = walked_state(path, records)
        row = audit_state(game, path, loads, full, index, walked)
        row['walked'] = walked
        rows.append(row)
        jobs.progress(len(rows), len(paths), 'states')
    return rows


def route_chains(route: str) -> tuple:
    """The chains a route's doors have states for: one (``WALK_CHAIN``) on a route with its own start states (round
    44: built by one real walk, ``walk``), 0-2 on a route of bare names (``d2first``, built by ``build``)."""
    return (WALK_CHAIN,) if route in native_routes() and route_namespace(route) else CHAINS


def walked_state(path: str, records: Optional[dict] = None) -> Optional[bool]:
    """Round 44: whether a state of a route with its own start states is its walk's (the walk record beside it,
    ``<ns>_walk.json``, lists it with these very bytes: ``sha256``); None for a bare name and the game start."""
    label = state_label(path)
    namespace = state_namespace(label) if label != START_STATE else None
    if namespace is None:
        return None
    records = {} if records is None else records
    key = (os.path.dirname(os.path.abspath(path)), namespace)
    if key not in records:
        records[key] = read_walk_record(namespace, key[0])
    door = (records[key] or {}).get('doors', {}).get(os.path.basename(path))
    return door is not None and door.get('sha256') == _sha256(path)


# The exit a door's step had when a walk record that holds no ``exit`` (walks before 2.0.3.0's review) made it, for a
# step that kept its number and changed its exit: ``pending_walk`` compares it as it compares a recorded one.  2.0.3.0
# (the review of route65): 0x38 from W, step 231 on d3first before and after the red ring's stretch left, went W -> S
# (into 0x48, the ring) and goes W -> N; its door's state is the same machine, but its curriculum track was explored
# to the old exit, and the walk from step 229 re-makes it with its exit recorded.
WALKED_EXITS = {'d3first': {'d3first_0_38w_v2': 'S'}}


def pending_walk(route: str, states_dir: str = STATES_DIR, index: Optional['RouteIndex'] = None) -> Dict[str, str]:
    """The doors of a walked route that wait for its next walk, by file name (2.0.3.0; the module doc): ``'rebuild'``
    where the walk record's ``route_step`` is not the step the route now gives the door's name (steps were added or
    removed before it since the walk: the machine that walk carried there is not the one the route brings), or where
    the exit the walk recorded for the door's step (``exit``; a record without one: ``WALKED_EXITS``) is not the step's
    exit now (its tracks were explored to the old one), or where the door comes at or after a door whose recorded
    crossing (``clear`` of its ``from_step``) is not the route's now (2.0.5.0, 1:0x44 crossed without its kills: every
    machine carried on from the old crossing holds its kills and the boomerang), ``'retired'`` where the name is no
    step of the route any more.  Empty for a route without a walk record, and once a walk of the route as it stands
    is installed.  ``index``: the route's ``RouteIndex``."""
    namespace = route_namespace(route) if route in native_routes() else None
    record = read_walk_record(namespace, states_dir) if namespace else None
    if record is None:
        return {}
    index = RouteIndex(route) if index is None else index
    legacy = WALKED_EXITS.get(route, {})
    doors = walk_record_v2(record)['doors']

    def crossing_changed(door: dict) -> bool:
        step, clear = door.get('from_step'), door.get('clear')
        if step is None or not 0 <= step < len(index.steps):
            return False
        now = index.steps[step].clear
        return clear != now or type(clear) is not type(now)

    changed = [door['route_step'] for door in doors.values() if crossing_changed(door)]
    first_changed = min(changed, default=None)
    pending = {}
    for name, door in doors.items():
        label = state_label(name).rsplit('_', 1)[0]
        step = index.by_name.get(label)
        walked_exit = door.get('exit', legacy.get(label))
        if step is None:
            pending[name] = 'retired'
        elif step != door['route_step'] or (walked_exit is not None and walked_exit != index.steps[step].exit) \
                or (first_changed is not None and door['route_step'] >= first_changed):
            pending[name] = 'rebuild'
    return pending


def audit_problems(row: dict) -> List[str]:
    """A row's problems (see the module doc).  Saving after entry only matters in a room that spawns monsters (the
    game-start base state, for one, has no room entry before it; a room game.yaml has no monster count for is not
    flagged).  A door that waits for the route's next walk has that one flag: what else differs (its hearts, its
    step) is what the walk rebuilds."""
    if row.get('pending'):
        return ['PENDING-WALK' if row['pending'] == 'rebuild' else 'RETIRED']
    hearts, expected = row['hearts'], row.get('expected_hearts')
    bad_hearts = ((hearts >= HEARTS_NEVER and hearts != expected) or hearts > row.get('max_route_hearts', HEARTS_NEVER)
                  or (expected is not None and hearts != expected))
    return [p for p, bad in (('NAME', not row.get('name_ok', True)),
                             ('MISNAMED', not row['named_room_matches']),
                             ('ENTRY', not row.get('entry_matches', True)),
                             ('POST-ENTRY', not row['pre_entry'] and (row['full_count'] or 0) > 0),
                             ('SHORT', not row['full']),
                             ('HEARTS', bad_hearts),
                             ('HP', 'health' in row and row['health'] != hearts),
                             ('OFFROUTE', 'route_step' in row and row['route_step'] is None),
                             ('BOSS-ENTRY', not row.get('boss_entry_ok', True)),
                             ('UNWALKED', row.get('walked') is False)) if bad]


def configured_states(states_dir: str) -> set:
    """The state files some task draws: the families' base tasks' (the bare names and the states of the routes marked
    ``default_states``, routes.yaml) and those of each route's own tasks (``specialists/<route>/<family>.yaml``),
    which alone draw the states of a route that keeps them to the tasks naming it (the 100% route's ``hundred_*``:
    the doors into the rooms only it plays are named by no family's file)."""
    from pathlib import Path                    # pylint: disable=import-outside-toplevel
    from .paths import SPECIALISTS_DIR          # pylint: disable=import-outside-toplevel
    tasks = [load_specialist(name) for name in list_specialists()]
    for route in native_routes():
        own = sorted(path for path in (Path(SPECIALISTS_DIR) / route).glob('*.yaml') if not path.name.startswith('_'))
        tasks += [load_specialist(str(path)) for path in own]
    return {os.path.basename(p) for task in tasks for p in task.resolve_start_states(str(states_dir))}


def directory_problems(states_dir: str, route=DEFAULT_ROUTE) -> List[str]:
    """Whole-directory problems: ``MISSING <file>`` for a step of ``route`` (a name or a list of them; or an
    alternate) without a state for one of its chains (``route_chains``: 0-2, one on a walked route), ``ORPHAN <file>``
    for a state no task's ``start_states`` matches (``configured_states``: the families' and each route's own tasks),
    ``WALK-RECORD <ns>`` for a route with its own start states without its walk record or one naming no commit or
    power-on."""
    routes = [route] if isinstance(route, str) else list(route)
    present = {os.path.basename(p) for p in glob.glob(os.path.join(states_dir, '*.state'))}
    wanted, records = [], []
    for name in routes:
        index = RouteIndex(name)
        wanted += sorted({step.filename(chain) for step in index.steps[1:] + index.alternates
                          for chain in route_chains(name)})
        namespace = route_namespace(name) if name in native_routes() else None
        if namespace:
            record = read_walk_record(namespace, states_dir)
            walks = walk_record_v2(record)['walks'] if record is not None else {}
            if not walks or any(not w.get('commit') or ('delay' not in w.get('boot', {}) and 'segment' not in w)
                                for w in walks.values()):
                records.append(f"WALK-RECORD {namespace}: {walk_record_path(namespace, states_dir)} is missing or "
                               "names a walk with no commit or no start (power-on or segment)")
    configured = configured_states(states_dir)
    return (records + [f"MISSING {name}" for name in wanted if name not in present]
            + [f"ORPHAN {name}" for name in sorted(present - configured)])


def audited_routes(paths: List[str], route: Optional[str]) -> List[str]:
    """The routes a whole-directory audit lists MISSING states of: ``route`` when given, else the default route and
    (phase X) every route with a start-state namespace whose states are among ``paths``."""
    if route is not None:
        return [route]
    namespaces = sorted({ns for ns in (state_namespace(state_label(p)) for p in paths) if ns})
    return [DEFAULT_ROUTE] + [namespace_route(ns) for ns in namespaces]


def format_audit(rows: List[dict]) -> str:
    """One line per state (its file's format at the end: ``v7+watch`` a ``TFZSTATE`` 7 file with the watch beside the
    machine, ``v6`` the machine alone); problems are flagged at the end of the line."""
    lines = []
    for r in rows:
        problems = audit_problems(r)
        expected = r.get('expected_hearts')
        hearts = f"hearts {r['hearts']:4.1f}" + ('' if expected is None else f"/{expected}")
        watch = '+watch' if r.get('watch') is not None else ''
        version = '' if r.get('format') is None else f"  v{r['format']}{watch}"
        lines.append(f"{r['state']:14} L{r['level']}:{r['room'][2:]}{':cave' if r['in_cave'] else '     '} "
                     f"monsters {r['monsters_min']}-{r['monsters_max']}/{r['full_count']}  layouts {r['layouts']:2}  "
                     f"{hearts}  triforce {r['triforce']}{version}  {' '.join(problems)}")
    return '\n'.join(lines)


def _state_glob(pattern: str, states_dir) -> str:
    """A ``--states`` glob: a path as given, a bare name under the states dir."""
    if os.sep in pattern or pattern.endswith('.state'):
        return pattern if os.sep in pattern else os.path.join(states_dir, pattern)
    return os.path.join(states_dir, f'{pattern}.state')


def default_out() -> str:
    """A fresh staging directory for ``start``/``build``/``path``: ``target/entry-states/<yymmdd-HHMMSS>``."""
    return str(STAGING_ROOT / time.strftime('%y%m%d-%H%M%S'))


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser."""
    parser = argparse.ArgumentParser(prog='python -m triforce.entry_states', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    out_help = "staging directory (default target/entry-states/<yymmdd-HHMMSS>; `install` puts it in the states dir)"
    start_parser = sub.add_parser('start', help="write start.state from the base movie (first controllable frame)")
    start_parser.add_argument('--out', default=None, help=out_help)
    chain_parser = sub.add_parser('build', help="generate pre-entry states along the route")
    chain_parser.add_argument('--chains', default=','.join(map(str, CHAINS)),
                              help="chain ids, comma-separated (one thread each; default 0,1,2)")
    chain_parser.add_argument('--iterations', type=int, default=3000, help="Go-Explore iterations per attempt")
    chain_parser.add_argument('--patience', type=int, default=200)
    chain_parser.add_argument('--out', default=None, help=out_help)
    chain_parser.add_argument('--start-step', type=int, default=0, help="route step index to start from")
    chain_parser.add_argument('--source', default=START_STATE,
                              help="entry state of --start-step (default: 'start'); '{chain}' in it is each chain's id")
    chain_parser.add_argument('--route', default=DEFAULT_ROUTE, help="routes.yaml route to play")
    chain_parser.add_argument('--attempts', type=int, default=3, help="explorer attempts per room (seeds)")
    chain_parser.add_argument('--last-step', type=int, default=None,
                              help="the last route step whose entry state is written (default: the route's end)")
    chain_parser.add_argument('--skip-fights', default=None, metavar='L:0xRR:ENTRY,...',
                              help="cross these steps' rooms with their fight skipped by the game's own death state "
                                   "(round 24: fights beyond the explorer); the states after are marked fight_skipped")
    path_parser = sub.add_parser('path', help="entry states for rooms off the route, entered in order from --source")
    path_parser.add_argument('--source', required=True, help="a state in the room before the first of --rooms")
    path_parser.add_argument('--rooms', required=True, help="comma-separated rooms, e.g. 1:0x33,1:0x23,1:0x22")
    path_parser.add_argument('--chain', type=int, default=2, help="chain id in the file names (and explore seed)")
    path_parser.add_argument('--iterations', type=int, default=3000)
    path_parser.add_argument('--patience', type=int, default=200)
    path_parser.add_argument('--out', default=None, help=out_help)
    path_parser.add_argument('--route', default=DEFAULT_ROUTE,
                             help="routes.yaml route the rooms belong to (manifest step; the explored objective "
                                  "follows its steps where Link's progress matches, e.g. through a maze)")
    walk_parser = sub.add_parser('walk', help="round 44: one state per door of a route by real play from console "
                                              "power on, the machine carried from door to door (no redraw)")
    walk_parser.add_argument('--route', required=True, help="routes.yaml route (every step needs `clear:`)")
    walk_parser.add_argument('--iterations', type=int, default=3000, help="Go-Explore iterations per attempt")
    walk_parser.add_argument('--patience', type=int, default=200)
    walk_parser.add_argument('--attempts', type=int, default=6, help="explorer attempts per room (seeds)")
    walk_parser.add_argument('--parallel', type=int, default=3,
                             help="attempts run at a time (threads); each batch ends the room once a way costs Link "
                                  "no heart, so the batch size is part of what the walk did (the record keeps it)")
    walk_parser.add_argument('--out', default=None, help=out_help)
    walk_parser.add_argument('--delay', type=int, default=WALK_BOOT[1],
                             help="idle frames on the file-select screen at power on (default: the corpus's "
                                  "golden-d3first-51-networks)")
    walk_parser.add_argument('--start-step', type=int, default=0,
                             help="resume: the route step --source is the carried pre-entry state of")
    walk_parser.add_argument('--source', default=None,
                             help="resume: a state of an earlier walk's --out/carry; with --segment: the segment's "
                                  "first machine")
    walk_parser.add_argument('--segment', default=None,
                             help="a new walk from --source at --start-step: the JSON of its start's checks "
                                  "(scripts/experiments/r44_segments.py start), kept in the record")
    walk_parser.add_argument('--last-step', type=int, default=None,
                             help="the last route step whose entry state is written (default: the route's end)")
    walk_parser.add_argument('--script', action='append', default=[], metavar='STEP=FILE',
                             help="play route step STEP by the actions in FILE (a JSON list of option texts) instead of "
                                  "the explorer: a way the explorer does not find (round 44: 9x61's block clip)")
    install_parser = sub.add_parser('install', help="copy a finished staged build into the states dir")
    install_parser.add_argument('staged', help="the build's --out directory")
    install_parser.add_argument('--partial', action='store_true', help="install a build that failed part-way")
    install_parser.add_argument('--to', default=None, metavar='DIR',
                                help="install there instead of the states dir (states of a route that isn't "
                                     "trained yet live in a subfolder of it, e.g. triforce/states/<route>: no "
                                     "specialist's start_states sees them)")
    audit_parser = sub.add_parser('audit', help="check start states (default: every state in the states dir)")
    which = audit_parser.add_mutually_exclusive_group()
    which.add_argument('--dir', default=None, help="audit every state in this directory (default: the states dir)")
    which.add_argument('--specialist', action='append', default=None, help="audit this specialist's start states")
    which.add_argument('--states', action='append', default=None, help="savestate glob(s)")
    audit_parser.add_argument('--loads', type=int, default=9)
    audit_parser.add_argument('--route', default=None,
                              help="audit this route's states only (its start-state namespace's; --states globs "
                                   "without one are looked for in it) and list its MISSING ones (default: every "
                                   f"state, each by its namespace's route; MISSING of {DEFAULT_ROUTE} and of every "
                                   "route with states)")
    audit_parser.add_argument('--output', default=None, help="also write the rows as JSON")
    idle_parser = sub.add_parser('idle', help="write the power-on idle states (the file-select screen after 2000, "
                                              "4000, ..., 130000 idle frames)")
    idle_parser.add_argument('--out', default=None, help="directory (default <states dir>/power_on)")
    return parser


def main(argv=None):
    """Command line; returns the exit status."""
    args = build_parser().parse_args(argv)
    states_dir = str(STATES_DIR)
    command = shlex.join(['python', '-m', 'triforce.entry_states', *(sys.argv[1:] if argv is None else argv)])

    if args.command == 'start':
        print(f"wrote {write_start_state(args.out or default_out())}")
        return 0
    jobs.require_job()      # exploring, auditing and copying many states: a job

    if args.command == 'idle':
        for path in write_idle_states(args.out):
            print(path)
        return 0

    if args.command == 'install':
        target = args.to or states_dir
        names = install(args.staged, target, args.partial)
        print(f"installed {len(names)} states into {target}")
        return 0

    if args.command == 'walk':
        out = args.out or default_out()
        segment = None
        if args.segment:
            with open(args.segment, encoding='utf-8') as file:
                segment = json.load(file)
        scripts = {}
        for item in args.script:
            index, path = item.split('=', 1)
            with open(path, encoding='utf-8') as file:
                scripts[int(index)] = json.load(file)
        manifest, failed = walk(args.route, out, args.iterations, args.patience, args.attempts, args.start_step,
                                args.source, args.last_step, (WALK_BOOT[0], args.delay), states_dir=states_dir,
                                command=command, log=lambda text: print(text, flush=True), parallel=args.parallel,
                                segment=segment, scripts=scripts)
        _write_build_record(out, command, manifest, [failed] if failed else [])
        print(f"{len(manifest)} walked states in {out}")
        if failed:
            print(f"FAILED: not walked from {failed}")
            return 1
        return 0

    if args.command in ('path', 'build'):
        if route_chains(args.route) == (WALK_CHAIN,):
            print(f"{args.route} has its own start states, one per door, all from one real walk from power on "
                  f"(round 44): `python -m triforce.entry_states walk --route {args.route}`; `{args.command}` "
                  "redraws each room and would mix states no walk made", file=sys.stderr)
            return 2
        out = args.out or default_out()
        # Phase X: a bare --source on a route with a start-state namespace is that route's state (os.sep: a path).
        if os.sep not in args.source:
            args.source = route_state(args.route, args.source)
        if args.command == 'path':
            rooms = [MapLocation(int(level), int(room, 16), False)
                     for level, room in (text.split(':') for text in args.rooms.split(','))]
            manifest, failed = build_path(args.source, rooms, args.chain, out, args.iterations, args.patience,
                                          route=args.route, states_dir=states_dir, command=command)
        else:
            skip = {(int(level), int(room, 16), entry) for level, room, entry in
                    (text.split(':') for text in args.skip_fights.split(','))} if args.skip_fights else None
            manifest, failed = build([int(c) for c in args.chains.split(',')], out, args.iterations, args.patience,
                                     args.start_step, args.source, states_dir=states_dir, command=command,
                                     route=args.route, skip_fights=skip, attempts=args.attempts,
                                     last_step=args.last_step)
        print(f"{len(manifest)} entry states in {out}")
        if failed:
            print(f"FAILED: not rebuilt from {', '.join(failed)}")
            return 1
        return 0

    whole = None
    namespace = route_namespace(args.route) if args.route else None
    if args.states:
        patterns = [namespaced(namespace, p) if args.route and os.sep not in p and not state_namespace(p) else p
                    for p in args.states]
        paths = sorted({p for pattern in patterns for p in glob.glob(_state_glob(pattern, states_dir))})
    elif args.specialist:
        paths = sorted({p for name in args.specialist for p in load_specialist(name).resolve_start_states(states_dir)})
    else:
        whole = args.dir or states_dir
        paths = sorted(glob.glob(os.path.join(whole, '*.state')))
    if args.route and not args.states:     # phase X: one route's states (the game start is every route's)
        paths = [p for p in paths if state_namespace(state_label(p)) == namespace]
    rows = audit(paths, args.loads, states_dir=states_dir, route=args.route or DEFAULT_ROUTE)
    print(format_audit(rows))
    extra = directory_problems(whole, audited_routes(paths, args.route)) if whole is not None else []
    for line in extra:
        print(line)
    bad = [r for r in rows if audit_problems(r)]
    print(f"{len(rows)} states, {len(bad)} with problems" + (f", {len(extra)} directory problems" if whole else ''))
    if args.output:
        write_json_atomic(args.output, rows, indent=1)
    return 1 if bad or extra else 0


if __name__ == '__main__':
    sys.exit(main())
