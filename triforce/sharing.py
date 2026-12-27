"""Which steps of a route another route's teachers may play (the owner, Dec 25, "The two networks", answer 1,
docs/decisions.md): a teacher is shared at a route step "only where the kit, the entry and the exit (and what the step
is there for) are the same", the kit being "the items in Link's hands at the door, ignoring how many
bombs/keys/hearts".

    python -m triforce.sharing [--route hundred] [--teachers d3first] [--states-dir DIR] [--walk DIR] [--json]

Each step of ``--route`` is paired with a step of ``--teachers`` in the same room, and with that step's team slot
(``family@route``, ``family@route:late`` past the route's ``own_models_until``), only where all of these are the same;
every one that is not is named, with both sides' values:

- ``family``: the routes.yaml ``specialist:`` of the two steps (a teacher is a family's);
- ``entry``, ``exit``, ``treasure`` (the step's treasure rule), ``clear`` (what the plan leaves alive);
- ``objective``: the step's ``waypoint:``, what it expects of a visit (``zelda::goals::step_goals``), ``carriers:
  fight``, ``drops: first`` and ``retreat:``;
- ``rules``: the step's own ``bombs:``, ``sword:``, ``arrows:``, ``carriers:`` and ``banked_kills:`` (what its mask
  and its room's refill are);
- ``kit``: the items Link holds at the step's door (``KIT``), read from each route's walked state of that door: a step
  no walk has reached, and a step of a stretch's plain way (never walked), has no known kit and is paired with nothing;
- ``route rules``: what the two routes' routes.yaml say of the room beside the step: ``bomb_rules:`` (its lists, a
  budget's cap, ``min_enemies``, the general switches), the ``macros:`` and ``cheats:`` that reach the step;
- ``room data``: the routes' own game.yaml entries of the room (``routes: [NAME]``);
- ``room``: the room as the walk finds it, from the walk record's door facts (a cave's or a cellar's, which it does not
  record, from the state itself): its doors opened, its item taken, its kill state (an overworld room: its secret
  found, its item taken) and the kills banked in it.

Never compared, and listed beside a pairing where they differ: how many heart containers, keys, bombs and rupees Link
holds, and the bomb and rupee reserves in force.
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from . import store
from ._native import Game, own_models_until, route_bomb_needs, route_namespace, route_stretches
from ._native import route_steps as native_route_steps
from .entry_states import START_STATE, WALK_RECORD, read_walk_record, room_flags
from .paths import STATES_DIR
from .registry import MAIN_ROUTE, route_policy
from .route_tasks import burn_entrances

# The items a state's kit is: the inventory bytes that say what Link can do (`zelda::vars::Var` names), each by its
# value (the sword's grade, the candle's colour, the potion's, the letter shown or not).
KIT = ('sword', 'bow', 'arrows', 'candle', 'whistle', 'food', 'potion', 'magic_rod', 'book', 'raft', 'step_ladder',
       'magic_key', 'power_bracelet', 'letter', 'ring', 'regular_boomerang', 'magic_boomerang', 'magic_shield')
# A step's routes.yaml keys compared (as `_native.route_steps` names them), by the difference each is reported as.
STEP_KEYS = {'family': ('specialist',), 'entry': ('entry',), 'exit': ('exit',), 'treasure': ('treasure',),
             'clear': ('clear',), 'objective': ('waypoint', 'goals', 'carrier_fight', 'drops', 'retreat'),
             'rules': ('bombs', 'sword', 'arrows', 'carriers', 'banked_kills')}
# The room lists and general switches of routes.yaml's `bomb_rules:` that change a room's mask or objective (a room's
# floor and a budget's are counts, as the reserves).
RULE_ROOMS = ('wall_only', 'wall_first_rooms', 'wall_fight_rooms', 'tenth_off')
RULE_SWITCHES = ('fights_only', 'treasure_wall_only', 'carrier_targets')
# The order differences are listed in.
NAMES = ('family', 'entry', 'exit', 'treasure', 'objective', 'clear', 'rules', 'route rules', 'room data', 'kit', 'room')
# The reserves in force at a step (a step without one keeps the last): never compared, listed.
RESERVES = ('bomb_reserve', 'rupee_reserve')
# A room's flag byte (asm:RoomFlags_Get) without what a visit alone sets or a count: a dungeon room's doors opened
# (`$0F`), item taken (`$10`) and kill state (`$C0`), not its visited bit (`$20`); an overworld room's secret found
# (`$80`) and item taken (`$10`), not its kill count (`$07`).
DUNGEON_FLAGS = 0xDF
OVERWORLD_FLAGS = 0x90


@dataclass(frozen=True)
class Door:
    """What a walk found at a step's door: the kit Link holds, the room as he finds it (None: the game start, which
    has no room before it), and the counts no pairing reads."""
    kit: dict
    room: Optional[dict]
    counts: dict


@dataclass(frozen=True)
class Difference:
    """One thing that is not the same: its name (``NAMES``), what differs, the step's value and the teacher's step's."""
    name: str
    what: str
    ours: object
    theirs: object

    def text(self) -> str:
        """``kit (bow): 0 / 1``."""
        return f"{self.name}{f' ({self.what})' if self.what and self.what != self.name else ''}: " \
               f"{_show(self.ours)} / {_show(self.theirs)}"


@dataclass(frozen=True)
class Pairing:
    """A step of the route and the teachers' step it is paired with (``slot``: the team slot that plays it there), or
    the nearest of the teachers' steps in the room and every difference from it (``slot`` None; ``teacher`` None: the
    teachers' route never enters the room)."""
    step: dict
    teacher: Optional[dict]
    slot: Optional[str]
    differences: List[Difference] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def shared(self) -> bool:
        """The teachers' step's network may play this step."""
        return self.slot is not None


def _same(ours, theirs) -> bool:
    """Equal and of one type: ``clear: 1`` (one kill) is not ``clear: true`` (every monster)."""
    return type(ours) is type(theirs) and ours == theirs


def _show(value) -> str:
    if value is None:
        return 'none'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (list, tuple)):
        return '+'.join(str(v) for v in value) or 'none'
    return str(value)


def room_text(step: dict) -> str:
    """``3x4b from S``, ``ox2f cave from S``: the owner's name of the step's room and the side entered."""
    return f"{store.room_tag(step['level'], step['room'])}{' cave' if step['in_cave'] else ''} from {step['entry']}"


def kit_of(var) -> dict:
    """The kit a state holds: ``var`` reads a named RAM variable (``GameState.var``)."""
    return {name: var(name) for name in KIT}


def room_found(step: dict, facts: dict) -> Optional[dict]:
    """The room as a walk found it at its door (``entry_states.door_facts`` of the walk's record): the flags that say
    what Link finds, and the kills banked in a dungeon room. None: the facts name no flags."""
    flags = facts.get('pending_flags')
    if flags is None:
        return None
    mask = DUNGEON_FLAGS if step['level'] else OVERWORLD_FLAGS
    found = {'flags': f"${flags & mask:02x}"}
    if step['level'] and not step['in_cave']:
        found['banked kills'] = facts.get('level_kill_counts', {}).get(f"0x{step['room']:02x}", 0)
    return found


def walked_doors(route: str, states_dir: str = STATES_DIR, staged: Optional[str] = None) -> Dict[int, Door]:
    """The doors of ``route`` a walk reached, by route step: the installed walk's (``<states dir>/<ns>_walk.json`` and
    its states), or with ``staged`` a walk's staging folder (``entry_states walk --out``: ``walk.json`` and its
    states); plus the game start for a first step entered from ``start``.  A route without a walk has none but that.
    The two ways of a stretch part at one door (their first steps: the same room entered from the same side), so the
    door a walk has for one way's first step is the other's too."""
    steps = native_route_steps(route)
    namespace = route_namespace(route)
    if staged is not None:
        with open(os.path.join(staged, WALK_RECORD), encoding='utf-8') as file:
            record = json.load(file)
        folder = staged
    else:
        record = read_walk_record(namespace, states_dir) if namespace else None
        folder = states_dir
    doors: Dict[int, Door] = {}
    game = Game(seed=0, states_dir=states_dir)

    def load(path: str) -> dict:
        game.load(os.path.abspath(path), randomize_rng=False, fresh_room=False)
        return kit_of(game.state.var)

    def found_at(step: dict, facts: dict) -> Optional[dict]:
        """``room_found``, a cave's or cellar's flags read from the loaded state: the walk records an edge's alone."""
        if facts.get('pending_flags') is None:
            facts = {**facts, 'pending_flags': room_flags(game.state, step['room'])}
        return room_found(step, facts)

    start = os.path.join(states_dir, f'{START_STATE}.state')
    if steps and steps[0]['entry'] == START_STATE and os.path.exists(start):
        doors[0] = Door(load(start), None, {})
    for name, facts in (record or {}).get('doors', {}).items():
        index = facts['route_step']
        if index >= len(steps):
            raise ValueError(f"{route}: the walk's door {name} is route step {index}, and the route has {len(steps)}")
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            raise ValueError(f"{route}: the walk's record names {name}, which {folder} does not hold")
        counts = {'heart containers': (facts['hearts'][0] >> 4) + 1, 'keys': facts.get('keys'),
                  'bombs': facts.get('bombs'), 'rupees': facts.get('rupees')}
        kit = load(path)
        doors[index] = Door(kit, found_at(steps[index], facts), counts)
    for stretch in route_stretches(route):
        first = [way[0] for way in (stretch['clips'], stretch['plain']) if way]
        known = [index for index in first if index in doors]
        for index in first:
            if index not in doors and known:
                doors[index] = doors[known[0]]
    return doors


def surroundings(route: str) -> Callable[[dict], Dict[str, dict]]:
    """What ``route``'s data says of a step's room beside the step itself, by the name of the difference: its ``route
    rules`` and its own ``room data`` (the module doc)."""
    folder = Path(__file__).parent
    tables = yaml.safe_load((folder / 'routes.yaml').read_text(encoding='utf-8'))
    rules, macros, cheats = ((tables.get(name) or {}).get(route) or {} for name in ('bomb_rules', 'macros', 'cheats'))

    def place(entry: dict, room: str) -> tuple:
        return entry['level'], int(str(entry[room]), 16), bool(entry.get('in_cave'))

    listed = {name: {place(room, 'room'): room for room in rules.get(name) or ()}
              for name in (*RULE_ROOMS, 'min_enemies', 'bomb_budgets')}
    whirlwinds = {place(room, 'room') for room in macros.get('whirlwinds') or ()}
    own = {place(entry, 'location'): {key: value for key, value in entry.items() if key not in ('routes', 'specialist')}
           for entry in yaml.safe_load((folder / 'game.yaml').read_text(encoding='utf-8'))['rooms']
           if route in (entry.get('routes') or ())}

    def of(step: dict) -> Dict[str, dict]:
        at = step['level'], step['room'], step['in_cave']
        found = {name: at in listed[name] for name in RULE_ROOMS}
        found['min_enemies'] = listed['min_enemies'].get(at, {}).get('count')
        found['bomb cap'] = listed['bomb_budgets'].get(at, {}).get('cap')
        if step['level']:
            found.update({name: bool(rules.get(name)) for name in RULE_SWITCHES})
        if step['exit'] == 'recorder':
            found.update({'whirlwind macro': at in whirlwinds,
                          **{name: bool(macros.get(name)) for name in ('unaided_docks', 'whirlwind_spots')}})
        if at == (9, 0x42, False):
            found['ganon_opening'] = bool(macros.get('ganon_opening'))
        if step['exit'] == 'cave' and at[:2] in burn_entrances():
            found['blue_candle'] = bool(cheats.get('blue_candle'))
        return {'route rules': found, 'room data': own.get(at, {})}

    return of


def differences(step: dict, door: Optional[Door], teacher: dict, teacher_door: Optional[Door],
                around: Optional[Dict[str, dict]] = None, teacher_around: Optional[Dict[str, dict]] = None
                ) -> List[Difference]:
    """Everything that keeps the teachers' step ``teacher`` from playing ``step`` (both in one room), in ``NAMES``'
    order; none: its network may. ``around`` / ``teacher_around``: the two routes' ``surroundings`` of the room."""
    def unlike(name: str, ours: dict, theirs: dict) -> List[Difference]:
        return [Difference(name, key, ours.get(key), theirs.get(key))
                for key in sorted(set(ours) | set(theirs)) if ours.get(key) != theirs.get(key)]

    found = []
    for name in NAMES:
        for key in STEP_KEYS.get(name, ()):
            if not _same(step[key], teacher[key]):
                found.append(Difference(name, key if name in ('objective', 'rules') else name, step[key], teacher[key]))
        if name == 'kit':
            if door is None or teacher_door is None:
                found.append(Difference('kit', 'kit', 'not walked' if door is None else 'walked',
                                        'not walked' if teacher_door is None else 'walked'))
            else:
                found.extend(Difference('kit', item, door.kit[item], teacher_door.kit[item])
                             for item in KIT if door.kit[item] != teacher_door.kit[item])
        if name in ('route rules', 'room data'):
            found.extend(unlike(name, (around or {}).get(name, {}), (teacher_around or {}).get(name, {})))
        if name == 'room' and door is not None and teacher_door is not None:
            found.extend(unlike(name, door.room or {}, teacher_door.room or {}))
    return found


def reserves(route: str, steps: List[dict]) -> List[dict]:
    """The reserves in force at each step of ``route``: a step's own, else the last one set before it in the file's
    order (the route starts at 0); the bombs' of a route whose numbers follow its need, that need's."""
    needs = route_bomb_needs(route)
    held = {key: 0 for key in RESERVES}
    out = []
    for step in steps:
        held = {key: held[key] if step[key] is None else step[key] for key in RESERVES}
        out.append(held if needs is None else {**held, 'bomb_reserve': needs[step['index']]['reserve']})
    return out


def _notes(index: int, door: Optional[Door], held: List[dict], teacher: dict, teacher_door: Optional[Door],
           teacher_held: List[dict]) -> List[str]:
    notes = [f"{key.replace('_', ' ')} {held[index][key]} / {teacher_held[teacher['index']][key]}"
             for key in RESERVES if held[index][key] != teacher_held[teacher['index']][key]]
    if door is not None and teacher_door is not None:
        notes += [f"{key} {door.counts[key]} / {teacher_door.counts[key]}" for key in door.counts
                  if key in teacher_door.counts and door.counts[key] != teacher_door.counts[key]]
    return notes


def pair(route: str, teachers: str = MAIN_ROUTE, states_dir: str = STATES_DIR, staged: Optional[str] = None,
         doors: Optional[Dict[int, Door]] = None, teacher_doors: Optional[Dict[int, Door]] = None) -> List[Pairing]:
    """Each step of ``route`` with the step of ``teachers`` whose network may play it, or what keeps the nearest of
    the teachers' steps in its room from it (the fewest kinds of difference, then the fewest differences; the earliest
    of equals).  ``doors`` / ``teacher_doors``: the walked doors when the caller has them (default: read, ``staged``
    for ``route``'s)."""
    steps, teacher_steps = native_route_steps(route), native_route_steps(teachers)
    doors = walked_doors(route, states_dir, staged) if doors is None else doors
    teacher_doors = walked_doors(teachers, states_dir) if teacher_doors is None else teacher_doors
    held, teacher_held = reserves(route, steps), reserves(teachers, teacher_steps)
    around, teacher_around = surroundings(route), surroundings(teachers)
    until = own_models_until(teachers)
    rooms: Dict[tuple, List[dict]] = {}
    for teacher in teacher_steps:
        rooms.setdefault((teacher['level'], teacher['room'], teacher['in_cave']), []).append(teacher)
    pairings = []
    for step in steps:
        door = doors.get(step['index'])
        best = None
        for teacher in rooms.get((step['level'], step['room'], step['in_cave']), ()):
            found = differences(step, door, teacher, teacher_doors.get(teacher['index']), around(step),
                                teacher_around(teacher))
            rank = (len({d.name for d in found}), len(found))
            if best is None or rank < best[2]:
                best = (teacher, found, rank)
        if best is None:
            pairings.append(Pairing(step, None, None))
            continue
        teacher, found, _ = best
        slot = None
        if not found:
            late = until is not None and teacher['index'] >= until
            slot = route_policy(teacher['specialist'], teachers) + (store.SLOT_LATE if late else '')
        pairings.append(Pairing(step, teacher, slot, found, _notes(
            step['index'], door, held, teacher, teacher_doors.get(teacher['index']), teacher_held)))
    return pairings


def refusal_text(pairing: Pairing, teachers: str) -> str:
    """Why a step is its own route's: the room the teachers' route never enters, or every difference."""
    if pairing.teacher is None:
        return f"{teachers} never enters the room"
    return '; '.join(d.text() for d in pairing.differences)


def summary(pairings: List[Pairing]) -> dict:
    """How many steps are shared, and how many each difference keeps apart (a step counts once for each name)."""
    by_name = {name: 0 for name in ('room never entered',) + NAMES}
    for pairing in pairings:
        if pairing.teacher is None:
            by_name['room never entered'] += 1
        for name in {d.name for d in pairing.differences}:
            by_name[name] += 1
    return {'steps': len(pairings), 'shared': sum(p.shared for p in pairings),
            'own': sum(not p.shared for p in pairings), 'kept apart by': {k: v for k, v in by_name.items() if v}}


def report(pairings: List[Pairing], route: str, teachers: str) -> str:
    """The table: one line a step, shared ones with their slot, the rest with what differs (the step's / the
    teachers' step's)."""
    lines = [f"{route} against {teachers}'s teachers: a step is shared where the family, entry, exit, treasure rule, "
             "objective, clear, step rules, kit at the door and the room as found are the same (counts never read)", '',
             f"| {route} step | Room | {teachers} step | Teacher | What differs ({route} / {teachers}) | "
             "Counts and reserves that differ, not read |", '|---:|---|---:|---|---|---|']
    for pairing in pairings:
        step, teacher = pairing.step, pairing.teacher
        way = f" ({step['way']})" if step['way'] else ''
        lines.append(f"| {step['index']}{way} | {room_text(step)} | {'' if teacher is None else teacher['index']} | "
                     f"{pairing.slot or 'its own'} | {'' if pairing.shared else refusal_text(pairing, teachers)} | "
                     f"{', '.join(pairing.notes)} |")
    counts = summary(pairings)
    apart = ', '.join(f"{name} {count}" for name, count in counts['kept apart by'].items())
    lines += ['', f"{counts['steps']} steps: {counts['shared']} shared, {counts['own']} its own"
              + (f" (kept apart by, a step counted under each: {apart})" if apart else '')]
    return '\n'.join(lines)


def as_json(pairings: List[Pairing]) -> dict:
    """The pairings as data: each step's index, room, the teachers' step and slot (None: its own), its differences
    (name, what, the step's value, the teachers') and notes; and the summary."""
    return {'summary': summary(pairings),
            'steps': [{'index': p.step['index'], 'room': room_text(p.step), 'way': p.step['way'],
                       'teacher_step': None if p.teacher is None else p.teacher['index'], 'slot': p.slot,
                       'differences': [[d.name, d.what, d.ours, d.theirs] for d in p.differences], 'notes': p.notes}
                      for p in pairings]}


def main(argv=None) -> int:
    """``python -m triforce.sharing``."""
    parser = argparse.ArgumentParser(prog='python -m triforce.sharing', description=__doc__.split('\n\n', 1)[0])
    parser.add_argument('--route', default='hundred',
                        help="the route whose steps are asked about (default hundred)")
    parser.add_argument('--teachers', default=MAIN_ROUTE,
                        help=f"the route whose teachers would play them (default {MAIN_ROUTE})")
    parser.add_argument('--states-dir', default=STATES_DIR, help="the start states and the installed walk records")
    parser.add_argument('--walk', default=None, metavar='DIR',
                        help="read --route's walk from this staging folder (entry_states walk --out) instead of the "
                             "installed one")
    parser.add_argument('--json', action='store_true', help="the pairings as JSON")
    args = parser.parse_args(argv)
    try:
        pairings = pair(args.route, args.teachers, args.states_dir, args.walk)
    except (OSError, ValueError) as error:
        print(f"triforce.sharing: error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(as_json(pairings), indent=1) if args.json else report(pairings, args.route, args.teachers))
    return 0


if __name__ == '__main__':
    sys.exit(main())
