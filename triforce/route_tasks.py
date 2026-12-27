"""The 100% route's own task files, written from its steps (the lead, Dec 25: "the states' home").

    python -m triforce.route_tasks [--route hundred] [--base d3first] [--check]

A route with its own start states that is not a default of every task (routes.yaml: no ``default_states``) is drawn
only by the tasks that name it in ``state_routes``. ``--route``'s are ``specialists/<route>/<family>.yaml``, one for
every family its steps name, and this writes them all, each:

- ``extends:`` the same family's task of ``--base`` (``specialists/<base>/<family>.yaml``), so a change to a family
  reaches both routes, and a chain of the route reads the switches the base route's teachers trained with
  (``env::config::CHAIN_FROM_ROUTE_TASK``, ``TRAINED_FROM_ROUTE_TASK``);
- ``state_routes: [<route>]``: its own states alone;
- ``rooms:`` the base task's rooms as far as the route's own map tags them with the family, and beyond those the rooms
  of the route's steps and any other its own game.yaml entries (``routes: [<route>]``) give the family; ``start_states:`` the base task's globs
  of the rooms a walk of the route enters and one for each such room they do not cover;
- ``items: {wand: true}``: the magic wand in the swing (docs/wand-action.md), offered once Link holds the rod. Its
  swings, like every other, are on the base task's settled pay (trial T7, Dec 26: paid by their damage, he was 4 to 5
  seconds slower over Level 7's Goriya doors and threw more bombs);
- ``candle: true`` beside it where the route burns a tree in a room of the family (a step out by the ``cave`` of a room
  whose game.yaml entrance is ``how: burn``) and the base task leaves the candle off: ``d3first`` burns only 0x6d's;
- ``arrivals_from:`` the relay's model (``ARRIVALS``): the shares of real hearts, bombs and harvested arrivals are the
  base task's, drawn from the route's own table and harvest. The doors of the plain way, which no clip game enters, are
  declared by the table (``provenance.mapping.unfitted``). ``inputs.check_route_tables`` refuses a training of a task
  whose route has no arrival table. ``HARVESTED``'s families, whose base task draws no harvested arrivals, draw them here;
- ``curriculum.untracked``: the doors trained without a track (``UNTRACKED``, with the reason); ``curriculum.enabled`` where only
  this route needs tracks (``CURRICULUM``), and ``curriculum.stuck`` where a stage of its tracks was refused (``STUCK``);
- the heart price is the base task's (and that of ``HEART_PRICED``'s families), from the route's own table (``triforce/heart_value.<namespace>.json``: flat, 1.0 a
  heart everywhere, until the route's own network has games to fit it from).

Run it after any change to the route's steps or own rooms; ``--check`` writes nothing and exits 1 if a file would
change (``tests/test_inputs.py`` holds the folder to it). It reads the loaded data, and the loader refuses a new room
of the route's own that no task lists yet: add the room its message names to that task's ``rooms:`` by hand first, then
run this.
"""
import argparse
import fnmatch
import os
import re
import sys
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Dict

import yaml

from . import _native
from .paths import SPECIALISTS_DIR
from .specialist import load_specialist

ROUTE, BASE = 'hundred', 'd3first'
# Whose games the route's arrivals are: the relay's (``triforce.relay``), 2.0.6.1's network from power on to Zelda.
ARRIVALS = 'relay-2.0.6.1'
# The start doors without a curriculum track, by family (`*`: every door of it), and why. Tracks were searched for the
# doors any%'s one network lost on the relay, their families' others, and the rooms where the group's own any% teacher fails though
# the one network doesn't (8x7d, 8x2e, 5x24, 2x3f; trials of Dec 27).
PASSED = "any%'s one network got through on the relay"
UNTRACKED: Dict[str, Dict[str, str]] = {
    **{family: {'*': PASSED} for family in (
        'boss-aquamentus', 'boss-dodongo', 'boss-gleeok', 'dodongo-crossing', 'equipment-room',
        'ganon', 'gibdo', 'lanmola', 'like-like', 'moldorm', 'ow-boulder', 'ow-ghini', 'ow-lynel', 'ow-start', 'pols-voice',
        'vire', 'wallmaster', 'zol')},
    'boss-digdogger': dict.fromkeys(('7_1cw', '7_39s'), PASSED),
    'boss-gohma': {'6_1cs': PASSED},
    'boss-manhandla': dict.fromkeys(('3_4dw', '8_6es'), PASSED),
    'ow-tektite': dict.fromkeys(('0_0cc', '0_0ccave', '0_0ce', '0_0ds', '0_2cc', '0_2ccave', '0_2ce', '0_74c', '0_74e', '0_74r',
                                 '0_76e', '0_79c', '0_7aw'), "a walk or a single clip from the door, as in d3first's task"),
    'goriya': dict.fromkeys(('1_23s', '1_23w', '1_44w', '2_1es', '2_5es'), PASSED),
    'trap-room': dict.fromkeys(('1_22c', '1_22e', '3_4cs', '3_5aw', '4_11s', '6_48s'), PASSED)}
# The families whose curriculum is off in the base task and on here, and why.
CURRICULUM = {'ow-tektite': "on for 0x1e, which any% leaves another way: 3% of the relay's games left it E from N"}
# The families with tracks some stage of which the probe refused (docs/preflight/tracks-hundred.md): a track whose stage is won too
# seldom is given up, the rule of experiments/r44/stuck.
STUCK, STUCK_RULE = ('ow-leever', 'ow-moblin', 'ow-peahat', 'ow-tektite', 'ow-zora'), '{episodes: 300, success: 0.05}'
# The families whose base task draws no harvested arrivals though the route has its own, and the share they get here (the
# generation's).
HARVESTED = {'wallmaster': 0.5}
# A `start_states` glob of one room's door states (`3_4b*_[0-9]`); anything else (`start`) is kept as it is.
ROOM_GLOB = re.compile(r'\d_[0-9a-f]{2}')
# The families whose hearts this route prices though the base route's task doesn't, and why; the price is the base's own
# (``specialists/<base>/_heart_price.yaml``).
HEART_PRICED = {'boss-gohma': "8x1e's Blue Gohma costs the relay 3.5 hearts a visit, for want of which the rooms behind it are lost"}


def room_text(room) -> str:
    """``(level, room, in_cave)`` as a task's ``rooms:`` writes it."""
    level, value, cave = room
    return f"({level}, 0x{value:02x}{', cave' if cave else ''})"


def room_glob(room) -> str:
    """The ``start_states`` glob of a room's states (its cave's or cellar's are named after the room too)."""
    level, value, _ = room
    return f"{level}_{value:02x}*_[0-9]"


def families(route: str = ROUTE) -> list:
    """The families ``route``'s steps name, sorted."""
    return sorted({step['specialist'] for step in _native.route_steps(route)})


def own_rooms(route: str, base: str, family: str) -> tuple:
    """``(kept, own)``: the rooms of ``base``'s task of ``family`` that ``route``'s own map tags with the family, as
    written there; and beyond them the rooms of ``route``'s steps of the family and those no step enters that its own
    game.yaml entries tag with it (0:0x4e: a game walks in by mistake), as sorted ``(level, room, in_cave)``."""
    theirs = load_specialist(os.path.join(SPECIALISTS_DIR, base, f'{family}.yaml')).to_dict()
    kept = [room for room in theirs['rooms'] if _native.specialist_for(room, route) == family]
    listed = {room.replace(' ', '') for room in kept}
    played = {(step['level'], step['room'], step['in_cave']) for step in _native.route_steps(route)
              if step['specialist'] == family}
    played |= {(entry['level'], int(entry['location'], 16), bool(entry.get('in_cave'))) for entry in map_entries()
               if entry.get('routes') == [route] and entry.get('specialist') == family}
    return kept, [room for room in sorted(played) if room_text(room).replace(' ', '') not in listed]


def walked_rooms(route: str, family: str) -> list:
    """The rooms of ``route``'s steps of ``family``, sorted: a walk (``entry_states walk``) enters every one, the
    rooms of a stretch's plain way as a branch, so the route has start states of each."""
    return sorted({(step['level'], step['room'], step['in_cave']) for step in _native.route_steps(route)
                   if step['specialist'] == family})


def covers(glob: str, room) -> bool:
    """Whether a ``start_states`` glob matches the door states of ``room``."""
    return fnmatch.fnmatch(f"{room[0]}_{room[1]:02x}x_0", glob)


@lru_cache(maxsize=1)
def map_entries() -> list:
    """game.yaml's room entries as written, a route's own among them."""
    with open(Path(__file__).with_name('game.yaml'), encoding='utf-8') as file:
        return yaml.safe_load(file)['rooms']


@lru_cache(maxsize=1)
def burn_entrances() -> frozenset:
    """The rooms with a tree over their cave, ``(level, room)`` (game.yaml's entrances of ``how: burn``)."""
    return frozenset((entry['level'], int(entry['location'], 16)) for entry in map_entries()
                     if (entry.get('entrance') or {}).get('how') == 'burn')


def burned_trees(route: str) -> Dict[tuple, str]:
    """The overworld rooms whose tree ``route`` burns on its way, ``(level, room)`` -> the family of the step: a step
    that leaves by the ``cave`` of a room in ``burn_entrances``."""
    return {(step['level'], step['room']): step['specialist'] for step in _native.route_steps(route)
            if step['exit'] == 'cave' and not step['in_cave'] and (step['level'], step['room']) in burn_entrances()}


def render(family: str, route: str = ROUTE, base: str = BASE) -> str:
    """The text of ``specialists/<route>/<family>.yaml``."""
    theirs = load_specialist(os.path.join(SPECIALISTS_DIR, base, f'{family}.yaml')).to_dict()
    kept, own = own_rooms(route, base, family)
    walked = walked_rooms(route, family)
    comment = (f"{family}@{route}: the family's task for the 100% route: {base}'s task of the family "
               f"(specialists/{base}/{family}.yaml, so a change to the family reaches both routes) on this route's "
               "own start states")
    if own:
        comment += (f", with the rooms only this route plays: {', '.join(room_text(room) for room in own)} "
                    f"(game.yaml's `routes: [{route}]` entries tag them)")
    comment += (". Its arrivals are the relay's (docs/routes/hundred.md); the launcher refuses a training of it without "
                "the route's arrival table (inputs.check_route_tables). Written with every other family the route plays by `python -m "
                "triforce.route_tasks`: change the route, then run it again.")
    lines = textwrap.wrap(comment, 118, initial_indent='# ', subsequent_indent='# ', break_long_words=False,
                          break_on_hyphens=False)
    lines += [f"extends: ../{base}/{family}.yaml", f"state_routes: [{route}]"]
    rooms = kept + [room_text(room) for room in own]
    # The start states: the base task's globs of the rooms a walk of this route enters (and what is no room's glob:
    # the game start), and one for each such room none of them covers (a room only this route plays; a room of the
    # family the base route never starts in, as the coast's 0x3e). A glob of a room this route never enters would
    # match no state of its namespace for ever, and `inputs.check_start_states` refuses a glob that matches nothing.
    globs = [glob for glob in theirs.get('start_states') or []
             if not ROOM_GLOB.match(glob) or any(covers(glob, room) for room in walked)]
    globs += dict.fromkeys(room_glob(room) for room in walked if not any(covers(glob, room) for glob in globs))
    if rooms != list(theirs['rooms']):
        lines.append("rooms: [" + ', '.join(f"'{room}'" for room in rooms) + "]")
    if globs != list(theirs.get('start_states') or []):
        lines.append("start_states: [" + ', '.join(f"'{glob}'" for glob in globs) + "]")
    burns = family in burned_trees(route).values() and not (theirs.get('items') or {}).get('candle')
    lines.append("items: {candle: true, wand: true}   # the trees this route burns are this family's rooms" if burns
                 else "items: {wand: true}")
    namespace = _native.route_namespace(route)
    lines += [f"# The hearts and bombs of triforce/chain_hp.{namespace}.json and the harvested arrivals (the draws are {base}'s).",
              f"arrivals_from: {ARRIVALS}",
              "# This route buys the two bigger bomb bags: the even share draws up to the bag he has at the door (8, 12, 16).",
              "ram_randomization: {bombs_to_bag: true}"]
    if family in HARVESTED:
        lines += [f"# {base}'s task draws none: its teachers were trained before a harvest was split by room.",
                  f"harvested_fraction: {HARVESTED[family]}"]
    if family in HEART_PRICED:
        price = yaml.safe_load(open(os.path.join(SPECIALISTS_DIR, base, '_heart_price.yaml'), encoding='utf-8'))['reward']['heart_value']
        lines += ["reward:", f"  # {HEART_PRICED[family]}.",
                  "  heart_value: {" + ', '.join(f"{key}: {str(value).lower()}" for key, value in price.items()) + "}"]
    curriculum = theirs.get('curriculum') or {}
    if curriculum.get('phase_starts') or family in UNTRACKED or family in CURRICULUM or family in STUCK:
        lines.append("curriculum:")
    if family in CURRICULUM:
        lines += [f"  # {CURRICULUM[family]}.", "  enabled: true"]
    if family in STUCK:
        lines += ["  # A track whose stage he wins under 5% of the time is given up: the probe refused stages of this route's.",
                  f"  stuck: {STUCK_RULE}"]
    if curriculum.get('phase_starts'):
        lines += [f"  # {base}'s phase starts are moments of its own doors and games; its teacher, which this route's goes on from,",
                  "  # has practised them.", "  phase_starts: 0"]
    if curriculum.get('phase_kinds'):
        lines.append("  phase_kinds: []")
    if family in UNTRACKED:
        reasons = UNTRACKED[family]
        doors: Dict[str, list] = {}
        for door, why in reasons.items():
            doors.setdefault(why, []).append('every door' if door == '*' else door)
        lines += textwrap.wrap("No track, so trained from the door alone: " + '; '.join(f"{', '.join(named)}: {why}" for why, named in doors.items()) + ".",
                               116, initial_indent='  # ', subsequent_indent='  # ', break_long_words=False, break_on_hyphens=False)
        lines.append("  untracked: [" + ', '.join(f"'{namespace}_*'" if door == '*' else f"'{namespace}_{door}_[0-9]'" for door in reasons) + "]")
    return '\n'.join(lines) + '\n'


def tasks(route: str = ROUTE, base: str = BASE) -> Dict[str, str]:
    """Every task file of ``route`` by path, as it should read."""
    return {os.path.join(SPECIALISTS_DIR, route, f'{family}.yaml'): render(family, route, base)
            for family in families(route)}


def stale(route: str = ROUTE, base: str = BASE) -> list:
    """What differs between ``specialists/<route>/`` and ``tasks``: a path to write, or a file no family has."""
    wanted = tasks(route, base)
    differing = []
    for path, text in wanted.items():
        if not os.path.exists(path) or open(path, encoding='utf-8').read() != text:
            differing.append(path)
    folder = os.path.join(SPECIALISTS_DIR, route)
    present = {os.path.join(folder, name) for name in os.listdir(folder)} if os.path.isdir(folder) else set()
    return differing + sorted(present - set(wanted))


def main(argv=None) -> int:
    """``python -m triforce.route_tasks``."""
    parser = argparse.ArgumentParser(prog='python -m triforce.route_tasks', description=__doc__.split('\n\n', 1)[0])
    parser.add_argument('--route', default=ROUTE, help=f"the route whose task files are written (default {ROUTE})")
    parser.add_argument('--base', default=BASE, help=f"the route whose tasks they extend (default {BASE})")
    parser.add_argument('--check', action='store_true', help="write nothing; exit 1 if a file would change")
    args = parser.parse_args(argv)
    if _native.route_namespace(args.route) is None:
        parser.error(f"{args.route} has no start states of its own (routes.yaml `states:`): its tasks are every "
                     f"family's")
    differing = stale(args.route, args.base)
    wanted = tasks(args.route, args.base)
    for path in differing:
        if path not in wanted:
            print(f"{path}: no family of {args.route}'s steps: remove it")
        elif args.check:
            print(f"{path}: would change")
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as file:
                file.write(wanted[path])
            print(f"{path}: written")
    print(f"{args.route}: {len(wanted)} task files, {len(differing)} {'differ' if args.check else 'changed'}")
    return 1 if differing and (args.check or any(path not in wanted for path in differing)) else 0


if __name__ == '__main__':
    sys.exit(main())
