"""Round 40 (Route40): the fresh generation's d3first, its key and bomb ledger, and its start states set to it.

    python scripts/experiments/r40_route.py steps            # the route's steps (index, room, entry, exit, keys)
    python scripts/experiments/r40_route.py ledger           # every key event and locked door; the bomb ledger
    python scripts/experiments/r40_route.py check            # every d3first state against the ledger (no write)
    python scripts/experiments/r40_route.py patch            # set the states that differ to it (a queued job)

The ledgers are computed from the route data (``_native.route_steps('d3first')`` on the clip way, the route's
game.yaml rooms ``_native.game_rooms('d3first')``), not written by hand: a key is taken where a step's room holds one
(game.yaml ``treasure: key``) and the step takes its treasure (not ``skip``/``refuse``/``clear``), the first time; a key
door costs one the first time the route passes it from either side (asm:Door_TouchKey, asm:RoomFlags_SetDoorOpened),
but for Dungeon 1's 0x73 N, which the door trick opens for nothing (round 31, asm:Door_SetEnteringDoorwayOpened). The
key events are checked against round 39's list (``r39_keys.py``, cross-checked with 1000-run records), changed by
round 40: 3:0x6b's key left, the Moldorm's (2:0x3e) taken, 9:0x56's kept; by 2.0.2.0: 9:0x61's left on both passes; by
2.0.3.0 (no red ring, no heart at 0x47: 17 steps fewer from step 231 on) the same events at Dungeon 9's new step
numbers, 9:0x16's N key door now on its one visit, W -> N.

The bomb ledger is a run with no drop: a room's bombs (game.yaml ``treasure: bombs``, four) are taken the first time a
step takes its treasure while Link holds fewer than 8 (``bomb_rules: treasure_below: 8``); every bomb wall or rock wall
the route leaves through costs one, cheated when the bag is empty; the fights that use bombs as a weapon (the weapon
rooms, a step's ``bomb_reserve: 0``) are listed with what Link brings and spend nothing here (what they spend is play).
3:0x5b's first pass adds the first Red Darknut's drop where it falls (the cycle at 0: 41%, asm:Drop_GroupRates).
A room of ``bomb_rules: wall_first_rooms`` on its wall step bombs the wall first and then takes its four whenever
taking them first would overflow the bag (5 or more held; round 40, the owner's ordering: 3:0x5b's last pass in with 8,
out with 8); the last table puts that case beside the run with no drop and beside 2.0.0.6's floor judged on entering
(in with 8 the last pass crossed and left its four).

``check``/``patch`` read each state's keys (``$66E`` asm:InvKeys) and the kill counters (``$52A`` WorldKillCycle,
``$50`` HelpDropCount, ``$627`` WorldKillCount): a state at step N holds the count after step N - 1, and every state
before 3:0x5b's first pass holds no kill (the route's walk kills nothing before it).  ``patch`` loads each state at its
action boundary (a load and save without a write gives the same file), writes what differs, saves it, and notes the
change in its manifest entry (``keys``, ``kills``, as ``r39_keys.py`` did)."""
import argparse
import json
import os
import sys

ROUTE = 'd3first'
KEYS, CYCLE, HELP, STREAK = 0x66E, 0x52A, 0x50, 0x627
BAG = 8
FREE_DOORS = {(1, 0x73, 'N')}        # the door trick (round 31): 1:0x73's N key door opens with no key
OPPOSITE = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}
# Round 39's key events (r39_keys.py: step -> room, change), with round 40's changes: the route's ledger must match.
# 2.0.3.0: Dungeon 9's five are renumbered (246, 249, 262, 266, 268 before the ring stretch and 0x47 left the route).
R39 = {7: ('3:0x7b', 1), 8: ('3:0x6b', 1), 10: ('3:0x4b', 0), 12: ('3:0x49', 1), 17: ('3:0x59', -1),
       33: ('4:0x51', 1), 35: ('4:0x40', 1), 36: ('4:0x30', -1), 41: ('4:0x31', -1), 48: ('4:0x01', 1),
       65: ('1:0x53', 1), 67: ('1:0x33', 0), 68: ('1:0x23', 0), 74: ('1:0x43', -1), 76: ('1:0x45', 0),
       96: ('2:0x7e', 1), 99: ('2:0x4e', 1), 100: ('2:0x3e', 0), 127: ('5:0x06', -1), 135: ('5:0x66', 1),
       140: ('5:0x27', 0), 142: ('5:0x25', -1), 163: ('7:0x38', -1), 165: ('7:0x18', -1), 170: ('7:0x1b', -1),
       197: ('6:0x79', -1), 200: ('6:0x58', 1), 204: ('6:0x29', 1), 209: ('6:0x2d', 1), 210: ('6:0x2c', -1),
       221: ('8:0x5e', 1), 222: ('8:0x4e', -1), 240: ('9:0x56', 1), 243: ('9:0x14', -1), 245: ('9:0x16', -1),
       249: ('9:0x63', -1), 251: ('9:0x61', 1)}
R40 = {8: ('3:0x6b', 0), 100: ('2:0x3e', 1), 251: ('9:0x61', 0)}


def name(level, room, in_cave=False):
    return f"{level}:{room:#04x}" + (' cellar' if in_cave and level else ' cave' if in_cave else '')


def route(way='clips'):
    """The route's steps on one way (the clip way unless named), with each step's route index."""
    from triforce._native import route_steps  # pylint: disable=import-outside-toplevel
    return [s for s in route_steps(ROUTE) if s['way'] in (None, way)]


def raw_rooms():
    """game.yaml's base room entries by (level, room, in_cave): the keys `game_rooms` leaves out."""
    import yaml  # pylint: disable=import-outside-toplevel
    from triforce.paths import ROOT  # pylint: disable=import-outside-toplevel
    with open(os.path.join(ROOT, 'triforce', 'game.yaml'), encoding='utf-8') as f:
        data = yaml.safe_load(f)
    out = {}
    for r in data['rooms']:
        if 'routes' not in r:
            out[(r['level'], int(str(r['location']), 16), bool(r.get('in_cave')))] = r
    return out


def takes_treasure(step):
    return step['treasure'] not in ('skip', 'refuse', 'clear')


def key_events(steps, rooms, magic_key_at=None):
    """[(index, room, change, what)] of every key pickup and key door on the way, in order.  `magic_key_at`: the step
    index that takes the magic key (the 100% route's 8:0x0f cellar): from it on no key door costs one
    (asm:Door_TouchKey)."""
    taken, opened, events = set(), set(), []
    for s in steps:
        at = (s['level'], s['room'], s['in_cave'])
        room = rooms[at]
        change, what = 0, []
        if room['treasure'] == 'key' and takes_treasure(s) and at not in taken:
            taken.add(at)
            change += 1
            what.append('its key')
        door = room['exits'].get(s['exit'])
        if door and door['locked']:
            ident = frozenset({(at, s['exit']), (tuple(door['to']), OPPOSITE[s['exit']])})
            if ident not in opened:
                opened.add(ident)
                if (s['level'], s['room'], s['exit']) in FREE_DOORS:
                    what.append(f"{s['exit']} key door (the door trick: no key)")
                elif magic_key_at is not None and s['index'] >= magic_key_at:
                    what.append(f"{s['exit']} key door (the magic key: no key)")
                else:
                    change -= 1
                    what.append(f"{s['exit']} key door")
        if what:
            events.append((s['index'], name(*at), change, ', '.join(what)))
    return events


def hundred_key_ledger(route: str = 'hundred'):
    """The 100% route's key ledger on its clip way, over its own map: a step takes its room's key unless its
    `treasure:` leaves it, and the magic key (the step in 8:0x0f's cellar) opens every key door after it.  Returns
    (steps, events, keys after each step)."""
    from triforce._native import game_rooms, route_steps  # pylint: disable=import-outside-toplevel
    steps = [s for s in route_steps(route) if s['way'] in (None, 'clips')]
    magic = next(s['index'] for s in steps if (s['level'], s['room'], s['in_cave']) == (8, 0x0F, True))
    events = key_events(steps, game_rooms(route), magic)
    return steps, events, ledger_after(steps, events)


def show_hundred_ledger():
    steps, events, after = hundred_key_ledger()
    print('## Keys of the 100% route (clip way, a run that takes every key it takes)\n')
    print('| Step | Room | Event | Change | Keys after |\n|---:|---|---|---:|---:|')
    for i, room, c, what in events:
        print(f"| {i} | {room} | {what} | {c:+d} | {after[i]} |")
    print('\n| Level | Lowest after a step in it | At |\n|---:|---:|---|')
    for level in sorted({s['level'] for s in steps} - {0}):
        inside = [s['index'] for s in steps if s['level'] == level]
        low = min(after[i] for i in inside)
        print(f"| {level} | {low} | {[i for i in inside if after[i] == low][:4]} |")
    print(f"\nNever below 0: {min(after.values()) >= 0}; left at the end {after[steps[-1]['index']]}.")
    return 0 if min(after.values()) >= 0 else 1


def show_hundred_bombs():
    """The 100% route's bomb numbers (``zelda::bomb_needs``): each step that uses bombs, may take some or has a budget."""
    import yaml  # pylint: disable=import-outside-toplevel
    from triforce._native import route_bomb_needs, route_steps  # pylint: disable=import-outside-toplevel
    from triforce.paths import ROOT  # pylint: disable=import-outside-toplevel
    with open(os.path.join(ROOT, 'triforce', 'routes.yaml'), encoding='utf-8') as f:
        rules = yaml.safe_load(f)['bomb_rules']['hundred']
    caps = {(b['level'], int(b['room'], 16)): b['cap'] for b in rules['bomb_budgets']}
    print('| Step | Room | Bag | Uses | Need | Reserve | Fights for its bombs below | Fetches a drop below |')
    print('|---:|---|---:|---|---:|---:|---:|---:|')
    for step, need in zip(route_steps('hundred'), route_bomb_needs('hundred')):
        cap = None if step['in_cave'] else caps.get((step['level'], step['room']))
        man = step['waypoint'] == 'bomb-upgrade'
        if not (need['cost'] or need['floor'] is not None or cap or man):
            continue
        uses = [f"{need['cost']}" + (' + 1 to spare' if need['spare'] else '')] if need['cost'] else []
        uses += ['the man fills the bag'] if man else []
        uses += ['its four counted on'] if need['sure'] else []
        uses += [f"at most {cap} as weapons"] if cap else []
        floor = '' if need['floor'] is None else need['floor']
        short = f" ({need['short']} more than the bag holds)" if need['short'] else ''
        print(f"| {step['index']} | {step['level']}:0x{step['room']:02x} {step['entry']} → {step['exit']} | {need['bag']} | "
              f"{'; '.join(uses)} | {need['need']}{short} | {need['reserve']} | {floor} | {need['fetch']} |")
    return 0


# The fights that throw bombs as a weapon (routes.yaml: a step's own `bomb_reserve` for its fight, or game.yaml's
# `bomb_weapon`), by (level, room, entry).
WEAPON_FIGHTS = {(3, 0x59, 'N'): "0x59's five Darknuts (budget: cap 2, floor 2)", (3, 0x4d, 'W'): 'Manhandla',
                 (2, 0x0e, 'S'): 'Dodongo', (5, 0x05, 'E'): 'the Olive Garden', (5, 0x24, 'E'): 'Digdogger',
                 (7, 0x2a, 'W'): 'Aquamentus'}


def bomb_rules():
    """routes.yaml's ``bomb_rules`` of the route."""
    import yaml  # pylint: disable=import-outside-toplevel
    from triforce.paths import ROOT  # pylint: disable=import-outside-toplevel
    with open(os.path.join(ROOT, 'triforce', 'routes.yaml'), encoding='utf-8') as f:
        return (yaml.safe_load(f).get('bomb_rules') or {}).get(ROUTE) or {}


def _rule_rooms(key):
    return {(r['level'], int(str(r['room']), 16), bool(r.get('in_cave'))): r for r in bomb_rules().get(key) or ()}


def wall_first_rooms():
    """routes.yaml's ``bomb_rules: {wall_first_rooms}`` of the route, as (level, room, in_cave) (round 40, Carrier40b)."""
    return set(_rule_rooms('wall_first_rooms'))


def room_floors():
    """``bomb_rules: {treasure_below_rooms}``: (level, room, in_cave) -> the room's own floor (2.0.3.0: 9:0x16's is the
    walls left after it; the ledger took every room's bombs below the bag before)."""
    return {at: r['below'] for at, r in _rule_rooms('treasure_below_rooms').items()}


def walls_ahead(steps, rooms, raw):
    """{step index: the bomb walls and rock walls the route still has to open after that step}: the bombs the rest of
    the route needs with no bomb used as a weapon and no room's bombs counted on ("the minimum number to complete the
    game", the owner, Dec 3: 9:0x16's floor)."""
    opened, costs = set(), []
    for s in steps:
        at = (s['level'], s['room'], s['in_cave'])
        door = rooms[at]['exits'].get(s['exit'])
        wall = bool(door and door['bomb_wall'])
        base = raw.get(at, {})
        rock = s['exit'] == 'cave' and s['level'] == 0 and not s['in_cave'] and (
            (base.get('entrance') or {}).get('how') == 'bomb' or base.get('bomb_secret'))
        ident = frozenset({(at, s['exit'])} | ({(tuple(door['to']), OPPOSITE[s['exit']])} if wall else set()))
        cost = int(bool(wall or rock) and ident not in opened)
        if cost:
            opened.add(ident)
        costs.append(cost)
    ahead, left = {}, 0
    for s, cost in zip(reversed(steps), reversed(costs)):
        ahead[s['index']] = left
        left += cost
    return ahead


def bomb_events(steps, rooms, raw, darknut_drop=False, spend=False, wall_first=None):
    """[(index, room, what, bombs after, cheated so far, reserve)] on a run with no drop (`darknut_drop`: 3:0x5b's
    first Darknut drops its four). The fights that throw bombs (`WEAPON_FIGHTS`) spend nothing, or with `spend` every
    bomb above their reserve (a weapon room, game.yaml `bomb_weapon`, whatever the reserve): the two bounds.
    `wall_first`: the rooms whose own bomb wall the route bombs before their bombs when these would overflow the bag
    (``wall_first_rooms``, the route's when None; round 40, the owner's ordering: 3:0x5b's last pass in with 8, out
    with 8); elsewhere, and before round 40 (an empty set), the bombs below 8, then the wall.  A room's bombs are
    taken below its floor as Link enters (``treasure_below_rooms``, else the bag): 9:0x16's with 3 or fewer."""
    floors = room_floors()
    wall_first = wall_first_rooms() if wall_first is None else wall_first
    count, cheated, taken, opened, out = 0, 0, set(), set(), []
    reserve = 0
    for s in steps:
        at = (s['level'], s['room'], s['in_cave'])
        room, base = rooms[at], raw.get(at, {})
        if s['bomb_reserve'] is not None:
            reserve = s['bomb_reserve']
        what = []
        if darknut_drop and at == (3, 0x5b, False) and s['entry'] == 'S':
            count = min(BAG, count + 4)
            what.append('the first Darknut drops 4')
        fight = WEAPON_FIGHTS.get((s['level'], s['room'], s['entry']))
        if fight:
            keep = 0 if base.get('bomb_weapon') else reserve
            what.append(f"{fight}: brought {count}" + (f", spends {max(count - keep, 0)}" if spend else ''))
            if spend:
                count = min(count, keep)
        door = room['exits'].get(s['exit'])
        wall = bool(door and door['bomb_wall'])
        rock = s['exit'] == 'cave' and s['level'] == 0 and not s['in_cave'] and (
            (base.get('entrance') or {}).get('how') == 'bomb' or base.get('bomb_secret'))

        def take():
            nonlocal count
            if room['treasure'] == 'bombs' and takes_treasure(s) and at not in taken and entered < floors.get(at, BAG):
                taken.add(at)
                count = min(BAG, count + 4)
                what.append('its 4 bombs')

        def open_wall():
            nonlocal count, cheated
            if not (wall or rock):
                return
            ident = frozenset({(at, s['exit'])} | ({(tuple(door['to']), OPPOSITE[s['exit']])} if wall else set()))
            if ident not in opened:
                opened.add(ident)
                if count == 0:
                    cheated += 1
                    what.append(f"{s['exit']} {'wall' if wall else 'rock wall'}: CHEATED")
                else:
                    count -= 1
                    what.append(f"{s['exit']} {'wall' if wall else 'rock wall'}")

        entered = count
        if wall and at in wall_first and count + 4 > BAG:
            what.append('wall first')
            open_wall()
            take()
        else:
            take()
            open_wall()
        if what:
            out.append((s['index'], name(*at), '; '.join(what), count, cheated, reserve))
    return out


def ledger_after(steps, events):
    """The key count after each route step index (the states of the next step hold it)."""
    change = {i: c for i, _, c, _ in events}
    count, after = 0, {}
    for s in steps:
        count += change.get(s['index'], 0)
        after[s['index']] = count
    return after


def show_steps():
    from triforce._native import route_steps  # pylint: disable=import-outside-toplevel
    for s in route_steps(ROUTE):
        extra = {k: v for k, v in s.items() if k in ('treasure', 'bomb_reserve', 'bombs', 'waypoint', 'way') and v}
        print(f"{s['index']:3d} {name(s['level'], s['room'], s['in_cave']):14s} {s['entry']:>8s} -> {s['exit']:8s} "
              f"{s['specialist'] or '':18s} {extra if extra else ''}")


def show_ledger():
    from triforce._native import game_rooms  # pylint: disable=import-outside-toplevel
    steps, rooms, raw = route(), game_rooms(ROUTE), raw_rooms()
    events = key_events(steps, rooms)
    after = ledger_after(steps, events)
    want = {**R39, **R40}
    got = {i: (room, c) for i, room, c, _ in events}
    print('## Keys (a run that takes every key the route takes)\n')
    print('| Step | Room | Event | Change | Keys after | Round 39 |\n|---:|---|---|---:|---:|---:|')
    old = ledger_after(steps, [(i, r, c, '') for i, (r, c) in R39.items()])
    for i, room, c, what in events:
        print(f"| {i} | {room} | {what} | {c:+d} | {after[i]} | {old[i]} |")
    doors = [i for i, _, _, what in events if 'key door' in what and 'no key' not in what]
    low = min(after[i] for i in doors)
    print(f"\nKeys gained {sum(1 for e in events if 'its key' in e[3])}, key doors paid {len(doors)}; lowest after a "
          f"key door {low} (steps {[i for i in doors if after[i] == low]}), never below 0: "
          f"{min(after.values()) >= 0}, left at the end {after[steps[-1]['index']]}.")
    without = ledger_after(steps, [e for e in events if e[1] != '9:0x56'])
    print(f"Without 9:0x56's key: lowest {min(without.values())} (step "
          f"{min(without, key=lambda i: (without[i], i))}); without the Moldorm's: "
          f"{min(ledger_after(steps, [e for e in events if e[1] != '2:0x3e']).values())}.")
    mismatch = {i for i in set(got) | set(want) if got.get(i, (None, 0))[1] != want.get(i, (None, 0))[1]
                or (i in got and i in want and got[i][0] != want[i][0])}
    print(f"Against round 39's list with round 40's changes: {'identical' if not mismatch else sorted(mismatch)}")
    for darknut in (False, True):
        print(f"\n## Bombs, a run with no drop{' but the first Darknut' if darknut else ''}\n")
        print('| Step | Room | Event | Bombs after | Cheated | Reserve |\n|---:|---|---|---:|---:|---:|')
        for i, room, what, count, cheated, reserve in bomb_events(steps, rooms, raw, darknut):
            print(f"| {i} | {room} | {what} | {count} | {cheated} | {reserve} |")
    # Round 40 (Carrier40b): the cases side by side, bombs after each step with a bomb event (cheated so far): the
    # wall-first case is the route's `wall_first_rooms`; "the floor on entering" has none (2.0.0.6's order).  Since
    # 2.0.3.0 a room's own floor is honoured (`treasure_below_rooms`: 3:0x5b's last pass in with 7 or 8 bombs the wall
    # and leaves its four, so the two cases agree there; 9:0x16's four are left with 4 or more).
    cases = {'no drop': bomb_events(steps, rooms, raw, False),
             "the first Darknut's drop, the wall first": bomb_events(steps, rooms, raw, True),
             "the first Darknut's drop, the floor on entering": bomb_events(steps, rooms, raw, True, wall_first=set())}
    cells = {case: {i: f"{count} ({cheated})" for i, _, _, count, cheated, _ in events} for case, events in cases.items()}
    named = {i: room for events in cases.values() for i, room, *_ in events}
    print('\n## Bombs after each step, by case (cheated so far)\n')
    print('| Step | Room | ' + ' | '.join(cases) + ' |\n|---:|---|' + '---:|' * len(cases))
    last = dict.fromkeys(cases, '0 (0)')
    for i in sorted(named):
        for case in cases:
            last[case] = cells[case].get(i, last[case])
        print(f"| {i} | {named[i]} | " + ' | '.join(last[case] for case in cases) + ' |')
    # 2.0.3.0: what the rest of the route needs (9:0x16's floor is this number at its step).
    ahead = walls_ahead(steps, rooms, raw)
    floors = room_floors()
    print('\n## The walls still ahead (the bombs the rest of the route needs), from Level 8 on\n')
    print('| Step | Room | Walls ahead after it | Bombs after, no drop | Note |\n|---:|---|---:|---:|---|')
    start = next(s['index'] for s in steps if s['level'] == 8)
    held = {i: count for i, _, _, count, _, _ in cases['no drop']}
    count = 0
    for s in steps:
        count = held.get(s['index'], count)
        at = (s['level'], s['room'], s['in_cave'])
        wall = s['index'] in held
        if s['index'] >= start and (wall or at in floors):
            note = f"its bombs are fought for below {floors[at]}" if at in floors else ''
            print(f"| {s['index']} | {name(*at)} | {ahead[s['index']]} | {count} | {note} |")
    return after, mismatch


def states():
    """(game, path, step, name) of every d3first state."""
    import glob  # pylint: disable=import-outside-toplevel
    from triforce._native import Game  # pylint: disable=import-outside-toplevel
    from triforce.entry_states import RouteIndex  # pylint: disable=import-outside-toplevel
    from triforce.paths import STATES_DIR  # pylint: disable=import-outside-toplevel
    index, game = RouteIndex(ROUTE), Game(seed=0, states_dir=str(STATES_DIR))
    paths = sorted(glob.glob(os.path.join(STATES_DIR, f'{ROUTE}_*.state')))
    for n, path in enumerate(paths):
        game.load(path, randomize_rng=False, controllable=True)
        yield game, path, index.step_of(path), os.path.basename(path), (n, len(paths))


def progress_mismatches(game, step, way, key_rooms, cache) -> list:
    """What a state at ``step`` (on ``way``) holds off the route's progress (check only): heart containers, the items,
    triforce of `r44_segments.expected` (no maps or compasses: play's), and each key room's item-taken flag (bit 4 of
    `$6FF`/`$77F` + room: set exactly when the route took that key at an earlier step)."""
    import r44_segments  # pylint: disable=import-outside-toplevel,import-error
    if (step, way) not in cache:
        cache[step, way] = r44_segments.expected(ROUTE, step, way)
    want = cache[step, way]
    off = []
    containers = (game.read(r44_segments.HEARTS) >> 4) + 1
    if containers != want['containers']:
        off.append(f"containers {containers} -> {want['containers']}")
    for addr, value in want['bytes'].items():
        if addr != KEYS and game.read(addr) != value:
            off.append(f"${addr:03X} {game.read(addr)} -> {value}")
    for (level, room), taken in key_rooms.items():
        addr = (r44_segments.L16_FLAGS if level <= 6 else r44_segments.L79_FLAGS) + room
        have, flag = bool(game.read(addr) & 0x10), taken is not None and taken < step
        if have != flag:
            off.append(f"{level}:{room:#04x} key taken {int(have)} -> {int(flag)}")
    return off


def check_or_patch(patch: bool):
    from triforce import jobs  # pylint: disable=import-outside-toplevel
    from triforce._native import game_rooms  # pylint: disable=import-outside-toplevel
    from triforce.events import write_json_atomic  # pylint: disable=import-outside-toplevel
    from triforce.paths import STATES_DIR  # pylint: disable=import-outside-toplevel
    if patch:
        jobs.require_job()
    steps = route()
    rooms = game_rooms(ROUTE)
    after = ledger_after(steps, key_events(steps, rooms))
    # Dungeon 4's plain way (steps 43-46) has states too: those read the plain way's ledger (the two agree from step
    # 47 on). A state at step N holds the count after the way's step before N.
    plain = route('plain')
    plain_only = {s['index'] for s in plain} - set(after)
    after_plain = ledger_after(plain, key_events(plain, rooms))
    first_pass = next(s['index'] for s in steps if (s['level'], s['room'], s['entry']) == (3, 0x5b, 'S'))
    # Check only (not patched): the containers (`RouteIndex.hearts`), the items and triforce the
    # route's steps before take (`r44_segments.expected`), and each key room's item-taken flag set exactly when the
    # route took its key before (2.0.2.0: 9:0x61's left on both passes, its flag as play leaves it, clear).
    key_rooms = {}
    for s in steps:
        at = (s['level'], s['room'], s['in_cave'])
        if s['level'] and not s['in_cave'] and rooms[at]['treasure'] == 'key':
            key_rooms.setdefault(at[:2], None)
            if takes_treasure(s) and key_rooms[at[:2]] is None:
                key_rooms[at[:2]] = s['index']
    progress = {}
    changed = {}
    for game, path, step, base, (n, total) in states():
        if patch:
            jobs.progress(n, total, 'states')
        ledger = after_plain if step in plain_only else after
        want = {KEYS: ledger[max(i for i in ledger if i < step)] if step else 0}
        if step <= first_pass:
            want.update({CYCLE: 0, HELP: 0, STREAK: 0})
        have = {addr: game.read(addr) for addr in want}
        if not patch and step:
            off = progress_mismatches(game, step, 'plain' if step in plain_only else 'clips', key_rooms, progress)
            if off:
                print(f"{base} step {step}: " + ', '.join(off))
        if have == want:
            continue
        print(f"{base} step {step}: " + ', '.join(f"${a:03X} {have[a]} -> {want[a]}" for a in want if have[a] != want[a]))
        if patch:
            for addr, value in want.items():
                game.write(addr, value)
            game.save_state_file(path)
            changed[base] = (have, want)
    print(f"{len(changed) if patch else 'check:'} states {'set to the ledger' if patch else ''}")
    if not changed:
        return
    manifest_path = os.path.join(STATES_DIR, 'entry_states.json')
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    by = ("scripts/experiments/r40_route.py patch (round 40: 3:0x6b's key left, the Moldorm's taken, no kill "
          "before 3:0x5b; 2.0.2.0: 9:0x61's key left)")
    for entry in manifest:
        if entry.get('file') in changed:
            have, want = changed[entry['file']]
            if have[KEYS] != want[KEYS]:
                entry['keys'] = {'was': have[KEYS], 'now': want[KEYS], 'by': by}
            kills = {f"${a:03X}": have[a] for a in (CYCLE, HELP, STREAK) if a in want and have[a] != want[a]}
            if kills:
                entry['kills'] = {'was': kills, 'now': 0, 'by': by}
    write_json_atomic(manifest_path, manifest, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('what', choices=('steps', 'ledger', 'check', 'patch', 'hundred-ledger', 'hundred-bombs'))
    args = parser.parse_args()
    if args.what == 'steps':
        show_steps()
    elif args.what == 'ledger':
        _, mismatch = show_ledger()
        return 1 if mismatch else 0
    elif args.what == 'hundred-ledger':
        return show_hundred_ledger()
    elif args.what == 'hundred-bombs':
        return show_hundred_bombs()
    else:
        check_or_patch(args.what == 'patch')
    return 0


if __name__ == '__main__':
    sys.exit(main())
