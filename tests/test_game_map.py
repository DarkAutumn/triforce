"""routes.yaml and game.yaml content as the native module serves it (``route_steps``, ``route_alternates``,
``routes``, ``families``, ``specialist_for``).

Map loading, pathfinding, key-aware routing, route successors and exit spans are tested in Rust
(``crates/zelda/src/game_map.rs``, ``objectives.rs``).
"""

import json
from pathlib import Path

import pytest

from triforce import _native as native
from triforce.specialist import list_specialists


def test_d2first_is_its_golden_list():
    """Phase X: d2first's steps, every field of every step (the dicts ``route_steps`` serves, with the visit), are
    the golden list written from ``_native.route_steps('d2first')`` before the shared dungeon blocks (routes.yaml
    ``blocks:`` / ``include:``) moved its dungeons and legs out of its own list: the blocks change no step."""
    golden = json.loads((Path(__file__).parent / 'fixtures' / 'd2first_steps.json').read_text())
    steps = native.route_steps('d2first')
    assert len(steps) == len(golden)
    for step, want in zip(steps, golden):
        # Round 40 adds two keys the golden list predates: a step's `carriers:` and what it expects of a visit
        # (crates/zelda/src/goals.rs), round 43 `carriers: fight` (`carrier_fight`), round 44 `clear:` (the plan's
        # kills, set on the shared blocks' steps by d3first and read by no play), 2.0.2.0 `arrows:` (ARROW masked on
        # a step). Every field the list has is unchanged but these: 2.0.2.0 took 8:0x4c's arrows and their reserve of 8
        # away on the shared block's step (the owner, Nov 28: "Arrows aren't needed in that room"), and the rupee kept
        # for Ganon (`rupee_reserve: 1` on Gohma's 6:0x1c and on 9:0x76) went to 0 (Ganon's arrow comes on demand at 0
        # rupees, the fable review); the new ones change no other play on d2first (no `carrier_targets` in its bomb
        # rules: no step of it expects carriers, none fights for them).
        room = (step['level'], step['room'])
        if room == (8, 0x4c) and step['entry'] == 'cave':
            want = {**want, 'rupee_reserve': None}
            assert step['arrows'] is False, step['index']
        else:
            assert step['arrows'] is True, step['index']
        if room in ((6, 0x1c), (9, 0x76)) and want['rupee_reserve'] == 1:
            want = {**want, 'rupee_reserve': 0}
        # 2.0.5.0 (the owner, Dec 10: "move those two over to peahat"): the overworld's 0x27 and 0x28 are ow-peahat's.
        if room in ((0, 0x27), (0, 0x28)) and want['specialist'] == 'ow-zora':
            want = {**want, 'specialist': 'ow-peahat'}
        # The owner, Dec 13 ("the regular boomerang is never touched"): 1:0x44 is crossed, its boomerang refused.
        if room == (1, 0x44) and want['treasure'] is None:
            want = {**want, 'treasure': 'refuse'}
        assert {k: step[k] for k in want} == want, step['index']
        assert set(step) - set(want) == {'carriers', 'carrier_fight', 'goals', 'clear', 'arrows'}, step['index']
        assert 'carriers' not in step['goals'] and not step['carrier_fight'], step['index']


def test_the_route_and_families():
    # d2first is the one route the game is played on (Dungeon 4 merged in, Nov 12; the leg and Dungeon 5, round 24;
    # the leg to Dungeon 7 and Dungeon 7, round 26: scouted as the route d7, merged Nov 16; the magic sword and
    # Dungeon 6, round 27: scouted as the route d6, merged Nov 18; the leg to Dungeon 8 and Dungeon 8, round 28, and the
    # leg to Dungeon 9, Dungeon 9, Ganon and Zelda, round 29: scouted as the routes d8 and d9, merged at 1.9.0.0);
    # d3first (phase X) beside it, its own start states; hundred, the owner's 100% route (its first part Dec 22 as
    # hundred-a, whole Dec 25), its start states the namespace `hundred`; clips-gauntlet is
    # round 21's experiment route (two targets per room and entry, drawn by a specialist naming it).
    assert native.routes() == [native.DEFAULT_ROUTE, 'd3first', 'hundred', 'clips-gauntlet']
    assert native.DEFAULT_ROUTE == 'd2first'
    assert native.route_namespace('d3first') == 'd3first' and native.route_namespace('d2first') is None
    assert native.route_namespace('hundred') == 'hundred'
    assert sorted(native.families()) == list_specialists()


def test_the_route_runs_from_the_start_to_the_end_of_the_game():
    steps = native.route_steps()
    assert [s['index'] for s in steps] == list(range(len(steps)))
    first, last = steps[0], steps[-1]
    assert (first['level'], first['room'], first['entry'], first['specialist']) == (0, 0x77, 'start', 'ow-start')
    assert (last['level'], last['room'], last['exit']) == (9, 0x32, 'end') and len(steps) == 354


def test_dungeon_1_leaves_by_its_entrance_and_comes_back_in():
    """Round 31 (phase IX, the owner, Nov 19): Dungeon 1 is entered, left S to 0:0x37 and entered again (its N key
    door then open), N through 0x63 and 0x53 and 0x53's N bomb wall into 0x43 from S; its key rooms are left out."""
    steps = native.route_steps()
    first = next(i for i, s in enumerate(steps) if s['level'] == 1)
    assert [(s['level'], s['room'], s['entry'], s['exit'], s['visit']) for s in steps[first:first + 6]] == [
        (1, 0x73, 'S', 'S', 1), (0, 0x37, 'cave', 'cave', 1), (1, 0x73, 'S', 'N', 2), (1, 0x63, 'S', 'N', 1),
        (1, 0x53, 'S', 'N', 1), (1, 0x43, 'S', 'N', 1)]
    assert native.game_rooms()[(1, 0x53, False)]['requires_bombs']
    out = next(s for s in steps[first:] if s['exit'] == 'triforce')['index'] + 1
    assert (steps[out]['room'], steps[out]['entry'], steps[out]['visit']) == (0x37, 'cave', 2)


def test_d3first_runs_from_the_start_to_the_end_of_the_game():
    """Phase X, round 36 (the owner's corrected order, Nov 21): d3first's steps (Dungeons 3, 4, 1, 2, 5, 7, 6, 8, 9),
    its heart containers at each dungeon's entrance as the audit counts them (``entry_states.RouteIndex``: 3, then one
    per heart-container room before it: 7 at Level 2, 8 at Level 5, 9 at Level 7, 12 at the sword; 2.0.3.0: 14 at
    Level 9, 0x47's heart left), its purchases and secrets (no blue candle), its five whirlwinds: two of them the dock
    warps out of 0x55 and 0x3f."""
    from triforce.entry_states import RouteIndex                 # pylint: disable=import-outside-toplevel
    steps = native.route_steps('d3first')
    first, last = steps[0], steps[-1]
    assert (first['level'], first['room'], first['entry'], last['level'], last['room'], last['exit']) == (
        0, 0x77, 'start', 9, 0x32, 'end') and len(steps) == 275      # 2.0.3.0: 292 less 0x47's six and the ring's eleven
    assert [s['level'] for s in steps if s['exit'] == 'triforce'] == [3, 4, 1, 2, 5, 7, 6, 8]
    index = RouteIndex('d3first')
    entrances = {}
    for step in steps:
        entrances.setdefault(step['level'], step['index'])
    assert {level: index.hearts(i) for level, i in entrances.items() if level} == {
        3: 3, 4: 4, 1: 5, 2: 7, 5: 8, 7: 9, 6: 12, 8: 13, 9: 14}
    assert index.max_hearts == 14
    sword = next(s['index'] for s in steps if s['waypoint'] == 'sword')
    assert index.hearts(sword) == 12
    assert [(s['room'], s['waypoint']) for s in steps if s['waypoint'] and s['level'] == 0] == [
        (0x2c, 'heart'), (0x3d, 'rupees'), (0x0f, 'rupees'), (0x34, 'food'), (0x44, 'arrows'),
        (0x2f, 'heart'), (0x21, 'sword')]
    assert [(s['room'], steps[s['index'] + 1]['room']) for s in steps if s['exit'] == 'recorder'] == [
        (0x0b, 0x45), (0x55, 0x34), (0x3f, 0x31), (0x22, 0x3c), (0x6d, 0x37)]
    assert [(s['level'], s['room'], s['bomb_reserve']) for s in steps[:179] if s['bomb_reserve'] is not None] == [
        (3, 0x7c, 6), (3, 0x59, 5), (3, 0x5b, 0), (3, 0x5c, 6), (3, 0x4d, 0), (3, 0x3d, 6), (4, 0x71, 2), (0, 0x45, 8),
        (0, 0x37, 8), (5, 0x76, 8), (5, 0x05, 0), (5, 0x05, 8), (5, 0x24, 0), (7, 0x79, 8), (7, 0x1b, 2), (7, 0x2a, 0),
        (0, 0x42, 8)]


def _route_ledger():
    """scripts/experiments/r40_route.py (the route's key and bomb ledger), loaded by path."""
    import importlib.util                                        # pylint: disable=import-outside-toplevel
    path = Path(__file__).resolve().parent.parent / 'scripts' / 'experiments' / 'r40_route.py'
    spec = importlib.util.spec_from_file_location('r40_route', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_3x4b_key_taken_by_d3first_and_left_by_the_hundred_route():
    """The owner, Dec 15: "in the 100% route we should skip the 4b key [...] The any% route is still using that key,
    the 100% route isn't."  d3first's 3:0x4b step takes its key (round 39's ledger, unchanged); the 100% route's
    own 3:0x4b step leaves it (`treasure: skip`), its W key door paid by 0x7b's key, and its ledger never runs short
    before the magic key (8:0x0f): Levels 3, 4, 2 and 8 go down to 0, Level 8's spare is gone."""
    ledger = _route_ledger()
    d3first = ledger.route()
    step = next(s for s in d3first if (s['level'], s['room']) == (3, 0x4B))
    assert ledger.takes_treasure(step)
    events = ledger.key_events(d3first, native.game_rooms('d3first'))
    assert [(i, c, what) for i, room, c, what in events if room == '3:0x4b'] == [(10, 0, 'its key, W key door')]
    steps, events, after = ledger.hundred_key_ledger()
    hundred_4b = next(s for s in steps if (s['level'], s['room']) == (3, 0x4B))
    assert hundred_4b['treasure'] == 'skip'
    assert [(i, c, what) for i, room, c, what in events if room == '3:0x4b'] == [(10, -1, 'W key door')]
    assert min(after.values()) == 0
    low = {level: min(after[s['index']] for s in steps if s['level'] == level) for level in range(1, 10)}
    assert low == {1: 2, 2: 0, 3: 0, 4: 0, 5: 2, 6: 1, 7: 0, 8: 0, 9: 0}
    magic = next(s['index'] for s in steps if (s['level'], s['room'], s['in_cave']) == (8, 0x0F, True))
    assert all('magic key' in what or 'key door' not in what for i, _, _, what in events if i > magic)


def test_the_100_percent_routes_reserves_cover_its_walls():
    """The 100% route's bomb reserves follow its need (`_native.route_bomb_needs`), checked against `r40_route`'s own
    count: from Level 7's exit to the end each is the walls the route still opens from that step on and Level 9's one to
    spare, ten at first; its own steps write no `bomb_reserve`. No any% route's follow a need."""
    ledger = _route_ledger()
    steps = [s for s in native.route_steps('hundred') if s['way'] in (None, 'clips')]
    needs = native.route_bomb_needs('hundred')
    ahead = ledger.walls_ahead(steps, native.game_rooms('hundred'), ledger.raw_rooms())
    from_here = {s['index']: ahead[before['index']] for before, s in zip(steps, steps[1:])}
    out = next(s['index'] for s in steps if (s['level'], s['room'], s['entry']) == (0, 0x42, 'cave'))
    end = [s['index'] for s in steps if s['index'] >= out]
    assert [needs[i]['reserve'] for i in end] == [from_here[i] + (from_here[i] > 0) for i in end]
    assert needs[out]['reserve'] == 10 and needs[end[-1]]['reserve'] == 0
    assert native.route_bomb_needs('d3first') is None and native.route_bomb_needs('d2first') is None


def test_d3first_plays_dungeon_9_without_the_red_ring():
    """2.0.3.0 (the owner, Nov 28: "in TWO retrains from now, we are removing the red ring"; Dec 3: "The red ring is a
    simple snip of the route, as we hit Patra 1 both times", "skip the walk south for the extra heart between d8 and
    d9, the route lines up"): d3first crosses 0x38 W -> N once (no 0x48, no 0x47) and 9:0x16 W -> N once (no 0x26,
    0x27, 0x17, 0x07, no ring cellar): no `ring` waypoint, no ring stretch; d2first keeps both (its steps are its
    golden list's, `test_d2first_is_its_golden_list`).  Patra 1's floor (`bomb_rules: treasure_below_rooms`) is the
    owner's "minimum number to complete the game": the walls the route still opens after his room, recounted here from
    the route (`r40_route.walls_ahead`), and the bomb reserve from Level 8's exit to his room is every wall still
    ahead (the owner, Dec 3: "We don't have forced drops other than Patra 1, we can count on Patra 1 to drop bombs,
    otherwise has to reserve").  A run with no drop cheats no wall and passes him with 5."""
    steps = native.route_steps('d3first')
    tail = steps[next(s['index'] for s in steps if (s['level'], s['room'], s['entry']) == (0, 0x6d, 'cave')):]
    way = [s for s in tail if s['way'] in (None, 'clips')]
    assert [(s['level'], s['room'], s['entry'], s['exit']) for s in way[:9]] == [
        (0, 0x6d, 'cave', 'recorder'), (0, 0x37, 'recorder', 'E'), (0, 0x38, 'W', 'N'), (0, 0x28, 'S', 'W'),
        (0, 0x27, 'E', 'N'), (0, 0x17, 'S', 'N'), (0, 0x07, 'S', 'W'), (0, 0x06, 'E', 'W'), (0, 0x05, 'E', 'cave')]
    assert [f"{s['room']:02x}{'c' if s['in_cave'] else ''}" for s in way[9:]] == (
        '76 66 56 55 60c 14 15 16 06 05 70c 63 62 61 75c 20 10 4fc 10 20 75c 61 51 41 31 30 67c 04 03 77c 52 42 32'.split())
    snipped = {(0, 0x48), (0, 0x47), (9, 0x26), (9, 0x27), (9, 0x17), (9, 0x07), (9, 0x00)}
    assert not snipped & {(s['level'], s['room']) for s in steps[tail[0]['index']:]}
    assert not [s for s in steps if s['waypoint'] == 'ring'] and 'ring-07' not in {s['stretch'] for s in steps}
    patra = [s for s in steps if (s['level'], s['room']) == (9, 0x16)]
    assert [(s['entry'], s['exit'], s['treasure'], s['clear'], s['specialist']) for s in patra] == [
        ('W', 'N', None, False, 'patra')]
    for route, ring in (('d2first', 1), ('d3first', 0)):
        assert sum(s['waypoint'] == 'ring' for s in native.route_steps(route)) == ring, route
    ledger = _route_ledger()
    clip_way = ledger.route()
    rooms, raw = native.game_rooms('d3first'), ledger.raw_rooms()
    ahead = ledger.walls_ahead(clip_way, rooms, raw)
    at = {(s['level'], s['room'], s['entry']): s['index'] for s in clip_way if s['index'] >= tail[0]['index']}
    floors = ledger.room_floors()
    assert floors[(9, 0x16, False)] == ahead[at[(9, 0x16, 'W')]] == 4, "Patra 1's floor is the walls left after him"
    # The reserve covers every wall still ahead: on the step that sets one it is the walls from that step on (the
    # entrance block's 4 at 9:0x76 is d2first's too, in two rooms where nothing is fought).
    from_here = {s['index']: ahead[before['index']] for before, s in zip(clip_way, clip_way[1:])}
    reserves = [(s['level'], s['room'], s['bomb_reserve'], from_here[s['index']]) for s in clip_way
                if s['index'] >= tail[0]['index'] and s['bomb_reserve'] is not None]
    assert reserves == [(0, 0x6d, 6, 6), (9, 0x76, 4, 5), (9, 0x56, 5, 5), (9, 0x55, 4, 4), (9, 0x06, 4, 4),
                        (9, 0x05, 3, 3), (9, 0x10, 2, 2), (9, 0x30, 1, 1), (9, 0x03, 0, 0)]
    # The rule the list follows (the review of route65): the reserve in force (the last step's that set one) covers
    # every wall from the step on wherever a step from 0x6d through Patra 1's room has monsters (game.yaml's,
    # `Unknown_` objects aside), and from 9:0x06 on it is exactly those walls.
    held, patra_at, after = None, at[(9, 0x16, 'W')], at[(9, 0x06, 'S')]
    for s in clip_way:
        held = s['bomb_reserve'] if s['bomb_reserve'] is not None else held
        if s['index'] < tail[0]['index']:
            continue
        room = rooms[(s['level'], s['room'], s['in_cave'])]
        monsters = any(not name.startswith('Unknown') for name in room['enemies'])
        where = f"step {s['index']} {s['level']}:0x{s['room']:02x}"
        if s['index'] <= patra_at and monsters:
            assert held >= from_here[s['index']], f"{where}: reserve {held} below the walls ahead"
        elif s['index'] >= after:
            assert held == from_here[s['index']], f"{where}: the reserve is the walls ahead"
    events = [e for e in ledger.bomb_events(clip_way, rooms, raw) if e[0] >= tail[0]['index']]
    assert [(room, what, count, cheated) for _, room, what, count, cheated, _ in events] == [
        ('0:0x05', 'cave rock wall', 6, 0), ('9:0x56', 'W wall', 5, 0), ('9:0x06', 'W wall', 4, 0),
        ('9:0x20', 'N wall', 3, 0), ('9:0x31', 'W wall', 2, 0), ('9:0x04', 'W wall', 1, 0)]
    keys = ledger.ledger_after(clip_way, ledger.key_events(clip_way, rooms))
    assert [keys[at[door]] for door in ((9, 0x56, 'S'), (9, 0x14, 'cave'), (9, 0x16, 'W'), (9, 0x63, 'cave'))] == [
        3, 2, 1, 0] and keys[clip_way[-1]['index']] == 0


def test_d3first_the_bomb_reserve_through_dungeon_3():
    """The lead, Nov 20: d3first keeps 6 bombs from 0x7c to 0x49 (0x4a's four are taken on the way); round 40 (the
    owner, Nov 24, replacing Nov 23's 4: "I should have set the limit of don't go below 5 bombs in the d3 0x59 to get
    to manhandla with 7"): 5 from 0x59's fight step (its first visit, entered from N with 4 or 8) through 0x5a (0
    before), 0 on 0x5b's last pass (its own four pay for what follows), 6 from 0x5c, 0 for Manhandla, 6 again to the
    triforce. d2first's reserve stays 6 in 0x59."""
    held, along = 0, []
    for step in native.route_steps('d3first'):
        held = step['bomb_reserve'] if step['bomb_reserve'] is not None else held
        if step['level'] == 3:
            along.append((step['room'], step['in_cave'], step['entry'], held))
    assert along == [
        (0x7c, False, 'S', 6), (0x7b, False, 'E', 6), (0x6b, False, 'S', 6), (0x5b, False, 'S', 6),
        (0x4b, False, 'S', 6), (0x4a, False, 'E', 6), (0x49, False, 'E', 6), (0x59, False, 'N', 5),
        (0x69, False, 'N', 5), (0x0f, True, 'S', 5), (0x69, False, 'cave', 5), (0x59, False, 'S', 5),
        (0x5a, False, 'W', 5), (0x5b, False, 'W', 0), (0x5c, False, 'W', 6), (0x4c, False, 'S', 6),
        (0x4d, False, 'W', 0), (0x3d, False, 'S', 6)]


def test_d3first_keeps_the_bag_through_dungeon_7_to_0x1b():
    """The lead, Nov 21 (round 34): d3first holds 8 bombs from Dungeon 7's entrance to 0x1b (the walls of 0x69, 0x19
    and 0x1a are its only bombs); 2 from 0x1b, 0 on Aquamentus.  0x1b's own step names no treasure rule since round
    37: the route's `bomb_rules` floor wants its four (`zelda::game_map::BombRules`): the blanket 8 until 2.0.3.0, then
    the room's own 6 (`treasure_below_rooms`; the owner, Dec 4: "Lower 7x1b's floor to 5. Don't fight with 6+.").
    d2first keeps 3 and `if_bombs_below: 5` (its golden lists above); both routes' step counts are unchanged."""
    assert _route_ledger().room_floors()[(7, 0x1b, False)] == 6
    for route, entrance, wanted in (('d3first', 8, None), ('d2first', 3, 'if_bombs_below: 5')):
        held, along = 0, []
        for step in native.route_steps(route):
            held = step['bomb_reserve'] if step['bomb_reserve'] is not None else held
            if step['level'] == 7 and not step['in_cave']:
                along.append((step['room'], held))
        assert along == [(0x79, entrance), (0x69, entrance), (0x59, entrance), (0x49, entrance), (0x39, entrance),
                         (0x38, entrance), (0x28, entrance), (0x18, entrance), (0x19, entrance), (0x1a, entrance),
                         (0x1a, entrance), (0x1b, 2), (0x1c, 2), (0x0c, 2), (0x0d, 2), (0x29, 2), (0x2a, 0),
                         (0x2b, 0)], route
        assert [s['treasure'] for s in native.route_steps(route) if (s['level'], s['room']) == (7, 0x1b)] == [wanted]
    assert [len(native.route_steps(r)) for r in ('d2first', 'd3first')] == [354, 275]


def test_d3first_fights_moldorm_and_takes_0x56s_key():
    """Round 39 (the owner, Nov 22) had d3first cross 2:0x3e and take 9:0x56's key instead; round 40 (the owner, Nov
    23: "The extra key comes from killing the moldorm, which we have to add back") fights the Moldorm again for the
    key 3:0x6b now leaves, and keeps 9:0x56's (the ledger, scripts/experiments/r40_route.py: without it 9:0x63's W
    door is a key short).  d2first fights the Moldorm and crosses 0x56, as before."""
    rooms = {(2, 0x3e), (9, 0x56)}
    for route, wanted in (('d3first', [None, None]), ('d2first', [None, 'skip'])):
        steps = [s for s in native.route_steps(route) if (s['level'], s['room']) in rooms and not s['in_cave']]
        assert [(s['specialist'], s['entry'], s['exit'], s['treasure']) for s in steps] == [
            ('moldorm', 'S', 'N', wanted[0]), ('like-like', 'S', 'W', wanted[1])], route
    game = native.game_rooms()
    assert game[(2, 0x3e, False)]['treasure'] == game[(9, 0x56, False)]['treasure'] == 'key'
    assert [s['index'] for s in native.route_steps('d3first') if (s['level'], s['room']) in rooms] == [100, 240]


def test_rooms_visited_more_than_once_have_later_visit_names():
    """Phase X: a room the route enters from the same side again has its later visit's state name (``_v2``), on each
    route; d3first's are in its namespace."""
    from triforce.entry_states import route_steps                # pylint: disable=import-outside-toplevel
    later = {route: sorted({name for step in route_steps(route) if '_v' in (name := step.filename(0)[:-8])})
             for route in ('d2first', 'd3first')}
    assert later['d2first'] == [
        '0_1be_v2', '0_1cs_v2', '0_2ce_v2', '0_2ds_v2', '0_37c_v2', '0_38w_v2', '0_48n_v2', '0_4cn_v2', '0_4dw_v2',
        '0_50e_v2', '0_51e_v2', '0_52e_v2', '0_53e_v2', '0_54e_v2', '0_55n_v2', '0_59w_v2', '0_5aw_v2', '0_5bw_v2',
        '0_5cw_v2', '0_5dw_v2', '0_64e_v2', '0_6dn_v2', '1_73s_v2', '5_07cave_v2', '9_75cave_v2']
    assert later['d3first'] == [
        'd3first_0_28s_v2', 'd3first_0_37c_v2', 'd3first_0_38w_v2',
        'd3first_0_4cn_v2', 'd3first_0_4dw_v2', 'd3first_0_55n_v2', 'd3first_1_73s_v2', 'd3first_5_07cave_v2',
        'd3first_9_75cave_v2']


def test_d3first_segments_and_scopes_start_and_cut_at_its_steps():
    """Phase X: d3first's chain segments (``eval_batch.ROUTE_SEGMENTS``) and room-stats scopes (``room_stats.
    ROUTE_SCOPES``) start and are cut at states naming its steps, in its order; each segment's arrival is the next
    one's start room."""
    from triforce import eval_batch, room_stats                  # pylint: disable=import-outside-toplevel
    plan = native.route_steps('d3first')
    table = eval_batch.ROUTE_SEGMENTS['d3first']
    segments = [item.split(':') for item in table.segments.split()]
    starts = [room_stats.state_step(plan, start) for _, start in segments]
    assert starts == sorted(starts) and [name for name, _ in segments] == [
        'game-start', 'd3', 'post-d3', 'd4', 'post-d4', 'd1', 'post-d1', 'd2', 'post-d2', 'd5', 'post-d5', 'd7',
        'post-d7', 'd6', 'post-d6', 'd8', 'post-d8', 'd9']
    for (name, _), (_, following) in zip(segments[1:], segments[2:]):
        step = plan[room_stats.state_step(plan, following)]
        assert table.targets[name].split(',')[-1] == f"{step['level']}:0x{step['room']:02x}", name
    for scope in room_stats.ROUTE_SCOPES['d3first']:
        start = room_stats.state_step(plan, scope.start)
        assert scope.cut is None or room_stats.state_step(plan, scope.cut) > start, scope.name


def test_the_magic_sword_and_dungeon_6_follow_the_d7_triforce():
    """Round 27: steps 244-276 (since round 31) after the D7 triforce (243): the stretch woods (both ways), the
    graveyard, the sword cave's waypoint, Dungeon 6 with its tunnel and Gohma; every room is in its step's family.
    Round 31 (phase IX): 0x78 takes a wanted drop first, 0x29's key is taken, 0x39 and 0x2d bomb only the tenth kill."""
    steps = native.route_steps()
    assert (steps[243]['level'], steps[243]['room'], steps[243]['exit']) == (7, 0x2b, 'triforce')
    own = steps[244:277]
    assert [(s['room'], s['way']) for s in own if s['stretch'] == 'woods'] == [
        (0x51, 'clips'), (0x50, 'clips'), (0x51, 'plain'), (0x61, 'plain'), (0x60, 'plain'), (0x50, 'plain')]
    assert [(s['index'], s['room'], s['in_cave'], s['waypoint']) for s in own if s['waypoint']] == [
        (256, 0x21, True, 'sword')]
    assert [(s['index'], s['bomb_reserve']) for s in own if s['bomb_reserve'] is not None] == [(244, 2), (268, 1)]
    assert [(s['index'], s['room'], s['drops']) for s in steps if s['drops']] == [(262, 0x78, 'first')]
    assert [(s['index'], s['room'], s['bombs']) for s in own if s['bombs']] == [(269, 0x39, 'tenth'), (273, 0x2d, 'tenth')]
    assert (steps[268]['room'], steps[268]['treasure']) == (0x29, None)
    last = own[-1]
    assert (last['level'], last['room'], last['exit'], last['specialist']) == (6, 0x0c, 'triforce', 'stalfos-keese-gel')
    assert {s['specialist'] for s in own} == {
        'ow-moblin', 'ow-lynel', 'ow-ghini', 'stalfos-keese-gel', 'wizzrobe', 'zol', 'trap-room', 'vire',
        'equipment-room', 'like-like', 'boss-gohma'}


def test_dungeon_8_follows_the_d6_triforce():
    """Round 28: steps 277-292 (since round 31; scouted as the route d8) after the D6 triforce (276), one way (no
    stretch): the whirlwind out of 0x22, the leg, the burned tree's stairs, Dungeon 8 with its tunnel and the
    four-headed Gleeok; 8:0x6e names its own bomb mode, 0x3f takes its bombs at 4 or fewer, 0x4c leaves its key (round
    31); every room is in its step's family."""
    steps = native.route_steps()
    assert (steps[276]['level'], steps[276]['room'], steps[276]['exit']) == (6, 0x0c, 'triforce')
    own = steps[277:293]
    assert all(s['way'] is None and s['stretch'] is None for s in own)
    assert [(s['level'], s['room'], s['in_cave'], s['entry'], s['exit'], s['specialist']) for s in own] == [
        (0, 0x22, False, 'cave', 'recorder', 'ow-lynel'), (0, 0x3c, False, 'recorder', 'S', 'ow-octorok'),
        (0, 0x4c, False, 'N', 'E', 'ow-octorok'), (0, 0x4d, False, 'W', 'S', 'ow-moblin'),
        (0, 0x5d, False, 'N', 'S', 'ow-moblin'), (0, 0x6d, False, 'N', 'cave', 'ow-moblin'),
        (8, 0x7e, False, 'S', 'N', 'stalfos-keese-gel'), (8, 0x6e, False, 'S', 'N', 'boss-manhandla'),
        (8, 0x5e, False, 'S', 'N', 'darknut'), (8, 0x4e, False, 'S', 'N', 'darknut'),
        (8, 0x3e, False, 'S', 'E', 'darknut'), (8, 0x3f, False, 'W', 'cave', 'darknut'),
        (8, 0x2f, True, 'S', 'W', 'equipment-room'), (8, 0x4c, False, 'cave', 'N', 'pols-voice'),
        (8, 0x3c, False, 'S', 'N', 'boss-gleeok'), (8, 0x2c, False, 'S', 'triforce', 'stalfos-keese-gel')]
    assert [(s['index'], s['bombs']) for s in own if s['bombs']] == [(284, 'required')]
    assert [(s['index'], s['treasure']) for s in own if s['treasure']] == [
        (284, 'skip'), (286, 'skip'), (288, 'if_bombs_below: 5'), (290, 'skip')]
    assert [(s['index'], s['bomb_reserve']) for s in own if s['bomb_reserve'] is not None] == [
        (277, 1), (285, 2), (291, 1)]
    families = native.families()
    for step in own:
        room = (step['level'], step['room'], step['in_cave'])
        assert room in [tuple(r) for r in families[step['specialist']]], step
        assert native.specialist_for(room) == step['specialist']


def test_dungeon_9_follows_the_d8_triforce_to_the_end_of_the_game():
    """Round 29: steps 293-353 (since round 31; scouted as the route d9) after the D8 triforce (292): the whirlwind
    out of 0x6d, the leg with 0x47's heart cave, the rock wall of 0x05, Dungeon 9 with the red ring's detour and the
    silver arrow, Ganon, and Zelda's room, whose exit is the end of the game; the rooms the route comes back to keep
    their kills (on the plain way: the clip way of the stretches `ring-07`, `arrow-20` and `arrow-20n` leaves 0x07 and
    0x20 full); every room is in its step's family. Round 31 (phase IX): 0x66 N into 0x56 (like-like, its W wall),
    0x55 from E; 0x65 is off the route."""
    steps = native.route_steps()
    assert (steps[292]['level'], steps[292]['room'], steps[292]['exit']) == (8, 0x2c, 'triforce')
    own = steps[293:]
    assert [(s['index'], s['way'], s['stretch']) for s in own if s['way']] == [
        (321, 'clips', 'ring-07'), (322, 'plain', 'ring-07'), (334, 'clips', 'arrow-20'), (335, 'plain', 'arrow-20'),
        (339, 'clips', 'arrow-20n'), (340, 'plain', 'arrow-20n')]
    first, last = own[0], own[-1]
    assert (first['level'], first['room'], first['entry'], first['exit'], first['specialist']) == (
        0, 0x6d, 'cave', 'recorder', 'ow-moblin')
    assert (last['level'], last['room'], last['entry'], last['exit'], last['specialist']) == (9, 0x32, 'S', 'end', 'ganon')
    assert [s['index'] for s in steps if s['exit'] == 'end'] == [353]
    assert [(s['room'], s['entry'], s['exit'], s['specialist']) for s in steps[309:312]] == [
        (0x66, 'S', 'N', 'stalfos-keese-gel'), (0x56, 'S', 'W', 'like-like'), (0x55, 'E', 'cave', 'lanmola')]
    assert native.game_rooms()[(9, 0x56, False)]['requires_bombs']
    assert [(s['index'], s['waypoint']) for s in own if s['waypoint']] == [
        (298, 'heart'), (320, 'ring'), (337, 'silver-arrow')]
    assert [(s['index'], s['room'], s['banked_kills']) for s in own if s['banked_kills']] == [
        (322, 0x07, 5), (338, 0x10, 5), (340, 0x20, 15), (342, 0x61, 15)]
    assert [(s['index'], s['bomb_reserve']) for s in own if s['bomb_reserve'] is not None] == [
        (293, 5), (308, 4), (311, 3), (317, 2), (318, 1), (319, 0), (327, 4), (328, 3), (336, 2), (346, 1), (349, 0)]
    assert [(s['index'], s['rupee_reserve']) for s in own if s['rupee_reserve'] is not None] == [(308, 0), (352, 0)]
    assert [(s['index'], s['bombs']) for s in own if s['bombs']] == [(305, 'never'), (307, 'required'), (310, 'required')]
    assert [(s['index'], s['treasure']) for s in own if s['treasure']] == [
        (310, 'skip'), (313, 'clear'), (314, 'skip'), (315, 'skip'), (316, 'skip'), (317, 'skip'), (324, 'skip'),
        (325, 'skip'), (331, 'skip'), (335, 'clear')]
    assert [s['index'] for s in steps if not s['sword']] == [327]          # the old man of 9:0x06
    # Rooms the route enters twice from the same side (with the earlier legs' visits); a stretch's two ways are one
    # visit.
    assert [(s['index'], s['room'], s['in_cave'], s['visit']) for s in own if s['visit'] > 1] == [
        (295, 0x38, False, 2), (296, 0x48, False, 2), (341, 0x75, True, 2)]
    families = native.families()
    for step in own:
        room = (step['level'], step['room'], step['in_cave'])
        assert room in [tuple(r) for r in families[step['specialist']]], step
        assert native.specialist_for(room) == step['specialist']
    # 2.0.5.0: the leg's 0x28 and 0x27 are ow-peahat's (the owner, Dec 10).
    assert {s['specialist'] for s in own} == {
        'ow-moblin', 'ow-octorok', 'ow-zora', 'ow-peahat', 'ow-leever', 'ow-boulder', 'ow-lynel', 'stalfos-keese-gel',
        'wizzrobe', 'lanmola', 'equipment-room', 'like-like', 'patra', 'zol', 'ganon'}


def test_every_route_room_is_in_its_family():
    families = native.families()
    for route in ('d2first', 'd3first'):
        for step in native.route_steps(route):
            room = (step['level'], step['room'], step['in_cave'])
            assert room in [tuple(r) for r in families[step['specialist']]], step
            assert native.specialist_for(room, route) == step['specialist']


def test_specialist_tags():
    assert native.specialist_for((0, 0x77)) == 'ow-start'
    assert native.specialist_for((0, 0x77, True)) == 'ow-start'
    assert native.specialist_for('(1, 0x45)') == 'wallmaster'
    assert native.specialist_for((0, 0x00)) is None
    assert native.specialist_for((0, 0x0c)) == 'ow-tektite'      # the leg (round 24)
    assert native.specialist_for((0, 0x2c)) == native.specialist_for((0, 0x2c, True)) == 'ow-tektite'
    for room in [(0, 0x39), (0, 0x49), (0, 0x6a), (2, 0x6d)]:     # off both routes, untagged
        assert native.specialist_for(room) is None, room
    # Phase X: d3first's rooms off d2first (d3first-walks-a.md §9, d3first-walks-b.md §8): tagged in d3first's own
    # game.yaml entries (`routes: [d3first]`), untagged in the rooms d2first plays.  Round 36's corrected order plays
    # neither 0x0c's candle shop nor 0x62's tree, round 38 not 0x2d's cave: their entries are gone.
    own = [(0, 0x29), (0, 0x2a), (0, 0x2b), (0, 0x46), (3, 0x4a), (0, 0x3d, True)]
    assert [native.specialist_for(room, 'd3first') for room in own] == [
        'ow-leever', 'ow-leever', 'ow-leever', 'ow-zora', 'stalfos-keese-gel', 'ow-moblin']
    gone = [(0, 0x62), (0, 0x62, True), (0, 0x0c, True), (0, 0x2d, True)]
    assert [native.specialist_for(room, 'd3first') for room in gone] == [None] * 4
    assert [native.specialist_for(room) for room in own] == [None] * len(own)
    assert [native.specialist_for(room, 'd2first') for room in own] == [None] * len(own)
    d7 = {(7, room, False) for room in (0x79, 0x69, 0x59, 0x49, 0x38, 0x28, 0x18, 0x19, 0x1a, 0x1b, 0x29, 0x2b)}
    # 2:0x4f (the magic boomerang's Blue Goriyas) and 2:0x3f are hundred's alone: tagged in its own game.yaml
    # entries and listed by its own tasks (specialists/hundred/), not by the families every route shares.
    assert {tuple(r) for r in native.families()['goriya']} == {(1, 0x44, False), (1, 0x23, False),
                                                                (2, 0x5e, False), (2, 0x1e, False)} | d7
    assert native.specialist_for((2, 0x4f)) is None and native.specialist_for((2, 0x4f), 'd3first') is None
    assert [native.specialist_for(room, 'hundred') for room in [(2, 0x4f), (2, 0x3f)]] == ['goriya', 'trap-room']
    # 0x4e, E of the food's shop: no route's step, but a 100% game that walks in by mistake is played back out.
    assert [native.specialist_for((0, 0x4e), route) for route in ('hundred', 'd3first')] == ['ow-moblin', None]
    # 0x2d's rupee cave behind its rock wall: the 100% route's alone (d3first dropped it in round 38).
    assert native.specialist_for((0, 0x2d, True), 'hundred') == 'ow-zora'
    assert native.specialist_for((0, 0x2d, True)) is None and native.specialist_for((0, 0x2d, True), 'd3first') is None


def test_d2_then_the_heart_and_white_sword_then_the_d1_triforce():
    steps = native.route_steps()
    rooms = [(s['level'], s['room'], s['in_cave']) for s in steps]
    assert [(s['level'], s['room']) for s in steps if s['exit'] == 'triforce'] == [(2, 0x0d), (1, 0x36), (3, 0x3d),
                                                                                   (4, 0x03), (5, 0x14), (7, 0x2b),
                                                                                   (6, 0x0c), (8, 0x2c)]
    order = [rooms.index(r) for r in [(2, 0x0e, False), (0, 0x2c, True), (0, 0x0a, True), (1, 0x73, False),
                                      (1, 0x53, False), (1, 0x44, False)]]
    assert order == sorted(order)
    assert next(s for s in steps if s['in_cave'] and s['room'] == 0x2c)['waypoint'] == 'heart'
    assert [(s['room'], s['entry'], s['retreat']) for s in steps if s['retreat']] == [(0x0a, 'S', 'S')]
    assert (0, 0x39, False) not in rooms and (2, 0x4f, False) not in rooms     # never the fairy; no magic boomerang
    rooms_info = native.game_rooms()
    assert rooms_info[(0, 0x2c, False)]['requires_bombs'] and not rooms_info[(0, 0x2b, False)]['requires_bombs']
    assert rooms_info[(0, 0x0a, True)]['treasure'] == 'white-sword'


def test_the_bow_detour_goes_north_from_0x43_and_back():
    steps = native.route_steps()
    start = next(i for i, s in enumerate(steps) if (s['level'], s['room'], s['entry']) == (1, 0x43, 'S'))
    detour = [(s['room'], s['in_cave'], s['entry'], s['exit'], s['specialist']) for s in steps[start:start + 10]]
    assert detour == [(0x43, False, 'S', 'N', 'stalfos-keese-gel'), (0x33, False, 'S', 'N', 'stalfos-keese-gel'),
                      (0x23, False, 'S', 'W', 'goriya'), (0x22, False, 'E', 'cave', 'trap-room'),
                      (0x7f, True, 'S', 'N', 'equipment-room'), (0x22, False, 'cave', 'E', 'trap-room'),
                      (0x23, False, 'W', 'S', 'goriya'), (0x33, False, 'N', 'S', 'stalfos-keese-gel'),
                      (0x43, False, 'N', 'E', 'stalfos-keese-gel'), (0x44, False, 'W', 'E', 'goriya')]
    assert steps[start + 4]['waypoint'] == 'bow'
    assert native.game_rooms()[(1, 0x7f, True)]['treasure'] == 'bow'
    assert native.families()['trap-room'] == [(1, 0x22, False), (3, 0x4c, False), (3, 0x5a, False), (4, 0x02, False),
                                              (4, 0x11, False), (6, 0x48, False)]
    assert native.families()['equipment-room'] == [(1, 0x7f, True), (3, 0x0f, True), (4, 0x60, True), (5, 0x04, True),
                                                   (5, 0x07, True), (7, 0x4a, True), (7, 0x7b, True), (6, 0x08, True),
                                                   (8, 0x2f, True), (9, 0x60, True), (9, 0x70, True), (9, 0x75, True),
                                                   (9, 0x67, True), (9, 0x77, True), (9, 0x00, True), (9, 0x4f, True)]


def test_dungeon_3_follows_lees_directions_with_the_treasure_rules():
    steps = native.route_steps()
    start = next(i for i, s in enumerate(steps) if (s['level'], s['room']) == (3, 0x7c))
    walk = [(s['room'], s['in_cave'], s['entry'], s['exit'], s['specialist']) for s in steps[start:start + 18]]
    assert walk == [(0x7c, False, 'S', 'W', 'zol'), (0x7b, False, 'E', 'N', 'zol'), (0x6b, False, 'S', 'N', 'zol'),
                    (0x5b, False, 'S', 'W', 'darknut'), (0x5a, False, 'E', 'W', 'trap-room'),
                    (0x59, False, 'E', 'N', 'darknut'), (0x49, False, 'S', 'S', 'zol'),
                    (0x59, False, 'N', 'S', 'darknut'), (0x69, False, 'N', 'cave', 'darknut'),
                    (0x0f, True, 'S', 'N', 'equipment-room'), (0x69, False, 'cave', 'N', 'darknut'),
                    (0x59, False, 'S', 'E', 'darknut'), (0x5a, False, 'W', 'E', 'trap-room'),
                    (0x5b, False, 'W', 'E', 'darknut'), (0x5c, False, 'W', 'N', 'darknut'),
                    (0x4c, False, 'S', 'E', 'trap-room'), (0x4d, False, 'W', 'N', 'boss-manhandla'),
                    (0x3d, False, 'S', 'triforce', 'zol')]
    assert steps[start + 9]['waypoint'] == 'raft'
    # 0x5b's last pass (W) takes its bombs whatever Link holds (round 23; decisions 2026-11-14).  Dungeon 5's rules
    # (round 24): 0x66 is passed on entry, 0x65's bombs are refused westbound.  Dungeon 7's (round 26): 0x69's bombs,
    # 0x38's rupees and 0x0c's item are left, 0x1b's bombs taken at 4 bombs or fewer (the owner, Nov 17).  Dungeon 6's
    # (round 27): 0x68's and 0x28's rupees are left (round 31: 0x29's key is taken); the reserve 2 from Dungeon 7's
    # exit, 1 after 0x28.  Dungeon 8's and 9's (rounds 28-29, steps 277 on since round 31) are their own tests'.
    # Dungeon 1's 0x44 refuses its boomerang (the owner, Dec 13: never taken, on any route).
    steps = steps[:277]
    assert [(s['level'], s['room'], s['entry'], s['treasure']) for s in steps if s['treasure']] == [
        (2, 0x5e, 'S', 'clear'), (1, 0x44, 'W', 'refuse'), (3, 0x5b, 'S', 'skip'), (3, 0x69, 'N', 'skip'),
        (3, 0x69, 'cave', 'skip'),
        (5, 0x66, 'S', 'skip'), (5, 0x65, 'E', 'refuse'), (5, 0x56, 'S', 'skip'), (5, 0x57, 'W', 'skip'),
        (5, 0x47, 'S', 'skip'), (5, 0x37, 'S', 'skip'), (5, 0x26, 'E', 'skip'),
        (7, 0x69, 'S', 'skip'), (7, 0x38, 'E', 'skip'), (7, 0x1b, 'W', 'if_bombs_below: 5'), (7, 0x0c, 'S', 'skip'),
        (6, 0x68, 'S', 'skip'), (6, 0x28, 'S', 'skip')]
    assert [(s['level'], s['room'], s['bomb_reserve']) for s in steps if s['bomb_reserve'] is not None] == [
        (3, 0x7c, 6), (3, 0x5b, 0), (3, 0x5c, 6), (3, 0x4d, 0), (3, 0x3d, 6),
        (4, 0x71, 2), (0, 0x45, 2), (5, 0x76, 8), (5, 0x05, 0), (5, 0x05, 8), (5, 0x24, 0),
        (7, 0x79, 3), (7, 0x1b, 2), (7, 0x2a, 0), (0, 0x42, 2), (6, 0x29, 1)]
    assert steps[start - 1]['room'] == 0x74 and steps[start - 1]['exit'] == 'cave'
    rooms_info = native.game_rooms()
    assert all(rooms_info[(3, room, False)]['requires_bombs'] for room in (0x5b, 0x4c, 0x4d))


def test_after_d3_the_route_goes_on_by_raft_to_dungeon_4_and_follows_lees_directions():
    steps = native.route_steps('d2first')
    after_d3 = next(i for i, s in enumerate(steps) if (s['level'], s['room']) == (3, 0x3d)) + 1
    d4 = next(i for i, s in enumerate(steps) if (s['level'], s['exit']) == (4, 'triforce'))
    tail = [(s['level'], s['room'], s['in_cave'], s['entry'], s['exit'], s['specialist'])
            for s in steps[after_d3:d4 + 1]]
    # Back from Dungeon 3's mouth to the dock of 0x55, by raft to the island 0x45, into the dungeon.
    assert tail[:7] == [(0, 0x74, False, 'cave', 'W', 'ow-tektite'), (0, 0x73, False, 'E', 'N', 'ow-moblin'),
                        (0, 0x63, False, 'S', 'E', 'ow-moblin'), (0, 0x64, False, 'W', 'E', 'ow-octorok'),
                        (0, 0x65, False, 'W', 'N', 'ow-zora'), (0, 0x55, False, 'S', 'N', 'ow-zora'),
                        (0, 0x45, False, 'S', 'cave', 'ow-peahat')]
    # The direct way to the ladder (the Breakfast Room's stairs), back W to 0x31, then the stretch d4-island (round
    # 22): with clips N onto 0x21's island (the ladder clip leaves it), without clips W, N, E round into 0x21 from W;
    # the two bomb walls, the push-block shutter, Gleeok, the triforce.
    assert [(room, cave, entry, exit, who) for level, room, cave, entry, exit, who in tail[7:]] == [
        (0x71, False, 'S', 'N', 'vire'), (0x61, False, 'S', 'N', 'vire'),
        (0x51, False, 'S', 'W', 'stalfos-keese-gel'), (0x50, False, 'E', 'N', 'vire'), (0x40, False, 'S', 'N', 'zol'),
        (0x30, False, 'S', 'E', 'vire'), (0x31, False, 'W', 'E', 'vire'), (0x32, False, 'W', 'cave', 'like-like'),
        (0x60, True, 'S', 'N', 'equipment-room'), (0x32, False, 'cave', 'W', 'like-like'),
        (0x31, False, 'E', 'N', 'vire'), (0x21, False, 'S', 'N', 'stalfos-keese-gel'),
        (0x31, False, 'E', 'W', 'vire'), (0x30, False, 'E', 'N', 'vire'), (0x20, False, 'S', 'E', 'vire'),
        (0x21, False, 'W', 'N', 'stalfos-keese-gel'), (0x11, False, 'S', 'N', 'trap-room'),
        (0x01, False, 'S', 'E', 'stalfos-keese-gel'), (0x02, False, 'W', 'S', 'trap-room'),
        (0x12, False, 'N', 'E', 'vire'), (0x13, False, 'W', 'N', 'boss-gleeok'), (0x03, False, 'S', 'triforce', 'vire')]
    assert all(level == 4 for level, *_ in tail[7:])
    ways = [(s['room'], s['way']) for s in steps[after_d3 + 17:after_d3 + 24]]
    assert ways == [(0x31, 'clips'), (0x21, 'clips'), (0x31, 'plain'), (0x30, 'plain'), (0x20, 'plain'),
                    (0x21, 'plain'), (0x11, None)]
    stretch = native.route_stretches()[1]
    first = after_d3 + 17
    assert stretch == {'name': 'd4-island', 'clips': [first, first + 1], 'plain': list(range(first + 2, first + 6)),
                       'rejoin': first + 6}
    assert [(s['room'], s['waypoint']) for s in steps[after_d3:d4 + 1] if s['waypoint']] == [(0x60, 'ladder')]
    # Both keys in the open (0x51, 0x40) are taken (the owner, Nov 12): no treasure rule in Dungeon 4.
    assert [(s['room'], s['treasure']) for s in steps[after_d3:d4 + 1] if s['treasure']] == []
    # Round 24: the leg to Dungeon 5 goes on from the triforce's warp to 0x45, down by raft.
    assert (steps[d4 + 1]['room'], steps[d4 + 1]['entry'], steps[d4 + 1]['exit']) == (0x45, 'cave', 'S')
    rooms = native.game_rooms()
    assert rooms[(4, 0x32, False)]['name'] == 'Breakfast Room' and rooms[(4, 0x32, False)]['cave'] == (4, 0x60, True)
    assert rooms[(4, 0x60, True)]['treasure'] == 'ladder' and rooms[(4, 0x13, False)]['treasure'] == 'heart-container'
    assert rooms[(4, 0x21, False)]['requires_bombs'] and rooms[(4, 0x11, False)]['requires_bombs']
    assert rooms[(4, 0x01, False)]['treasure'] == 'key'
    # The named rooms: shown without game.yaml's `*`, which marks a canonical name (the owner, Nov 24) and comes as
    # `canonical`; the others are working names. A name is unique (the owner calls a room by it).
    names = {room: info['name'] for room, info in rooms.items() if info['name']}
    assert names[(5, 0x05, False)] == 'Olive Garden' and names[(3, 0x59, False)] == 'Second Factor'
    assert rooms[(5, 0x05, False)]['canonical'] and not rooms[(3, 0x69, False)]['canonical']
    assert len(set(names.values())) == len(names) and not any(name.endswith('*') for name in names.values())


def test_after_d1_the_route_takes_0x67s_rupees_then_either_way_to_dungeon_3():
    steps = native.route_steps('d2first')
    start = next(i for i, s in enumerate(steps)                    # round 31: 0x37 cave -> cave (D1's door) first
                 if (s['level'], s['room'], s['entry'], s['exit']) == (0, 0x37, 'cave', 'E'))
    walk = [(s['room'], s['in_cave'], s['entry'], s['exit'], s['specialist'], s['way'], s['waypoint'])
            for s in steps[start:start + 20]]
    assert walk == [
        (0x37, False, 'cave', 'E', 'ow-octorok', None, None), (0x38, False, 'W', 'S', 'ow-zora', None, None),
        (0x48, False, 'N', 'S', 'ow-leever', None, None), (0x58, False, 'N', 'S', 'ow-octorok', None, None),
        (0x68, False, 'N', 'W', 'ow-octorok', None, None), (0x67, False, 'E', 'cave', 'ow-octorok', None, None),
        (0x67, True, 'S', 'S', 'ow-octorok', None, 'rupees'),
        # The stretch d3-approach (round 22): the wrap way first, then the plain way along row 6.
        (0x67, False, 'cave', 'S', 'ow-octorok', 'clips', None), (0x77, False, 'N', 'W', 'ow-start', 'clips', None),
        (0x76, False, 'E', 'W', 'ow-tektite', 'clips', None), (0x75, False, 'E', 'W', 'ow-leever', 'clips', None),
        (0x74, False, 'E', 'cave', 'ow-tektite', 'clips', None),
        (0x67, False, 'cave', 'W', 'ow-octorok', 'plain', None), (0x66, False, 'E', 'W', 'ow-octorok', 'plain', None),
        (0x65, False, 'E', 'W', 'ow-zora', 'plain', None), (0x64, False, 'E', 'W', 'ow-octorok', 'plain', None),
        (0x63, False, 'E', 'S', 'ow-moblin', 'plain', None), (0x73, False, 'N', 'E', 'ow-moblin', 'plain', None),
        (0x74, False, 'W', 'cave', 'ow-tektite', 'plain', None), (0x7c, False, 'S', 'W', 'zol', None, None)]
    assert native.route_stretches()[0] == {'name': 'd3-approach', 'clips': list(range(start + 7, start + 12)),
                                           'plain': list(range(start + 12, start + 19)), 'rejoin': start + 19}
    rooms = native.game_rooms()
    assert rooms[(0, 0x67, False)]['requires_bombs'] and rooms[(0, 0x67, False)]['cave'] == (0, 0x67, True)
    assert rooms[(0, 0x67, True)]['treasure'] == '30-rupees'


def test_alternates_replace_route_rooms():
    main = {(s['level'], s['room'], s['in_cave']) for s in native.route_steps()}
    alternates = native.route_alternates()
    assert alternates
    for alt in alternates:
        assert all(tuple(room) in main for room in alt['replaces'])
        assert len(alt['with']) == len(alt['replaces'])


def test_bad_names_raise_config_error():
    with pytest.raises(native.ConfigError, match='Unknown route'):
        native.route_steps('no-such-route')
    with pytest.raises(ValueError):
        native.specialist_for('(1; 0x44)')


def test_d3first_crosses_the_wizzrobes_without_carriers():
    """2.0.3.0 (the owner, Dec 4, 6:0x2c: "mostly it's a quick left then up to get to the next room"): d3first's
    Wizzrobe crossing (E -> N) says ``carriers: false``, so no Red Wizzrobe is a bomb-carrier target there and its
    goals expect none; the other carrier opt-outs are 3:0x69's two steps and 1:0x44's crossing (the owner, Dec 13:
    "never fight" there)."""
    steps = native.route_steps('d3first')
    wizzrobes = [s for s in steps if (s['level'], s['room'], s['in_cave']) == (6, 0x2c, False)]
    assert [(s['entry'], s['exit'], s['carriers']) for s in wizzrobes] == [('E', 'N', False)]
    assert 'carriers' not in wizzrobes[0]['goals']
    assert sorted((s['level'], s['room'], s['entry']) for s in steps if not s['carriers']) == [
        (1, 0x44, 'W'), (3, 0x69, 'N'), (3, 0x69, 'cave'), (6, 0x2c, 'E')]
