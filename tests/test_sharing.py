"""``triforce.sharing``: a step of one route is paired with another route's teacher only where the family, the entry,
the exit, the treasure rule, the objective, ``clear:``, the step's rules, the kit at the door and the room as found
are the same; every difference is named; counts are never read (the owner, Dec 25, "The two networks", answer 1)."""

import json

import pytest

from triforce import sharing
from triforce._native import own_models_until, route_steps, route_stretches
from triforce.sharing import KIT, Difference, Door, differences

from .conftest import REPO_STATES_DIR, require_rom

TEACHERS = 'd3first'
# A step as `_native.route_steps` gives it (d3first's 3:0x5b from S).
STEP = {'index': 9, 'level': 3, 'room': 0x5b, 'in_cave': False, 'entry': 'S', 'exit': 'N', 'specialist': 'darknut',
        'waypoint': None, 'retreat': None, 'treasure': 'skip', 'bomb_reserve': None, 'bombs': None, 'drops': None,
        'rupee_reserve': None, 'banked_kills': None, 'sword': True, 'arrows': True, 'carriers': True,
        'carrier_fight': True, 'clear': 1, 'way': None, 'stretch': None, 'visit': 1, 'goals': ['carriers']}


def door(room=None, counts=None, **kit) -> Door:
    """A walked door holding the wooden sword and ``kit``, in a fresh room."""
    return Door({**{item: 0 for item in KIT}, 'sword': 1, **kit},
                {'flags': '$00', 'banked kills': 0} if room is None else room,
                {'heart containers': 3, 'keys': 0, 'bombs': 0, 'rupees': 0} if counts is None else counts)


def test_the_step_fixture_is_a_route_step():
    """The made-up step has the keys the native steps have, so a renamed key fails here, not silently."""
    assert set(STEP) == set(route_steps(TEACHERS)[9]) and STEP == route_steps(TEACHERS)[9]


def test_the_same_step_and_door_differ_in_nothing():
    assert differences(STEP, door(), dict(STEP, index=40, visit=2, way='clips', stretch='x'), door()) == []


@pytest.mark.parametrize('key, value, name, what', [
    ('specialist', 'zol', 'family', 'family'),
    ('entry', 'W', 'entry', 'entry'),
    ('exit', 'E', 'exit', 'exit'),
    ('treasure', None, 'treasure', 'treasure'),
    ('clear', True, 'clear', 'clear'),
    ('waypoint', 'heart', 'objective', 'waypoint'),
    ('goals', [], 'objective', 'goals'),
    ('carrier_fight', False, 'objective', 'carrier_fight'),
    ('drops', 'first', 'objective', 'drops'),
    ('retreat', 'S', 'objective', 'retreat'),
    ('bombs', 'never', 'rules', 'bombs'),
    ('sword', False, 'rules', 'sword'),
    ('arrows', False, 'rules', 'arrows'),
    ('carriers', False, 'rules', 'carriers'),
    ('banked_kills', 2, 'rules', 'banked_kills'),
])
def test_every_compared_key_of_a_step_is_a_named_difference(key, value, name, what):
    """One key changed on the teachers' step: one difference, named, with the step's value and the teachers'."""
    found = differences(STEP, door(), dict(STEP, **{key: value}), door())
    assert found == [Difference(name, what, STEP[key], value)]
    assert found[0].text().startswith(name) and ' / ' in found[0].text()


def test_every_key_of_a_step_is_compared_or_known_to_be_left_out():
    """A key `route_steps` gains is either compared or listed here as left out on purpose: the step's number and
    place in the file, its room (the pairing's own key) and the reserves (counts, listed beside a pairing)."""
    compared = {key for keys in sharing.STEP_KEYS.values() for key in keys}
    left_out = {'index', 'level', 'room', 'in_cave', 'way', 'stretch', 'visit', *sharing.RESERVES}
    assert compared | left_out == set(STEP) and not compared & left_out


def test_the_kit_is_compared_item_by_item():
    found = differences(STEP, door(magic_boomerang=1), STEP, door(bow=1, sword=3))
    assert found == [Difference('kit', 'sword', 1, 3), Difference('kit', 'bow', 0, 1),
                     Difference('kit', 'magic_boomerang', 1, 0)]


def test_counts_are_never_a_difference():
    """How many hearts, keys, bombs and rupees Link holds pairs or refuses nothing; the kit names none of them."""
    rich = door(counts={'heart containers': 16, 'keys': 9, 'bombs': 8, 'rupees': 255})
    assert differences(STEP, door(), STEP, rich) == []
    assert not {'bombs', 'keys', 'rupees', 'max_bombs', 'hearts_and_containers', 'triforce'} & set(KIT)


def test_a_step_no_walk_reached_is_paired_with_nothing():
    """An unknown kit is not the same kit, on either side."""
    for ours, theirs in ((None, door()), (door(), None), (None, None)):
        found = differences(STEP, ours, STEP, theirs)
        assert [d.name for d in found] == ['kit'] and 'not walked' in found[0].text()


def test_the_room_as_found_is_compared():
    """A door already open, an item already taken, kills banked: not the room the teacher learned."""
    opened = door(room={'flags': '$02', 'banked kills': 0})
    assert differences(STEP, opened, STEP, door()) == [Difference('room', 'flags', '$02', '$00')]
    banked = door(room={'flags': '$00', 'banked kills': 1})
    assert differences(STEP, door(), STEP, banked) == [Difference('room', 'banked kills', 0, 1)]


def test_the_routes_own_rules_and_room_data_are_compared():
    """A room on one route's bomb lists only, or with one route's own game.yaml entry, is not the room the teacher
    learned: 9:0x56, a wall fight on d3first and a crossing on hundred; 0x0e, whose cave only hundred opens."""
    ours, theirs = sharing.surroundings('hundred'), sharing.surroundings(TEACHERS)
    wall = dict(STEP, level=9, room=0x56, entry='S', exit='W')
    assert differences(wall, door(), wall, door(), ours(wall), theirs(wall)) == [
        Difference('route rules', 'wall_fight_rooms', False, True)]
    keese = dict(STEP, level=9, room=0x62)
    assert ours(keese)['route rules']['tenth_off'] and theirs(keese)['route rules']['tenth_off']
    off = theirs(keese)
    off['route rules']['tenth_off'] = False
    assert differences(keese, door(), keese, door(), ours(keese), off) == [
        Difference('route rules', 'tenth_off', True, False)]
    letter = dict(STEP, level=0, room=0x0e)
    assert {d.name for d in differences(letter, door(), letter, door(), ours(letter), theirs(letter))} == {'room data'}


def test_room_found_drops_the_visited_bit_and_the_overworld_kill_count():
    dungeon = dict(STEP)
    assert sharing.room_found(dungeon, {'pending_flags': 0x20 | 0x12, 'level_kill_counts': {'0x5b': 2}}) == {
        'flags': '$12', 'banked kills': 2}
    overworld = dict(STEP, level=0)
    assert sharing.room_found(overworld, {'pending_flags': 0x80 | 0x10 | 0x07}) == {'flags': '$90'}
    assert sharing.room_found(dungeon, {}) is None


def test_reserves_carry_forward_from_the_step_that_set_them():
    steps = [dict(STEP, bomb_reserve=None), dict(STEP, bomb_reserve=6), dict(STEP), dict(STEP, rupee_reserve=2)]
    assert sharing.reserves(TEACHERS, steps) == [
        {'bomb_reserve': 0, 'rupee_reserve': 0}, {'bomb_reserve': 6, 'rupee_reserve': 0},
        {'bomb_reserve': 6, 'rupee_reserve': 0}, {'bomb_reserve': 6, 'rupee_reserve': 2}]


@pytest.fixture(scope='module', name='teacher_doors')
def _teacher_doors():
    require_rom()
    return sharing.walked_doors(TEACHERS, str(REPO_STATES_DIR))


def test_the_walked_doors_are_the_walks_and_a_stretch_parts_at_one_door(teacher_doors):
    """Every door of d3first's installed walk has a kit, the game start is step 0's, and the plain way's first step
    of each stretch has the clips way's door: every step of d3first has one."""
    with open(REPO_STATES_DIR / 'd3first_walk.json', encoding='utf-8') as file:
        walked = {facts['route_step'] for facts in json.load(file)['doors'].values()}
    assert walked <= set(teacher_doors) and 0 in teacher_doors
    assert all(set(found.kit) == set(KIT) for found in teacher_doors.values())
    assert teacher_doors[0].kit == {item: 0 for item in KIT}, "the game starts with nothing"
    stretches = route_stretches(TEACHERS)
    assert stretches and not {stretch['plain'][0] for stretch in stretches} & walked
    for stretch in stretches:
        assert teacher_doors[stretch['plain'][0]] is teacher_doors[stretch['clips'][0]], stretch['name']
    assert set(teacher_doors) == set(range(len(route_steps(TEACHERS))))


def test_a_route_shares_every_walked_step_with_itself(teacher_doors):
    """d3first against its own teachers: every step is shared (its walk reached every one), with its own family's
    slot, late from the route's own_models_until on."""
    pairings = sharing.pair(TEACHERS, TEACHERS, str(REPO_STATES_DIR), doors=teacher_doors, teacher_doors=teacher_doors)
    until = own_models_until(TEACHERS)
    assert len(pairings) == len(route_steps(TEACHERS)) and until is not None
    for pairing in pairings:
        step = pairing.step
        assert pairing.shared and not pairing.differences, (step['index'], sharing.refusal_text(pairing, TEACHERS))
        family, _, part = pairing.slot.partition('@')
        assert family == step['specialist'] and part.split(':')[0] == TEACHERS
        # The teachers' step is this one or an earlier visit that is the same in everything compared.
        assert pairing.teacher['index'] <= step['index']
        if pairing.teacher['index'] == step['index']:
            assert pairing.slot.endswith(':late') == (step['index'] >= until)
    assert any(p.slot.endswith(':late') for p in pairings) and not pairings[0].slot.endswith(':late')
    counts = sharing.summary(pairings)
    assert counts == {'steps': len(pairings), 'shared': len(pairings), 'own': 0, 'kept apart by': {}}


def test_a_route_without_a_walk_shares_only_the_game_start(teacher_doors):
    """hundred with no walked door but the game start (which every route has): its first step is ow-start's, the
    step any% starts with; every other step names its unknown kit, or the room any% never enters."""
    start = {0: teacher_doors[0]}
    pairings = sharing.pair('hundred', TEACHERS, str(REPO_STATES_DIR), doors=start, teacher_doors=teacher_doors)
    assert [p.step['index'] for p in pairings if p.shared] == [0] and pairings[0].slot == 'ow-start@d3first'
    for pairing in pairings[1:]:
        assert pairing.teacher is None or 'kit' in {d.name for d in pairing.differences}
        assert sharing.refusal_text(pairing, TEACHERS)
    assert any(p.teacher is None for p in pairings), "2:0x4f and 2:0x3f are rooms d3first never enters"


def test_the_hundred_route_shares_its_first_leg_with_any_percent(teacher_doors):
    """hundred's installed walk against d3first's (docs/routes/hundred.md): 50 of its 362 steps, the start to Level
    4's end; from there on Link never holds any%'s kit at a door both routes enter."""
    pairings = sharing.pair('hundred', TEACHERS, str(REPO_STATES_DIR), teacher_doors=teacher_doors,
                            doors=sharing.walked_doors('hundred', str(REPO_STATES_DIR)))
    assert sharing.summary(pairings) == {
        'steps': 362, 'shared': 50, 'own': 312,
        'kept apart by': {'room never entered': 75, 'entry': 30, 'exit': 30, 'treasure': 3, 'objective': 3, 'clear': 2,
                          'rules': 1, 'route rules': 11, 'room data': 23, 'kit': 232, 'room': 14}}
    assert max(pairing.step['index'] for pairing in pairings if pairing.shared) == 60


def test_every_pairing_holds_the_rule(teacher_doors):
    """Whatever the walks hold: a shared step and its teachers' step are equal in every compared key, kit and room, and
    in what the two routes say of the room; every walked door but the game start's has its room's flags."""
    around = {route: sharing.surroundings(route) for route in (TEACHERS, 'hundred')}
    for route in (TEACHERS, 'hundred'):
        doors = teacher_doors if route == TEACHERS else sharing.walked_doors(route, str(REPO_STATES_DIR))
        for pairing in sharing.pair(route, TEACHERS, str(REPO_STATES_DIR), doors=doors, teacher_doors=teacher_doors):
            if not pairing.shared:
                assert pairing.teacher is None or pairing.differences
                continue
            step, teacher = pairing.step, pairing.teacher
            room = ('level', 'room', 'in_cave')
            assert [step[key] for key in room] == [teacher[key] for key in room]
            for keys in sharing.STEP_KEYS.values():
                assert all(step[key] == teacher[key] for key in keys), (route, step['index'])
            ours, theirs = doors[step['index']], teacher_doors[teacher['index']]
            assert ours.kit == theirs.kit and ours.room == theirs.room
            assert around[route](step) == around[TEACHERS](teacher)
        assert all(found.room is not None for index, found in doors.items() if index)


def test_the_command_prints_the_table_and_the_json(capsys):
    require_rom()
    arguments = ['--route', TEACHERS, '--teachers', TEACHERS, '--states-dir', str(REPO_STATES_DIR)]
    assert sharing.main(arguments) == 0
    out = capsys.readouterr().out
    steps = len(route_steps(TEACHERS))
    assert f"\n{steps} steps: " in out and '| 0 | ox77 from start | 0 | ow-start@d3first |' in out
    assert sharing.main(arguments + ['--json']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['summary']['steps'] == steps == len(data['steps'])
    assert data['steps'][0] == {'index': 0, 'room': 'ox77 from start', 'way': None, 'teacher_step': 0,
                                'slot': 'ow-start@d3first', 'differences': [], 'notes': []}


def test_the_command_refuses_a_route_the_file_lacks(capsys):
    assert sharing.main(['--route', 'no-such-route']) == 2
    assert 'no-such-route' in capsys.readouterr().err
