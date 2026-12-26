"""Draft routes (``triforce/draft_routes``) against game.yaml, and the dungeon probe (``triforce/probe``) against the
running game."""

import textwrap

import pytest

from .conftest import require_rom

SIDES = ('N', 'S', 'W', 'E')


def write_draft(tmp_path, steps: str):
    path = tmp_path / 'drafts.yaml'
    path.write_text('draft:\n  steps:\n' + textwrap.indent(textwrap.dedent(steps), '  '))
    return path


def problems_of(tmp_path, steps: str) -> list[str]:
    from triforce import draft_routes
    return draft_routes.problems(draft_routes.steps('draft', write_draft(tmp_path, steps)))


def test_the_shipped_drafts_hold_against_game_yaml():
    """Every draft step's exit is one of its room's and leads into the next step's room from the side it says.  None
    is shipped today: the first quest is all `d2first` since 1.9.0.0 and the 100% route all `hundred` since Dec 25."""
    from triforce import draft_routes
    assert draft_routes.names() == []
    for name in draft_routes.names():
        assert draft_routes.problems(draft_routes.steps(name)) == [], name


def test_a_dock_warp_and_a_level_left_by_its_door_are_followed(tmp_path):
    """d3first's dock warp out of 0x55's water sets Link down in 0x34 (Level 4's landing - $11); Level 1 left by its
    start room's S door comes out of 0:0x37's cave.  A dock warp lands nowhere but a dock landing or a whirlwind's."""
    assert problems_of(tmp_path, """\
        - {level: 0, room: '0x55', entry: N, exit: recorder}
        - {level: 0, room: '0x34', entry: recorder, exit: S}
        - {level: 0, room: '0x44', entry: N, exit: end}
        """) == []
    assert problems_of(tmp_path, """\
        - {level: 1, room: '0x73', entry: S, exit: S}
        - {level: 0, room: '0x37', entry: cave, exit: end}
        """) == []
    found = problems_of(tmp_path, """\
        - {level: 0, room: '0x55', entry: N, exit: recorder}
        - {level: 0, room: '0x33', entry: recorder, exit: end}
        """)
    assert len(found) == 1 and 'sets Link down at a dungeon entrance or a dock landing' in found[0], found
    # A dock landing is no landing for a play away from a dock's water.
    found = problems_of(tmp_path, """\
        - {level: 0, room: '0x54', entry: N, exit: recorder}
        - {level: 0, room: '0x34', entry: recorder, exit: end}
        """)
    assert len(found) == 1 and 'sets Link down at a dungeon entrance, not in' in found[0], found


def test_a_walk_a_wrap_exit_and_the_whirlwind_are_followed(tmp_path):
    """0x52 W into 0x51, game.yaml's wrap exit out of 0x51's solid W edge into 0x50 from E, the whirlwind to Dungeon
    1's entrance, down into the level's start room; and the wrap round the world, 0x60 into 0x5f."""
    assert problems_of(tmp_path, """\
        - {level: 0, room: '0x60', entry: N, exit: W, wrap: true}
        - {level: 0, room: '0x5f', entry: E, exit: end}
        """) == []
    assert problems_of(tmp_path, """\
        - {level: 0, room: '0x52', entry: N, exit: W}
        - {level: 0, room: '0x51', entry: E, exit: W, wrap: true}
        - {level: 0, room: '0x50', entry: E, exit: recorder}
        - {level: 0, room: '0x37', entry: recorder, exit: cave}
        - {level: 1, room: '0x73', entry: S, exit: end}
        """) == []


def test_a_wrap_leaves_by_a_side_with_no_exit_into_the_room_beside_it(tmp_path):
    """The owner's 100% route wraps out of 0x26's solid W edge into 0x25 (game.yaml lists no W exit there): a wrap
    step may; a walk may not."""
    assert problems_of(tmp_path, """\
        - {level: 0, room: '0x26', entry: E, exit: W, wrap: true}
        - {level: 0, room: '0x25', entry: E, exit: end}
        """) == []
    found = problems_of(tmp_path, """\
        - {level: 0, room: '0x26', entry: E, exit: W}
        - {level: 0, room: '0x25', entry: E, exit: end}
        """)
    assert len(found) == 1 and 'W is not an exit of the room' in found[0], found


def test_the_shortcut_cave_joins_its_four_rooms(tmp_path):
    """The stairs under 0x23's rock lead through the shortcut cave to 0x79 (or 0x1d, 0x49), nowhere else; the cave
    has no stairs out of 0x24."""
    assert problems_of(tmp_path, """\
        - {level: 0, room: '0x23', entry: E, exit: shortcut}
        - {level: 0, room: '0x79', entry: shortcut, exit: E}
        - {level: 0, room: '0x7a', entry: W, exit: end}
        """) == []
    found = problems_of(tmp_path, """\
        - {level: 0, room: '0x23', entry: E, exit: shortcut}
        - {level: 0, room: '0x78', entry: shortcut, exit: end}
        """)
    assert len(found) == 1 and 'another of 0x1d, 0x23, 0x49, 0x79' in found[0], found
    found = problems_of(tmp_path, """\
        - {level: 0, room: '0x24', entry: E, exit: shortcut}
        - {level: 0, room: '0x79', entry: shortcut, exit: end}
        """)
    assert len(found) == 1 and 'only the stairs of' in found[0], found


@pytest.mark.parametrize('steps, problem', [
    # 0x51's W exit is a wrap exit: only a wrap gets out that way
    ("- {level: 0, room: '0x51', entry: E, exit: W}\n- {level: 0, room: '0x50', entry: E, exit: end}",
     'W is a wrap exit'),
    # 0x50 has no W exit at all
    ("- {level: 0, room: '0x50', entry: E, exit: W, wrap: true}\n- {level: 0, room: '0x4f', entry: E, exit: end}",
     'W is not an exit of the room'),
    # a wrap exit leads into the room game.yaml names, nowhere else
    ("- {level: 0, room: '0x51', entry: E, exit: W, wrap: true}\n- {level: 0, room: '0x40', entry: S, exit: end}",
     'W leads to 0:0x50'),
    # 0x52 W is 0x51
    ("- {level: 0, room: '0x52', entry: N, exit: W}\n- {level: 0, room: '0x53', entry: E, exit: end}",
     'W leads to 0:0x51'),
    # walking W, Link comes in from E
    ("- {level: 0, room: '0x52', entry: N, exit: W}\n- {level: 0, room: '0x51', entry: N, exit: end}",
     'entered from E'),
    # the whirlwind only goes to a dungeon's entrance
    ("- {level: 0, room: '0x52', entry: N, exit: recorder}\n- {level: 0, room: '0x51', entry: recorder, exit: end}",
     'sets Link down at a dungeon entrance'),
    # a tunnel's W ladder comes up in the room of its attr A, not the other end
    ("- {level: 5, room: '0x64', entry: E, exit: cave}\n- {level: 5, room: '0x07', in_cave: true, entry: S, exit: W}\n"
     "- {level: 5, room: '0x06', entry: cave, exit: end}", 'W leads to 5:0x64'),
    # only a triforce room ends a level
    ("- {level: 5, room: '0x24', entry: E, exit: triforce}\n- {level: 0, room: '0x0b', entry: cave, exit: end}",
     "the room's treasure is heart-container"),
    ("- {level: 5, room: '0xff', entry: E, exit: end}", 'no such room'),
])
def test_a_step_that_does_not_follow_is_named(tmp_path, steps, problem):
    found = problems_of(tmp_path, steps + '\n')
    assert len(found) == 1 and problem in found[0], found


def test_a_tunnel_joins_its_two_rooms(tmp_path):
    """Level 5's tunnel 0x07: down 0x64's stairs, up the right ladder into 0x06, and back the other way."""
    assert problems_of(tmp_path, """\
        - {level: 5, room: '0x64', entry: E, exit: cave}
        - {level: 5, room: '0x07', in_cave: true, entry: S, exit: E}
        - {level: 5, room: '0x06', entry: cave, exit: cave}
        - {level: 5, room: '0x07', in_cave: true, entry: S, exit: W}
        - {level: 5, room: '0x64', entry: cave, exit: end}
        """) == []


def test_both_ways_of_a_stretch_are_followed(tmp_path):
    """The owner's Lost Woods way (Nov 14): with clips 0x51's wrap exit into 0x50; without, S into the Lost Woods and out
    by its sequence into 0x60 from E, then N into 0x50; both rejoin in 0x40 from S.  Each way is checked on its own."""
    stretch = """\
        - {level: 0, room: '0x52', entry: N, exit: W}
        - stretch: woods
          parts: {level: 0, room: '0x51', entry: E}
          rejoins: {level: 0, room: '0x40', entry: S}
          clips:
          - {level: 0, room: '0x51', entry: E, exit: W, wrap: true}
          - {level: 0, room: '0x50', entry: E, exit: N}
          plain:
          - {level: 0, room: '0x51', entry: E, exit: S}
          - {level: 0, room: '0x61', entry: N, exit: maze}
          - {level: 0, room: '0x60', entry: E, exit: N}
          - {level: 0, room: '0x50', entry: S, exit: N}
        - {level: 0, room: '0x40', entry: S, exit: end}
        """
    from triforce import draft_routes
    plan = draft_routes.steps('draft', write_draft(tmp_path, stretch))
    assert [(s['room'], s['way']) for s in plan] == [
        (0x52, None), (0x51, 'clips'), (0x50, 'clips'), (0x51, 'plain'), (0x61, 'plain'), (0x60, 'plain'),
        (0x50, 'plain'), (0x40, None)]
    assert draft_routes.problems(plan) == []
    # The plain way entering 0x60 from N (the maze leaves it from E) is wrong on the plain way alone.
    found = problems_of(tmp_path, stretch.replace("'0x60', entry: E", "'0x60', entry: N"))
    assert len(found) == 1 and '0x60' in found[0] and 'entered from E' in found[0], found
    # A way that doesn't lead into the rejoin is named.
    found = problems_of(tmp_path, stretch.replace("{level: 0, room: '0x40', entry: S}", "{level: 0, room: '0x40', entry: W}"))
    assert any('does not lead into where it rejoins' in line for line in found), found


@pytest.mark.parametrize('step, why', [
    ("{level: 0, room: '0x52', entry: N, exit: W, takes: [hart-container]}", 'takes is a list of'),
    ("{level: 0, room: '0x52', entry: N, exit: W, notes: 'a typo'}", 'the keys are'),
    ("{level: 0, room: '0x52', entry: N, exit: whirlwind}", 'exit one of'),
    ("{level: 0, room: 82, entry: N, exit: W}", None),          # an unquoted room reads as 0x82: no such room
])
def test_a_typo_in_a_draft_step_is_refused(tmp_path, step, why):
    from triforce import draft_routes
    path = write_draft(tmp_path, f'- {step}\n')
    if why is None:
        assert 'no such room' in draft_routes.problems(draft_routes.steps('draft', path))[0]
    else:
        with pytest.raises(draft_routes.DraftError, match=why):
            draft_routes.steps('draft', path)


@pytest.fixture(scope='module')
def probe():
    require_rom()
    from triforce.paths import STATES_DIR
    from triforce.probe import Probe
    return Probe(STATES_DIR)


@pytest.mark.parametrize('level', range(1, 10))
def test_game_yaml_doors_are_the_games(probe, level):
    """Every side of every game.yaml room of a level: the door kind game.yaml gives (open, key door, bomb wall,
    shutter, or no exit) is the level block's door type in the running game.  The map's door marks and the draft
    routes rest on this."""
    from triforce._native import game_rooms
    from triforce.probe import BOMB, OPEN, SHUTTER, WALL
    rooms = game_rooms()
    assert probe.enter_level(level) in probe.level_rooms[level]
    kinds = {OPEN: 'open', WALL: None, BOMB: 'bomb', 5: 'key', 6: 'key', SHUTTER: 'shutter'}
    wrong = []
    for room in probe.level_rooms[level]:
        exits = rooms[(level, room, False)]['exits']
        for side in SIDES:
            exit_ = exits.get(side)
            yaml_kind = (None if exit_ is None else 'bomb' if exit_['bomb_wall'] else 'key' if exit_['locked']
                         else 'shutter' if exit_['shutter'] else 'open')
            game_kind = kinds[probe.door_type(room, side)]
            # A doorway out of the level (the start room's S side) is a door in the game and no exit in game.yaml.
            if yaml_kind != game_kind and not (exit_ is None and room == probe.enter_level(level) and side == 'S'):
                wrong.append((hex(room), side, yaml_kind, game_kind))
    assert wrong == []


@pytest.mark.parametrize('level, room', [(5, 0x66), (5, 0x15), (9, 0x07), (9, 0x42), (4, 0x11)])
def test_the_probe_stands_in_the_room_it_was_sent_to(probe, level, room):
    """Rooms next to the start room and far from it, with open doors and with none (5:0x15 and 9:0x07 have only bomb
    walls, 4:0x11 four of them, 9:0x42 only shutters): Link plays there, and the picture is a playfield."""
    from triforce.probe import LEVEL, MODE, PLAY, ROOM_ID
    side = probe.enter_room(level, room)
    game = probe.game
    assert (game.read(MODE), game.read(LEVEL), game.read(ROOM_ID)) == (PLAY, level, room)
    assert probe.door_type(room, side) != 1, 'came in through a wall'
    assert probe.playfield(level, room).shape == (176, 256, 3)
