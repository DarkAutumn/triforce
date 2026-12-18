"""Frames where Link can't act are the executor's, not a decision's (Noops52, Nov 27; Noop51's census, round40.md "No-op
decisions"): the boomerang's catch pose is played inside the running action, and a shove offers one MOVE, its own,
that ends where the shove does (the mask's no-ops: `test_noop_decisions.py`).
"""

import pytest

from .test_noop_decisions import (LADDER_SLOT, OBJ_TYPE, OBJ_X, OBJ_Y, STATUS, clear_monsters, game_at, link,
                                  place_link)

SHOVE_DIR, SHOVE_DISTANCE, BOOMERANG_SLOT = 0xC0, 0xD3, 0xBB
SWORD_SLOT, BEAM_SLOT, CLOCK, INV_BOOMERANG = 0xB9, 0xBA, 0x66C, 0x674
DURATIONS = (4, 8, 16, 32)


def moves(game):
    return {(d, u) for d in 'NSWE' for u in DURATIONS if game.is_allowed(f'MOVE {d} {u}')}


# --- 2. The boomerang's catch pose -----------------------------------------------------------------------------------

def thrown_north():
    """6:0x38 with one Like-Like left far to the E and the clock on (it stands still, an enemy for the attack mask),
    Link's boomerang thrown N. No route takes the regular boomerang (decisions 2026-12-13), so the test gives it
    (`InvBoomerang`): the executor's catch pose is the game's, whoever holds it."""
    game = game_at('d3first_6_38s_0')
    game.write(INV_BOOMERANG, 1)
    game.act('MOVE N 8')
    for slot in range(1, 12):
        if slot != 2:
            game.write(OBJ_TYPE + slot, 0)
    assert game.read(OBJ_TYPE + 2) == 0x17
    game.write(CLOCK, 1)
    game.act('BOOMERANG N')
    return game


def test_no_decision_comes_in_the_boomerang_catch_pose():
    """`$20` one frame, `$21` six (asm:Boomerang_UpdateSlowAndReturn): the game zeroes Link's move and refuses A and
    B. Those frames don't count toward a WAIT (it plays 4 + 7, or 8) and no decision comes inside them; before, a WAIT
    4 every five frames left one of them in the pose. The decision after the catch comes in the pose's `$31` tail,
    where the mask offers the attacks (FableNoops, Nov 28: they were masked there), and the strike chosen there is
    made once the tail is over."""
    game = thrown_north()
    caught = None
    for _ in range(40):
        flying = game.read(BOOMERANG_SLOT) != 0
        change = game.act('WAIT 4')
        assert game.read(STATUS) & 0xF0 != 0x20, 'a decision in the catch pose'
        if flying and game.read(BOOMERANG_SLOT) == 0:
            caught = change.frames
            break
    assert caught is not None, 'the boomerang came back'
    assert caught >= 4 + 7 + 1, f'the catch pose counted toward the WAIT ({caught} frames)'
    assert game.read(STATUS) == 0x31 and game.is_allowed('BEAMS N'), game.legal
    change = game.act('BEAMS N')
    assert change.frames >= 12 and game.read(BEAM_SLOT) != 0, f'no beam ({change.frames} frames)'


def test_the_attacks_are_offered_in_the_catch_poses_tail():
    """FableNoops (Nov 28): after a catch Link is `$31` for six frames (zelda-asm/docs/items.md's trace), in which he
    walks but the game still refuses A (asm:Link_HandleInput reads A and B at state 0 only). On every one of them the
    mask offers the beam; the executor waits the tail out with nothing pressed (`run_attack`), so the strike chosen on
    its first frame is made, six frames later than from the first free one."""
    game = thrown_north()
    for _ in range(200):
        game.press(0, 1)
        if game.read(STATUS) == 0x31:
            break
    first = game.snapshot()
    for frame in range(6):
        assert game.read(STATUS) == 0x31 and game.is_allowed('BEAMS N'), (frame, game.legal)
        here = game.snapshot()
        game.press('A', 1)
        assert game.read(SWORD_SLOT) == 0, f'tail frame {frame}: the game took A'
        game.restore(here)
        game.press(0, 1)
    assert game.read(STATUS) == 0, 'six frames of $31'
    free = game.act('BEAMS N')
    game.restore(first)
    tail = game.act('BEAMS N')
    assert tail.frames == free.frames + 6, (tail.frames, free.frames)


# --- 4. Knockback ----------------------------------------------------------------------------------------------------

def shove_duration(pixels):
    return min(DURATIONS, key=lambda d: abs(d * 3 - pixels * 2))


def shoved(state, seed):
    """Link walks into the nearest monster until one shoves him (a real hit)."""
    game = game_at(state, seed=seed, randomize=True)
    for _ in range(80):
        if game.read(SHOVE_DIR):
            return game
        x, y = link(game)
        monsters = [(game.read(OBJ_X + s), game.read(OBJ_Y + s)) for s in range(1, 7)
                    if 0 < game.read(OBJ_TYPE + s) < 0x40]
        mx, my = min(monsters, key=lambda m: abs(m[0] - x) + abs(m[1] - y))
        dx, dy = mx - x, my - y
        step = f"MOVE {('E' if dx > 0 else 'W') if abs(dx) > abs(dy) else ('S' if dy > 0 else 'N')} 4"
        game.act(step if game.is_allowed(step) else 'WAIT 4')
    pytest.fail(f'{state} seed {seed}: no shove in 80 steps')


@pytest.mark.parametrize(('state', 'seed', 'pixels'), [
    ('d3first_6_38s_0', 2, 32),          # a Like-Like's touch, the whole shove
    ('d3first_7_18s_0', 0, 7),           # cut short by the wall
    ('d3first_1_33s_0', 0, 3),           # Dec 5's walk (1x53's wall first); 8 on walk58's, 3 on round 44's
])
def test_a_shove_offers_one_move_its_way_that_lands_where_it_ends(state, seed, pixels):
    """While the shove runs the game reads no direction (asm:Link_HandleInput): the mask offers the attacks and one
    MOVE, the shove's way, of the duration whose walk (1.5 pixels a frame) is closest to the shove's distance, and no
    WAIT. That MOVE ends on the shove's last frame: the next decision sees where Link landed."""
    game = shoved(state, seed)
    snapshot, start = game.snapshot(), link(game)
    frames = 0
    while game.read(SHOVE_DIR):
        game.press(0, 1)
        frames += 1
    landing = link(game)
    travel = abs(landing[0] - start[0]) + abs(landing[1] - start[1])
    assert travel == pixels
    game.restore(snapshot)
    offered = moves(game)
    assert len(offered) == 1 and not game.is_allowed('WAIT 4'), game.legal
    (direction, duration), = offered
    assert duration == shove_duration(travel)
    change = game.act(f'MOVE {direction} {duration}')
    assert (change.frames, link(game), game.read(SHOVE_DIR)) == (frames, landing, 0)
    assert game.is_allowed('WAIT 4'), 'free again'


def test_an_attack_chosen_in_a_shove_still_strikes():
    """A and B are read during the shove (asm:Link_HandleInput): the strikes the mask offers there work."""
    game = shoved('d3first_6_38s_0', 2)
    swords = [d for d in 'NSWE' if game.is_allowed(f'SWORD {d}') or game.is_allowed(f'BEAMS {d}')]
    assert swords, game.legal
    kind = 'SWORD' if game.is_allowed(f'SWORD {swords[0]}') else 'BEAMS'
    change = game.act(f'{kind} {swords[0]}')
    assert change.frames >= 12, f'{kind} {swords[0]}: no swing ({change.frames} frames)'


def test_a_shove_onto_the_waters_edge_lays_no_ladder():
    """Review46: during a shove the game moves Link by no direction, but a held one stays in `ObjInputDir`, where the
    ladder's setup reads it (asm:Link_EndMoveAndAnimate@SetUpLadder: the ladder laid when it equals his facing). The
    shove's MOVE presses nothing, so a shove E that ends on 7:0x18's grid point before the water, Link facing E with
    the ladder, lays no ladder (holding E laid it in slot 11). SETUP: Link placed and the shove written ($81, $20)."""
    game = game_at('d3first_7_18s_0')
    game.act('MOVE N 8')
    clear_monsters(game, keep=(0x5F,))
    place_link(game, 0x90, 0x8D, 'E')
    game.write(SHOVE_DIR, 0x81)
    game.write(SHOVE_DISTANCE, 0x20)
    assert moves(game) == {('E', 8)} and not game.is_allowed('WAIT 4'), game.legal
    game.act('MOVE E 8')
    assert (link(game), game.read(SHOVE_DIR), game.read(LADDER_SLOT)) == ((0xA0, 0x8D), 0, 0)


@pytest.mark.parametrize(('grumble', 'offered', 'pixels'), [(True, ('N', 4), 0), (False, ('N', 16), 32)])
def test_a_shove_up_stops_at_a_persons_line(grumble, offered, pixels):
    """FableNoops (Nov 28): with the Grumble or a dungeon person in slot 1, asm:Shove_MovePixels applies the person's
    line as Walker_Move does (asm:Person_BlockLinkMovingUp): shoved N below Y `$8E`, Link stops at once, and the
    shove's MOVE is the shortest. 7:0x28 at (`$50`, `$7D`); without the Grumble the same shove carries him 32 pixels.
    SETUP: Link placed, the fires removed, the shove written ($88, $20)."""
    game = game_at('d3first_7_28s_0')
    for _ in range(20):                                    # the Grumble's text halts Link first
        if game.read(STATUS) == 0 and game.read(STATUS + 1) == 1:
            break
        game.act('WAIT 8')
    clear_monsters(game, keep=(0x36,) if grumble else ())
    place_link(game, 0x50, 0x7D, 'N')
    game.write(SHOVE_DIR, 0x88)
    game.write(SHOVE_DISTANCE, 0x20)
    assert moves(game) == {offered} and not game.is_allowed('WAIT 4'), game.legal
    game.act('MOVE {} {}'.format(*offered))
    assert (link(game), game.read(SHOVE_DIR)) == ((0x50, 0x7D - pixels), 0)
