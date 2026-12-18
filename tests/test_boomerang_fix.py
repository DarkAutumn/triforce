"""Dungeon 1's wooden boomerang taken out of saved states (``triforce.boomerang_fix``; the owner, Dec 13: "remove the
boomerang and set the bombs as selected"; B "on entry bombs -> recorder -> whatever|nothing")."""

import json

import pytest

from triforce import boomerang_fix as bf

from .conftest import require_state


def machine():
    """An empty RAM dict and its read/write (by CPU address)."""
    mem = {}
    return mem, (lambda a: mem.get(a, 0)), mem.__setitem__


@pytest.mark.parametrize('held, pick, want, selected', [
    ({bf.INV_BOMBS: 4, bf.INV_FLUTE: 1}, 4, 'bombs', bf.BOMB_SLOT),
    ({bf.INV_FLUTE: 1}, 4, 'recorder', bf.RECORDER_SLOT),
    ({}, 4, 'game', 4),          # the game's own pick (here the candle), written now
    ({}, 0, 'none', 0),          # no B item held: 0, as the game leaves it
])
def test_b_on_the_boomerang_goes_by_the_owners_preference(held, pick, want, selected):
    mem, read, write = machine()
    mem.update({bf.INV_BOOMERANG: 1, bf.SELECTED_ITEM: 0, **held})
    assert bf.fix(read, write, lambda: pick) == want
    assert mem[bf.INV_BOOMERANG] == 0 and mem[bf.SELECTED_ITEM] == selected


def test_b_on_another_item_or_a_magic_boomerang_is_kept_and_no_boomerang_is_no_write():
    mem, read, write = machine()
    mem.update({bf.INV_BOOMERANG: 1, bf.SELECTED_ITEM: 2, bf.INV_BOMBS: 4})
    assert bf.fix(read, write, lambda: 1) == 'kept' and mem[bf.SELECTED_ITEM] == 2 and mem[bf.INV_BOOMERANG] == 0
    mem.update({bf.INV_BOOMERANG: 1, bf.SELECTED_ITEM: 0, bf.INV_MAGIC_BOOMERANG: 1})
    assert bf.fix(read, write, lambda: 1) == 'kept' and mem[bf.SELECTED_ITEM] == 0
    mem = {bf.SELECTED_ITEM: 0, bf.INV_BOMBS: 4}
    assert bf.fix(mem.get, lambda a, v: pytest.fail(f"wrote ${a:03X}"), lambda: 1) is None


def test_a_boomerang_in_flight_is_refused_and_food_is_not_one():
    mem, read, write = machine()
    mem.update({bf.INV_BOOMERANG: 1, bf.SELECTED_ITEM: 0, bf.BOOMERANG_SLOT_STATE: 0x13})
    with pytest.raises(ValueError, match='in flight'):
        bf.fix(read, write, lambda: 0)
    assert mem[bf.INV_BOOMERANG] == 1
    mem[bf.BOOMERANG_SLOT_STATE] = 0x80      # food lying down
    assert bf.fix(read, write, lambda: 0) == 'none'


def test_the_games_own_pick_is_what_its_repair_makes_on_the_next_frame():
    """With neither bombs nor the recorder, B goes where the game's repair of an empty selection puts it
    (asm:StatusBar_EnsureSelectedItem, ``GameState.b_slot_repair``): the fixed machine, played on into the room (the
    repair runs every frame of play), keeps it."""
    from triforce._native import Game, Snapshot  # pylint: disable=import-outside-toplevel
    game = Game(seed=0)
    game.restore(Snapshot.from_state_file(require_state('d3first_5_24e_0').read_bytes()))
    for addr, value in ((bf.INV_BOOMERANG, 1), (bf.SELECTED_ITEM, 0), (bf.INV_BOMBS, 0), (bf.INV_FLUTE, 0),
                        (0x65B, 1), (0x65D, 0), (0x65E, 0), (0x65F, 0), (0x666, 0)):
        game.write(addr, value)    # test setup: the boomerang on B; of the other B items the blue candle at most
    what, fixed = bf.fix_state_bytes(bytes(game.save_state()))
    assert what == 'game'
    game.restore(Snapshot.from_state_file(fixed))
    assert (game.read(bf.INV_BOOMERANG), game.read(bf.SELECTED_ITEM)) == (0, 4)
    game.press(0, 120)
    assert game.read(bf.SELECTED_ITEM) == 4, "the game's own repair keeps it"


def test_a_tree_is_copied_with_its_route_states_fixed_and_nothing_else_changed(tmp_path):
    """A snapshot folder: the prefix's states holding the boomerang are fixed in those bytes alone (B on the bombs;
    with the old bytes put back the decoded file is the source's), the others and every other file copied byte for
    byte; the manifest counts them by family, lists each fixed file and the tracks inside 1:0x44. The pool's path
    gives the same manifest."""
    from triforce._native import Game, Snapshot  # pylint: disable=import-outside-toplevel
    game = Game(seed=0)
    game.restore(Snapshot.from_state_file(require_state('d3first_5_24e_0').read_bytes()))
    for addr, value in ((bf.INV_BOOMERANG, 1), (bf.SELECTED_ITEM, 0), (bf.INV_BOMBS, 3)):
        game.write(addr, value)    # test setup: the boomerang held and on B
    held = bytes(game.save_state())
    game.write(bf.INV_BOOMERANG, 0)
    plain = bytes(game.save_state())
    src = tmp_path / 'src'
    track = src / 'boss-digdogger' / 'd3first_5_24e_0'
    track.mkdir(parents=True)
    (track / '0000.state').write_bytes(held)
    (track / '0001.state').write_bytes(plain)
    (track / 'trajectory.json').write_text('{}')
    (src / 'boss-digdogger' / '5_24e_0').mkdir()
    (src / 'boss-digdogger' / '5_24e_0' / '0000.state').write_bytes(held)     # another route's: not ours
    (src / 'goriya' / 'd3first_1_44w_0').mkdir(parents=True)
    (src / 'goriya' / 'd3first_1_44w_0' / '0007.state').write_bytes(held)     # a point of 1:0x44's old fight
    manifest = bf.fix_tree(src, tmp_path / 'out', processes=1)
    out = tmp_path / 'out' / 'boss-digdogger'
    assert (out / '5_24e_0' / '0000.state').read_bytes() == held
    assert (out / 'd3first_5_24e_0' / '0001.state').read_bytes() == plain
    assert (out / 'd3first_5_24e_0' / 'trajectory.json').read_text() == '{}'
    game.restore(Snapshot.from_state_file((out / 'd3first_5_24e_0' / '0000.state').read_bytes()))
    assert (game.read(bf.INV_BOOMERANG), game.read(bf.SELECTED_ITEM), game.read(bf.INV_BOMBS)) == (0, 1, 3)
    game.write(bf.INV_BOOMERANG, 1)
    game.write(bf.SELECTED_ITEM, 0)
    assert bytes(game.snapshot().state_file()) == bytes(Snapshot.from_state_file(held).state_file())
    assert manifest['total'] == {'states': 3, 'fixed': 2, 'b_bombs': 2}
    assert manifest['by_family'] == {'boss-digdogger': {'states': 2, 'fixed': 1, 'b_bombs': 1},
                                     'goriya': {'states': 1, 'fixed': 1, 'b_bombs': 1}}
    assert manifest['files'] == {'boss-digdogger/d3first_5_24e_0/0000.state': 'bombs',
                                 'goriya/d3first_1_44w_0/0007.state': 'bombs'}
    assert manifest['in_0x44'] == ['goriya/d3first_1_44w_0']
    assert json.loads((tmp_path / 'out' / 'boomerang_fix.json').read_text())['note'] == bf.NOTE
    with pytest.raises(ValueError, match='exists'):
        bf.fix_tree(src, tmp_path / 'out', processes=1)
    pooled = bf.fix_tree(src, tmp_path / 'pooled', processes=2)
    assert {k: pooled[k] for k in ('total', 'by_family', 'files', 'in_0x44')} == \
        {k: manifest[k] for k in ('total', 'by_family', 'files', 'in_0x44')}
    # `check` reads every state of a snapshot: the source holds the boomerang in two route states (not in another
    # route's), the fixed copy in none.
    assert bf.check_tree(src, processes=1) == {'states': 3, 'holding': [
        'boss-digdogger/d3first_5_24e_0/0000.state', 'goriya/d3first_1_44w_0/0007.state']}
    assert bf.check_tree(tmp_path / 'out', processes=2) == {'states': 3, 'holding': []}
    assert (bf.main(['check', str(src)]), bf.main(['check', str(tmp_path / 'out')])) == (1, 0)


def test_a_state_that_cannot_be_fixed_fails_the_tree_and_writes_no_manifest(tmp_path):
    track = tmp_path / 'src' / 'goriya' / 'd3first_1_45w_0'
    track.mkdir(parents=True)
    (track / '0000.state').write_bytes(b'TFZSTATE not a state')
    with pytest.raises(ValueError, match='1 state files not fixed'):
        bf.fix_tree(tmp_path / 'src', tmp_path / 'out', processes=1)
    assert not (tmp_path / 'out' / 'boomerang_fix.json').exists()
    assert bf.main(['tree', str(tmp_path / 'src'), str(tmp_path / 'out2')]) == 1


def test_an_arrival_with_a_boomerang_in_flight_fails_the_tree_unless_dropped(tmp_path):
    """A harvest's arrival with the boomerang out (2.0.4.0's games threw it; 9x76 from S holds 38) is no state of a
    game without one: the tree fails, or with ``drop_in_flight`` leaves it out of OUT and lists it."""
    from triforce._native import Game, Snapshot  # pylint: disable=import-outside-toplevel
    game = Game(seed=0)
    game.restore(Snapshot.from_state_file(require_state('d3first_5_24e_0').read_bytes()))
    for addr, value in ((bf.INV_BOOMERANG, 1), (bf.BOOMERANG_SLOT_STATE, 0x12)):
        game.write(addr, value)    # test setup: the boomerang out
    door = tmp_path / 'src' / 'boss-digdogger'
    door.mkdir(parents=True)
    (door / 'd3first_5_24e_h1000_3.state').write_bytes(bytes(game.save_state()))
    with pytest.raises(ValueError, match='in flight'):
        bf.fix_tree(tmp_path / 'src', tmp_path / 'out', processes=1)
    manifest = bf.fix_tree(tmp_path / 'src', tmp_path / 'kept', processes=1, drop_in_flight=True)
    assert manifest['dropped_in_flight'] == ['boss-digdogger/d3first_5_24e_h1000_3.state']
    assert manifest['total'] == {'states': 1, 'dropped_in_flight': 1}
    assert not (tmp_path / 'kept' / 'boss-digdogger' / 'd3first_5_24e_h1000_3.state').exists()
