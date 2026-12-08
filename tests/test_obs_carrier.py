"""Observation schema 12 (docs/observation-2.0.2.0.md "2.0.3.0 (schema 12)" §6; the owner, Nov 30: which Gibdo or
Stalfos cannot drop is "hidden knowledge to the player and should be hidden knowledge to the agent"): what the watch
remembers of the monster in object slot 1, through ``_native.Watch.treasure_carrier_seen``, on ``d3first``'s own
states. The rule's consumers (the ``bomb_carrier`` column, the carrier targets, Metric B, the video's highlight) are
tested in Rust (``crates/env/tests/hidden_carrier.rs``, ``crates/pool/tests/zelda.rs``)."""

import numpy as np
import pytest

from triforce import _native

from .conftest import REPO_STATES_DIR, require_state

GAME_MODE = 0x12
FLAGS_5_66 = 0x6FF + 0x66       # levels 1-6's room flags; bit $10: the room's item taken
ITEM_TAKEN = 0x10


def _entered(name: str) -> np.ndarray:
    """The RAM (CPU RAM and PRG-RAM) of start state ``name`` once Link has control in its room."""
    require_state(name)
    game = _native.Game(seed=0, states_dir=str(REPO_STATES_DIR))
    game.load(name, randomize_rng=False)
    return np.asarray(game.ram(), dtype=np.uint8).copy()


@pytest.mark.parametrize('name, seen', [
    ('d3first_5_66s_0', True),      # the key rides the slot-1 Gibdo
    ('d3first_5_65e_0', True),      # the room's bombs do
    ('d3first_5_47s_0', False),     # a key hidden until the clear
    ('d3first_5_26e_0', False),
    ('d3first_1_33s_0', True),      # the key rides the slot-1 Stalfos
    ('d3first_1_33n_0', False),     # the same room after that key was taken
    ('d3first_1_53s_0', False),     # hidden until the clear
    ('d3first_1_63s_0', False),     # no treasure
])
def test_a_first_look_sees_the_treasure_on_the_monster_or_none(name, seen):
    assert _native.Watch().treasure_carrier_seen(_entered(name)[None]) == [seen]


def test_what_was_seen_holds_for_the_visit_and_no_longer():
    ram = _entered('d3first_5_66s_0')
    watch = _native.Watch()
    watch.frame(ram[None])
    # Link takes the key (the game sets the room's item-taken flag): nothing is drawn on the Gibdo any more.
    taken = ram.copy()
    taken[FLAGS_5_66] |= ITEM_TAKEN
    assert _native.Watch().treasure_carrier_seen(taken[None]) == [False], "a first look after the pickup can't tell"
    watch.frame(taken[None])
    assert watch.treasure_carrier_seen(taken[None]) == [True], "a player who saw it carry the key knows"
    # A scroll ends the visit; the room entered again with the key taken tells nothing.
    scroll = taken.copy()
    scroll[GAME_MODE] = 7
    watch.frame(scroll[None])
    assert watch.treasure_carrier_seen(np.stack([scroll, taken])) == [False, False]
    # A reset forgets, as a load does.
    watch.frame(ram[None])
    assert watch.treasure_carrier_seen(taken[None]) == [True]
    watch.reset()
    assert watch.treasure_carrier_seen(taken[None]) == [False]
