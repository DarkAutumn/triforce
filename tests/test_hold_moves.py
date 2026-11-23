"""Round 40: the executor's `HoldMoves` switch is never an unrecorded input: `registry.hold_moves_mode` reads
`$TRIFORCE_HOLD_MOVES` as the Rust side does, and a chain's route header names it when it is on."""

from types import SimpleNamespace

import pytest

from triforce import registry, runner


@pytest.mark.parametrize('value, mode', [(None, 'off'), ('', 'off'), ('0', 'off'), ('1', 'same'), ('same', 'same'),
                                         ('all', 'all'), ('release', 'release'), ('ALL', 'off')])
def test_hold_moves_mode_reads_the_variable_as_the_executor_does(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv('TRIFORCE_HOLD_MOVES', raising=False)
    else:
        monkeypatch.setenv('TRIFORCE_HOLD_MOVES', value)
    assert registry.hold_moves_mode() == mode


def test_a_chain_header_names_the_switch_only_when_it_is_on(monkeypatch):
    route = SimpleNamespace(name='d3first', start_state='0_42c_0', power_on=None, checkpoint=None, terminal=None,
                            stop_step=None, clips=True, clips_off_from=None)
    monkeypatch.delenv('TRIFORCE_HOLD_MOVES', raising=False)
    assert 'hold_moves' not in runner.route_header(route)
    monkeypatch.setenv('TRIFORCE_HOLD_MOVES', 'all')
    assert runner.route_header(route)['hold_moves'] == 'all'
