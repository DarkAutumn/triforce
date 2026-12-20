"""reward-play.py (``triforce.reward_play``, ``triforce.reward_play_view``; docs/reward-play.md), offscreen: the name
rules, a session played by scripted frames (its steps, totals, marks, files), the replay it saves (REWARDS, DECISIONS,
verifying), playback's totals equal to the session's, a savestate with its sidecar, the window's panels filled.  The
scoring itself is `crates/pool/tests/reward_play.rs`'s (the core check against the env)."""

import gc
import importlib.util
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402  pylint: disable=wrong-import-position

from triforce import _native, emu, reward_play, reward_play_view  # noqa: E402  pylint: disable=wrong-import-position

from .conftest import require_rom  # noqa: E402  pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parents[1]
LEFT, UP, DOWN, A = emu.LEFT, emu.UP, emu.DOWN, emu.A


def _load_script():
    spec = importlib.util.spec_from_file_location('reward_play_script', ROOT / 'reward-play.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def qt_dies_on_the_main_thread():
    yield
    gc.collect()


def play(session, pads):
    """Plays (pad, frames) pairs; the steps closed."""
    out = []
    for pad, frames in pads:
        for _ in range(frames):
            step = session.step(pad)
            if step is not None:
                out.append(step)
    return out


# WAIT 8 and MOVE W 16 as the executor plays them (8 still frames and the closing one; 16 walked), then a 30-frame walk
# N (MOVE 32: near), a 18-frame walk S (MOVE 16: near).
SCRIPT = [(0, 9), (LEFT, 16), (0, 5), (UP, 30), (0, 4), (DOWN, 18), (0, 12)]


def test_names_are_the_runs_rules():
    assert reward_play.check_name('link') == 'LINK'
    assert reward_play.check_name('A1 B') == 'A1 B'
    for bad in ('', 'NINECHARS', 'LI-NK'):
        with pytest.raises(ValueError):
            reward_play.check_name(bad)
    with pytest.raises(ValueError, match='second quest'):
        reward_play.check_name('ZELDA')
    assert reward_play.check_name('zelda', second_quest=True) == 'ZELDA'


def test_the_command_line_refuses_zelda_unless_asked():
    script = _load_script()
    parser = script.build_parser()
    args = parser.parse_args([])
    assert (args.route, args.name, args.second_quest) == ('d2first', 'LINK', False)
    with pytest.raises(SystemExit):
        script.session_of(parser, parser.parse_args(['--name', 'ZELDA']))
    with pytest.raises(SystemExit):
        script.session_of(parser, parser.parse_args(['3']))


def test_a_session_from_power_on_is_scored_saved_and_played_back(tmp_path):
    require_rom()
    session = reward_play.PlaySession('d2first', tmp_path)
    session.start_power_on('LINK')
    start = session.frames
    steps = play(session, SCRIPT)
    assert len(steps) >= 5
    assert [s.action.split()[0] for s in steps][:2] == ['WAIT', 'MOVE']
    assert steps[0].action.startswith('WAIT') and steps[0].exact, steps[0]
    assert steps[1].action == 'MOVE W 16' and steps[1].frames == 16 and steps[1].exact
    assert all(s.family == 'ow-start' and s.route_step == 0 for s in steps), [(s.family, s.route_step) for s in steps]
    walk = next(s for s in steps if s.action.startswith('MOVE N'))
    assert walk.action == 'MOVE N 32' and walk.frames == 30 and not walk.exact and walk.network is not None
    now = session.now()
    assert now['room'] == 'ox77' and now['family'] == 'ow-start' and now['objective']
    mark = session.mark('the walk N pays nothing?')
    assert mark.step == steps[-1].index and mark.room == 'ox77'

    path = session.save()
    assert session.frames == start + sum(n for _, n in SCRIPT)
    data = path.read_bytes()
    _native.replay_verify(data)
    recording = _native.Replay(data)
    assert recording.meta['kind'] == 'human'
    paid = sum(s.total for s in session.steps)
    assert sum(v for _, _, v in recording.rewards()) == pytest.approx(paid, abs=1e-4)
    assert len(recording.decisions()['frame']) == len(session.steps)
    summary = json.loads(path.with_suffix('.summary.json').read_text())
    assert summary['steps'] == len(session.steps) and summary['totals']['session_total'] == pytest.approx(paid)
    assert 'the walk N pays nothing?' in path.with_suffix('.md').read_text()
    assert 'the walk N pays nothing?' in (tmp_path / reward_play.MARKS_FILE).read_text()
    session.save()                                # a second save appends no mark twice
    assert (tmp_path / reward_play.MARKS_FILE).read_text().count('the walk N pays nothing?') == 1

    back = reward_play.Recording(path)
    assert [s.action for s in back.steps] == [s.action for s in session.steps]
    assert dict(back.totals.session) == pytest.approx(dict(session.totals.session))
    assert [m.text for m in back.marks] == ['the walk N pays nothing?']


def test_a_savestate_keeps_its_route_step(tmp_path):
    require_rom()
    session = reward_play.PlaySession('d2first', tmp_path, network=False)
    session.start_power_on('LINK')
    play(session, [(0, 5), (LEFT, 12)])
    state = session.save_state()
    facts = json.loads(state.with_suffix('.json').read_text())
    assert facts['route'] == 'd2first' and facts['route_step'] == 0
    play(session, [(UP, 30)])
    session.load_state(state)
    steps = play(session, [(0, 3), (LEFT, 8), (0, 2)])
    assert steps and steps[-1].route_step == 0
    other = reward_play.PlaySession('d2first', tmp_path, network=False)
    other.start_state(state)
    assert other.now()['route_step'] == 0


def test_the_window_fills_its_panels(qapp, tmp_path):
    require_rom()
    session = reward_play.PlaySession('d2first', tmp_path)
    session.start_power_on('LINK')
    session.set_sound = lambda on, speed=1.0: None
    window = reward_play_view.Window(session, scale=2, sound=False, timer=False)
    assert window.paused
    window.press('LEFT')                       # a game button starts the game
    assert not window.paused
    for _ in range(25):
        window.run_frame()
    window.release('LEFT')
    for _ in range(10):
        window.run_frame()
    window.press('UP')                         # closes the still frames' WAIT
    for _ in range(6):
        window.run_frame()
    window.release('UP')
    window.press('RIGHT')                      # held as the mark's dialog opens, released into the dialog
    window.ask_mark('weird')
    assert not window.held and window.buttons() == 0
    window.refresh(force=True)
    assert window.log.rowCount() >= 2
    assert window.session_terms.rowCount() >= 1
    assert window.marks.rowCount() == 1
    actions = [window.log.item(row, 3).text() for row in range(window.log.rowCount())]
    assert 'ox77' in window.now_card.text() and any(a.startswith('MOVE W') for a in actions), actions
    image = reward_play_view.offscreen_image(window)
    assert image.width() > 1000
    picture = window.game.picture
    assert any(picture.pixelColor(x, y).value() > 0 for x in range(0, 256, 16) for y in range(64, 240, 16)), \
        "the game's picture is drawn"
    window.press('PAUSE')
    path = window.save()
    assert path is not None and path.exists()

    playback = reward_play_view.Window(reward_play.Recording(path), scale=2, sound=False, timer=False)
    playback.press('PAUSE')
    middle = session.steps[1].end                            # the panels follow the replay: two steps closed here
    for _ in range(middle):
        playback.run_frame()
    playback.refresh(force=True)
    assert playback.frame == middle and playback.log.rowCount() == 2
    for _ in range(session.frames - middle):
        playback.run_frame()
    playback.refresh(force=True)
    assert playback.log.rowCount() == len(session.steps)   # the save closed the open step
    assert 'hearts <b>3/3</b>' in playback.now_card.text()  # read from the replay's machine
