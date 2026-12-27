"""The training GUI's Run plan tab and web view (docs/run-plan.md §6): ``runplan_board.board_layout``'s geometry and
connectors (no display), the icon and colour of every state (never green), ``/api/runplan``, and the tab built
offscreen."""

import colorsys
import importlib.util
import json
import os
import time
import urllib.request
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from triforce import runplan as rp  # noqa: E402
from triforce import runplan_board as board  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_gui_runplan', ROOT / 'training-gui.py')
gui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gui)

NOW = 1765300000.0


NOW = 1765300000.0


@pytest.fixture(autouse=True)
def queue_dir(tmp_path_factory, monkeypatch):
    """Every test's own queue folder (``$TRIFORCE_QUEUE_DIR``: ``queue.db`` and ``plan.db``) and a made-up load: the
    tests never read the machine's queue or plan."""
    directory = tmp_path_factory.mktemp('queue')
    monkeypatch.setenv(gui.jobqueue.QUEUE_DIR_ENV, str(directory))
    (directory / 'loadavg').write_text('3.00 1.00 1.00 2/900 4242\n', encoding='utf-8')
    monkeypatch.setenv(gui.jobline.LOADAVG_ENV, str(directory / 'loadavg'))
    return directory


def counts(**given) -> dict:
    return {state: given.get(state, 0) for state in ('planned', 'ready', 'in_progress', 'blocked', 'done', 'cancelled')}


def looks(**given) -> dict:
    return {look: given.get(look, 0) for look in ('planned', 'ready', 'in_progress', 'queued', 'no_job', 'blocked',
                                                  'done', 'cancelled')}


def target(left=0, refs=(), head=None, last_leg=None, eta='') -> dict:
    return {'left': left, 'blockers': {'ref': {}, 'state': 'open', 'text': '', 'repeat': False, 'children': []},
            'frontier': [], 'long_pole': {'refs': list(refs), 'seconds': 0.0, 'unknown': 0, 'text': ''},
            'eta_text': eta, 'head': head, 'head_text': '', 'last_leg': last_leg}


def phase(key, position, state, items, gate=(), **fields) -> dict:
    shown = fields.pop('counts', counts())
    return {'key': key, 'title': key.title(), 'description': '', 'position': position, 'state': state,
            'rests_on': None, 'gate': [{'ref': ref, 'finished': done, 'backwards': False} for ref, done in gate],
            'gate_met': all(done for _, done in gate), 'gate_text': fields.pop('gate_text', ''), 'items': items,
            'closing': None, 'counts': shown, 'looks': fields.pop('looks', looks(**shown)),
            'target': fields.pop('target', target()), **fields}


def item(item_id, phase_key, position, state, title=None, **fields) -> dict:
    return {'id': item_id, 'key': None, 'title': title or f"Item {item_id}", 'description': '', 'phase': phase_key,
            'position': position, 'owner': fields.pop('owner', 'Lead'), 'stored': 'todo', 'state': state,
            'look': fields.pop('look', state),
            'finished': state == 'done', 'closing': False, 'manual': False, 'auto_done': False, 'hold': None,
            'blocked_text': fields.pop('blocked_text', None), 'marks': fields.pop('marks', []),
            'estimate': None, 'time_left': None, 'time_left_text': '', 'over_estimate': False,
            'created_ts': NOW - 9000, 'created_by': 'Lead', 'started_ts': None, 'ended_ts': None, 'done_note': None,
            'cancel_reason': None, 'anyway': None, 'waits_for': fields.pop('waits_for', []),
            'needed_by': fields.pop('needed_by', []), 'jobs': fields.pop('jobs', []), 'links': [],
            'blockers': fields.pop('blockers', {'ref': {'item': item_id}, 'state': state, 'text': '',
                                                'repeat': False, 'children': []}),
            'frontier': [], 'events': [], **fields}


def plan_fixture() -> dict:
    """Four phases in the documented shape: build done (two items), data active (#3 running a job, #4 done, #5
    held, #6 cancelled), stage1 waiting on data and #5 (#7 needs #5 and #3), ppo empty; the long pole to stage1 is
    #3 then #7's chain through #5."""
    start = lambda key: {'phase': key, 'node': 'start'}       # noqa: E731
    end = lambda key: {'phase': key, 'node': 'end'}           # noqa: E731
    blocked_tree = {'ref': {'item': 7}, 'state': 'planned', 'text': '#7', 'repeat': False, 'children': [
        {'ref': {'item': 5}, 'state': 'blocked', 'text': '#5 held', 'repeat': False, 'children': []},
        {'ref': start('stage1'), 'state': 'waiting', 'text': 'stage1', 'repeat': False, 'children': [
            {'ref': end('data'), 'state': 'active', 'text': 'data', 'repeat': False, 'children': [
                {'ref': {'item': 3}, 'state': 'in_progress', 'text': '#3', 'repeat': False, 'children': []}]}]}]}
    job = {'job': 5501, 'name': 'Stage90-tracks-all', 'linked_ts': NOW - 1200, 'linked_by': 'Stage90',
           'current': True, 'answered': False, 'removed': False, 'status': 'running',
           'row': {'id': 5501, 'status': 'running', 'admitted_ts': NOW - 1200, 'estimate': 3600.0,
                   'progress': {'steps': {'done': 150, 'total': 250, 'unit': 'steps', 'rate': 0.0416667,
                                          'ts': NOW - 5}}},
           'tags': 'RUNNING regular 20m of ~1h00m', 'time_left': 2400.0, 'time_left_text': '~40m',
           'once_it_starts': False, 'overrun': False, 'slow': None, 'failure': None}
    return {
        'plan': {'id': 1, 'version': '2.0.4.0', 'title': '2.0.4.0', 'doc': 'docs/retrospectives/2.0.4.md',
                 'status': 'active', 'created_ts': NOW - 9000, 'created_by': 'Lead'},
        'now': NOW, 'queue': 'ok', 'inconsistent': None,
        'counts': counts(planned=1, in_progress=1, blocked=1, done=3, cancelled=1),
        'looks': looks(planned=1, in_progress=1, blocked=1, done=3, cancelled=1),
        'default_target': 'stage1',
        'phases': [
            phase('build', 1, 'done', [1, 2], counts=counts(done=2)),
            phase('data', 2, 'active', [3, 4, 5, 6], gate=[(end('build'), True)],
                  counts=counts(in_progress=1, done=1, blocked=1, cancelled=1)),
            phase('stage1', 3, 'waiting', [7], gate=[(end('data'), False), ({'item': 5}, False)],
                  gate_text='waiting on data, #5 Fixes', counts=counts(planned=1),
                  target=target(2, [{'item': 3}, {'item': 7}], {'item': 3}, eta='at the earliest 40m')),
            phase('ppo', 4, 'empty', [], gate=[(end('stage1'), False)], gate_text='waiting on stage1'),
        ],
        'items': [
            item(1, 'build', 1, 'done'), item(2, 'build', 2, 'done'),
            item(3, 'data', 1, 'in_progress', 'Tracks rebuilt and pinned', owner='Stage90', jobs=[job],
                 time_left_text='~40m', started_ts=NOW - 1200,
                 needed_by=[{'ref': {'item': 7}, 'why': 'depends'}, {'ref': end('data'), 'why': 'phase'}]),
            item(4, 'data', 2, 'done', marks=[{'mark': 'anyway', 'text': 'walked early', 'root': None}]),
            item(5, 'data', 3, 'blocked', 'Fixes', owner='GanonScout',
                 blocked_text="the owner's ruling on the boomerang",
                 needed_by=[{'ref': {'item': 7}, 'why': 'depends'}, {'ref': start('stage1'), 'why': 'gate'}]),
            item(6, 'data', 4, 'cancelled'),
            item(7, 'stage1', 1, 'planned', 'Teacher: ganon', owner='GanonScout',
                 waits_for=[{'ref': {'item': 5}, 'finished': False, 'why': 'depends'},
                            {'ref': {'item': 3}, 'finished': False, 'why': 'depends'},
                            {'ref': start('stage1'), 'finished': False, 'why': 'phase'}],
                 blockers=blocked_tree),
        ],
        'now_strip': {'running': [3], 'ready': [], 'blocked': [5], 'results_in': []},
        'unplanned': [{'job': 5510, 'name': 'Foo-x-y', 'agent': 'Foo', 'status': 'running',
                       'admitted_ts': NOW - 720}],
        'who': [],
    }


def document(*plans, error=None, others=()) -> dict:
    return {'format': 1, 'now': NOW, 'error': error, 'plans': list(plans), 'others': list(others)}


# ---------------------------------------------------------------------------------------------------- the layout

def test_board_layout_places_columns_in_phase_order_and_folds_done_phases():
    layout = board.board_layout(plan_fixture(), 1200)
    columns = layout['columns']
    assert [column['key'] for column in columns] == ['build', 'data', 'stage1', 'ppo']
    lefts = [column['rect'][0] for column in columns]
    assert lefts == sorted(lefts) and lefts[0] == board.MARGIN
    for left, right in zip(columns, columns[1:]):
        assert right['rect'][0] == pytest.approx(left['rect'][0] + left['rect'][2] + board.COL_GAP)
    build = columns[0]
    assert build['folded'] and build['rect'][2] == board.FOLDED_W
    assert not any(card['phase'] == 'build' for card in layout['cards'])     # a folded phase shows its head only
    assert layout['scroll_to'] == pytest.approx(columns[1]['rect'][0] - board.MARGIN)   # the first not done
    # unfolded on a click
    opened = board.board_layout(plan_fixture(), 1200, unfolded={'build'})
    assert not opened['columns'][0]['folded'] and [card['item'] for card in opened['cards']][:2] == [1, 2]


def test_board_layout_stacks_cards_in_order_and_folds_cancelled_ones():
    layout = board.board_layout(plan_fixture(), 1200)
    data = [card for card in layout['cards'] if card['phase'] == 'data']
    assert [card['item'] for card in data] == [3, 4, 5]                      # #6 cancelled: folded away
    tops = [card['rect'][1] for card in data]
    assert tops[0] == board.MARGIN + board.HEAD_H + board.CARD_GAP
    assert all(b - a == board.CARD_H + board.CARD_GAP for a, b in zip(tops, tops[1:]))
    column = next(column for column in layout['columns'] if column['key'] == 'data')
    assert column['cancelled']['count'] == 1 and column['cancelled']['rect'][1] > tops[-1]
    shown = board.board_layout(plan_fixture(), 1200, unfolded={'data'})
    assert [card['item'] for card in shown['cards'] if card['phase'] == 'data'] == [3, 4, 5, 6]
    assert all(card['rect'][1] + card['rect'][3] <= layout['height'] for card in layout['cards'])


def test_board_layout_widens_columns_to_the_width_and_keeps_a_minimum():
    narrow = board.board_layout(plan_fixture(), 300)
    wide = board.board_layout(plan_fixture(), 3000)
    open_width = lambda layout: layout['columns'][1]['rect'][2]     # noqa: E731
    assert open_width(narrow) == board.COL_W and open_width(wide) == board.COL_MAX
    assert narrow['width'] > 300            # it scrolls
    assert board.board_layout({}, 900)['columns'] == []


def test_board_layout_draws_the_long_pole_to_the_target_and_stars_its_cards():
    layout = board.board_layout(plan_fixture(), 1200)
    assert layout['target'] == 'stage1'
    assert [column['key'] for column in layout['columns'] if column['target']] == ['stage1']
    pole = [connector for connector in layout['connectors'] if connector['kind'] == 'pole']
    assert [(c['from'], c['to']) for c in pole] == [({'item': 3}, {'item': 7}),
                                                     ({'item': 7}, {'phase': 'stage1', 'node': 'start'})]
    cards = {card['item']: card for card in layout['cards']}
    assert cards[3]['pole'] and cards[7]['pole'] and cards[3]['head'] and not cards[5]['pole']
    # #3 (data) to #7 (stage1): out of #3's right edge, into #7's left edge
    start, _, _, end = pole[0]['points']
    x, y, w, h = cards[3]['rect']
    assert start == (x + w, y + h / 2)
    x, y, w, h = cards[7]['rect']
    assert end == (x, y + h / 2)
    # the last leg into the target's own column: #7 to its head, in one column, bows out to the right
    start, c1, c2, end = pole[1]['points']
    head = next(column['head'] for column in layout['columns'] if column['key'] == 'stage1')
    assert end == (head[0] + head[2], head[1] + head[3] / 2) and c1[0] > start[0] and c2[0] > end[0]
    # another target: its own pole (none: ppo's long pole is empty)
    assert not [c for c in board.board_layout(plan_fixture(), 1200, target='ppo')['connectors']
                if c['kind'] == 'pole']
    assert board.board_layout(plan_fixture(), 1200, target='ppo')['target'] == 'ppo'


def test_board_layout_draws_gates_between_heads_and_the_selected_cards_connectors():
    layout = board.board_layout(plan_fixture(), 1200)
    gates = [(c['from'], c['to'], c['finished']) for c in layout['connectors'] if c['kind'] == 'gate']
    assert ({'phase': 'build', 'node': 'end'}, {'phase': 'data', 'node': 'start'}, True) in gates
    assert ({'item': 5}, {'phase': 'stage1', 'node': 'start'}, False) in gates
    assert not [c for c in layout['connectors'] if c['kind'] in ('selected', 'blocked')]   # nothing selected

    selected = board.board_layout(plan_fixture(), 1200, selected=7)
    kinds = {}
    for connector in selected['connectors']:
        kinds.setdefault(connector['kind'], []).append((connector['from'], connector['to']))
    assert sorted(kinds['selected'], key=str) == sorted([({'item': 5}, {'item': 7}), ({'item': 3}, {'item': 7})],
                                                        key=str)
    # the chain from #7 to the blocked #5: dashed, in the bad colour
    assert kinds['blocked'] == [({'item': 5}, {'item': 7})]
    cards = {card['item']: card for card in selected['cards']}
    assert cards[7]['selected'] and cards[5]['related'] and cards[3]['related'] and not cards[4]['related']
    # the pole is drawn last (on top)
    order = [connector['kind'] for connector in selected['connectors']]
    assert order == sorted(order, key=board.KIND_ORDER.index)
    # #5 to #7 within reach of the backwards rule: #7 sits right of #5, so forwards
    assert not any(c['backwards'] for c in selected['connectors'])


def test_a_connector_to_a_folded_item_ends_at_its_phases_head():
    plan = plan_fixture()
    plan['phases'][2]['gate'].append({'ref': {'item': 1}, 'finished': True, 'backwards': False})
    layout = board.board_layout(plan, 1200)
    gate = next(c for c in layout['connectors'] if c['from'] == {'item': 1})
    head = layout['columns'][0]['head']
    assert gate['points'][0] == (head[0] + head[2], head[1] + head[3] / 2)


# ------------------------------------------------------------------------------------------- colours and icons

def hue_is_green(color: str) -> bool:
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    return saturation > 0.25 and 0.2 < hue < 0.47 and green > max(red, blue)


def test_every_state_and_mark_has_its_own_icon_and_a_colour_that_is_never_green(qapp):
    table = {'done': ('✓', 'ok'), 'in_progress': ('▶', 'accent'), 'queued': ('◷', 'accent'),
             'no_job': ('▷', 'accent'), 'ready': ('●', 'warn'), 'planned': ('○', 'idle'), 'blocked': ('■', 'bad'),
             'cancelled': ('✕', 'faint')}
    assert {state: board.STATES[state][:2] for state in board.STATES} == table          # the design's table
    assert set(board.STATES) == set(rp.LOOKS) == set(board.STATE_ORDER) == set(board.STATE_WORDS)
    assert {look: rp.ICON[look] for look in rp.LOOKS} == {look: board.STATES[look][0] for look in rp.LOOKS}
    assert {mark: board.MARKS[mark][:2] for mark in ('results_in', 'out_of_order', 'anyway')} == {
        'results_in': ('✓?', 'warn'), 'out_of_order': ('↯', 'warn'), 'anyway': ('!', 'text')}
    icons = [icon for icon, _, _ in board.STATES.values()]
    assert len(set(icons)) == len(icons)            # no state told by colour alone
    assert len({icon for icon, _, _ in board.PHASES.values()}) == len(board.PHASES)
    for table in (board.STATES, board.MARKS, board.PHASES):
        for state, (_, name, _) in table.items():
            color = getattr(gui.C, name).name()
            assert not hue_is_green(color), (state, name, color)
    assert gui.plan_look('done')[1] == gui.C.ok and gui.plan_look('blocked')[1] == gui.C.bad
    assert gui.plan_look('ready')[1] == gui.C.warn
    # the whole palette the run plan draws from is green-free
    for name in gui.WEB_PALETTE:
        assert not hue_is_green(getattr(gui.C, name).name()), name


def test_the_segmented_bar_orders_states_and_leaves_empty_ones_out():
    assert board.segments(counts(planned=4, done=2, blocked=1)) == [('done', 2), ('blocked', 1), ('planned', 4)]
    assert board.segments(counts()) == []


# -------------------------------------------------------------------------------------------------- the tab

@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_the_tab_draws_the_plan_line_target_line_now_strip_board_and_detail(qapp):
    tab = gui.RunPlanTab()
    tab.resize(1400, 900)
    tab.show()
    tab.show_document(document(plan_fixture(), others=[{'id': 2, 'version': '2.0.3.0', 'status': 'landed',
                                                        'title': '2.0.3.0'}]))
    qapp.processEvents()
    assert not tab.message.isVisible()
    assert [tab.plan_combo.itemText(i) for i in range(tab.plan_combo.count())] == [
        '2.0.4.0  ·  active', '2.0.3.0  ·  landed']
    assert tab.plan_bar.counts['done'] == 3
    assert tab.target_combo.currentData() == 'stage1'
    assert tab.target_text.text() == '2 items ahead · at the earliest 40m'
    assert tab.target_lines.texts()[0].startswith('head: ') and tab.target_lines.lines[0]['key'] == 3
    assert tab.target_lines.texts()[1] == 'last leg: not yet'
    # NOW: #3 running with its job's counter drawn as the queue's cards draw it; #5 blocked with why
    running, = tab.now.running
    assert running.key == 3 and running.head.texts() == ['#3 Tracks rebuilt and pinned  ·  Stage90']
    assert [bar.counter['numbers'] for bar in running.bars] == ['150 / 250 steps']
    assert tab.now.lists['blocked'].texts() == ['#5 Fixes  (GanonScout)', "the owner's ruling on the boomerang"]
    assert tab.now.lists['ready'].texts() == ['none']
    assert tab.unplanned.text().startswith('not in the plan: job #5510 Foo-x-y (running')
    # the board, laid out by board_layout
    assert tab.board.layout_['target'] == 'stage1' and len(tab.board.layout_['cards']) == 4
    # a click on #7 (from anywhere) selects it: its detail and its connectors
    tab.select(7)
    assert tab.board.selection == 7
    assert tab.detail.head.texts()[0] == '#7 Teacher: ganon'
    assert 'WAITS FOR' in tab.detail.head.texts() and 'BLOCKERS' in tab.detail.head.texts()
    assert any(c['kind'] == 'blocked' for c in tab.board.layout_['connectors'])
    # another target is view state only
    tab.target_combo.setCurrentIndex(tab.target_combo.findData('ppo'))
    tab._target_picked(tab.target_combo.currentIndex())
    assert tab.board.layout_['target'] == 'ppo' and tab.targets['2.0.4.0'] == 'ppo'
    # it paints without a screen
    image = tab.grab()
    assert not image.isNull() and image.width() >= 1000


def test_the_tab_draws_its_empty_and_error_states(qapp):
    tab = gui.RunPlanTab()
    tab.show_document(document(error='no run plan yet: triforce plan new VERSION'))
    assert not tab.message.isHidden() and 'no run plan yet' in tab.message.text() and tab.body.isHidden()
    tab.show_document(document())
    assert 'no active run plan' in tab.message.text()
    tab.show_document(document(others=[{'id': 2, 'version': '2.0.3.0', 'status': 'landed', 'title': ''}]))
    assert 'pick a closed one' in tab.message.text() and tab.plan_combo.count() == 1
    unreadable = plan_fixture()
    unreadable['queue'] = 'unreadable'
    tab.show_document(document(unreadable))
    assert 'queue unreadable' in tab.plan_status.text()
    assert gui.counter_color(unreadable, unreadable['items'][2]['jobs'][0], NOW) == gui.C.faint
    inconsistent = plan_fixture()
    inconsistent['inconsistent'] = 'a cycle: #1 → #2 → #1'
    tab.show_document(document(inconsistent))
    assert 'the record is inconsistent: a cycle' in tab.message.text()


def icon_image(icon: str, clock: float, monkeypatch):
    """``paint_plan_icon``'s ``icon`` alone, gold, 40 pixels, at ``clock`` (``time.monotonic``)."""
    from PySide6.QtGui import QImage
    monkeypatch.setattr(gui.time, 'monotonic', lambda: clock)
    image = QImage(40, 40, QImage.Format.Format_ARGB32)
    image.fill(0)
    p = gui.QPainter(image)
    p.setRenderHint(gui.QPainter.RenderHint.Antialiasing)
    gui.paint_plan_icon(p, gui.QPointF(20, 20), icon, gui.C.accent, 16)
    p.end()
    return image


def queued_fixture() -> dict:
    """``plan_fixture`` with two more items of phase data in progress: #8 its job queued, #9 no job."""
    plan = plan_fixture()
    running = plan['items'][2]['jobs'][0]
    waiting = {**running, 'job': 5520, 'status': 'queued', 'tags': 'QUEUED after #5501', 'time_left': None,
               'time_left_text': '', 'once_it_starts': True,
               'row': {'id': 5520, 'status': 'queued', 'queued_ts': NOW - 600, 'estimate': 3600.0}}
    plan['items'] += [item(8, 'data', 5, 'in_progress', 'Recording', look='queued', jobs=[waiting]),
                      item(9, 'data', 6, 'in_progress', 'Hand fixes', look='no_job', started_ts=NOW - 300)]
    data = plan['phases'][1]
    data['items'] += [8, 9]
    data['counts'] = counts(in_progress=3, done=1, blocked=1, cancelled=1)
    data['looks'] = looks(in_progress=1, queued=1, no_job=1, done=1, blocked=1, cancelled=1)
    plan['counts'] = counts(planned=1, in_progress=3, blocked=1, done=3, cancelled=1)
    plan['looks'] = looks(planned=1, in_progress=1, queued=1, no_job=1, blocked=1, done=3, cancelled=1)
    plan['now_strip']['running'] = [3, 9, 8]
    return plan


def test_running_queued_and_jobless_items_look_different_in_the_tab_and_the_web_view(qapp, monkeypatch):
    """The owner, Dec 20: queued items are not drawn as running ones.  ▶ turns; ◷ (queued) and ▷ (no job) are other
    shapes and still."""
    running, queued, jobless = (icon_image(icon, 1.0, monkeypatch) for icon in ('▶', '◷', '▷'))
    assert running != queued and running != jobless and queued != jobless
    assert icon_image('▶', 1.3, monkeypatch) != running                  # the running one turns
    assert icon_image('◷', 1.3, monkeypatch) == queued and icon_image('▷', 1.3, monkeypatch) == jobless
    assert gui.JOB_LOOKS['queued'] == 'queued' and gui.JOB_LOOKS['running'] == 'in_progress'

    plan = queued_fixture()
    tab = gui.RunPlanTab()
    tab.resize(1400, 900)
    tab.show()
    tab.show_document(document(plan))
    qapp.processEvents()
    assert tab.now.heads['running'].texts() == ['IN PROGRESS   3', '1 running a job', '1 no job running',
                                                '1 queued, waiting']
    assert [line['icon'][0] for line in tab.now.heads['running'].lines[1:]] == ['▶', '▷', '◷']
    assert [card.key for card in tab.now.running] == [3, 9, 8]
    assert [(line['icon'] or [None])[0] for line in tab.now.running[2].head.lines] == ['◷', None]
    assert tab.now.running[2].head.texts()[1] == 'job #5520 queued, waiting'
    assert tab.plan_bar.counts == plan['looks']
    assert [state for state, _ in board.segments(plan['phases'][1]['looks'])] == [
        'done', 'in_progress', 'no_job', 'queued', 'blocked', 'cancelled']
    assert tab.board.animating()
    tab.select(8)
    assert tab.detail.head.lines[0]['icon'][0] == '◷' and tab.detail.head.texts()[1].startswith('in progress, queued')
    assert 'in progress, queued · Lead' in gui.item_tip(gui.plan_item(plan, 8))
    assert not tab.grab().isNull()
    # nothing runs: nothing turns
    still = queued_fixture()
    still['items'][2]['look'] = 'queued'
    tab.show_document(document(still))
    assert not tab.board.animating()

    page = gui.web_runplan(document(plan), NOW)['plans'][0]
    assert [line['text'] for line in page['view']['running_heads']] == ['1 running a job', '1 no job running',
                                                                       '1 queued, waiting']
    assert {entry['id']: entry['look'] for entry in page['items'] if entry['id'] in (3, 8, 9)} == {
        3: 'in_progress', 8: 'queued', 9: 'no_job'}
    html = gui.web_page().decode()
    assert '"queued": ["◷", "accent", "outline"]' in html and '"no_job": ["▷", "accent", "solid"]' in html
    assert 'lookIcon(item.look' in html and 'phase.looks' in html and 'plan.view.running_heads' in html


def test_picking_a_closed_plan_asks_the_next_scan_for_it(qapp):
    tab = gui.RunPlanTab()
    asked = []
    tab.wants_scan.connect(lambda: asked.append(tab.versions))
    tab.show_document(document(plan_fixture(), others=[{'id': 2, 'version': '2.0.3.0', 'status': 'landed',
                                                        'title': ''}]))
    tab._plan_picked(tab.plan_combo.findData('2.0.3.0'))
    assert asked == [('2.0.3.0',)]


def test_the_window_has_jobs_and_run_plan_tabs_and_reads_the_plan_only_while_shown(qapp, tmp_path, monkeypatch):
    read = []
    original = gui.read_queue

    def spy(now, recent=gui.RECENT_SECONDS, plan_versions=None):
        read.append(plan_versions)
        return original(now, recent, plan_versions)
    monkeypatch.setattr(gui, 'read_queue', spy)
    window = gui.Window(tmp_path)
    try:
        assert [window.page_tabs.tabText(i) for i in range(window.page_tabs.count())] == ['Jobs', 'Run plan']
        assert read == [None] and window.pages.currentIndex() == 0
        window.show()
        window.page_tabs.setCurrentIndex(1)
        assert read[-1] == () and window.pages.currentWidget() is window.run_plan
        assert window.run_plan.document['error']        # no plan.db in the test's queue folder
        window.page_tabs.setCurrentIndex(0)
        window._scan()
        assert read[-1] is None and window.pages.currentIndex() == 0
    finally:
        window.close()


def queue_job(directory: Path, now: float, **fields) -> tuple[int, int]:
    """A running job in the test's queue, its wrapper's lock held (so the GUI's sweep keeps it alive): (id, lock)."""
    row = {'agent': 'Stage90', 'task': 'tracks', 'subtask': 'all', 'verb': 'run', 'priority': 2, 'kind': 'script',
           'command': ['python', 'tracks.py'], 'cwd': str(ROOT), 'checkout': str(ROOT), 'status': 'running',
           'place': 'regular-1', 'queued_ts': now - 1300, 'admitted_ts': now - 1200, 'estimate': 3600.0,
           'name': 'Stage90-tracks-all', **fields}
    con = gui.jobqueue.connect(directory)
    try:
        job_id = con.execute("INSERT INTO jobs (status, priority) VALUES ('queued', 2)").lastrowid
        gui.jobqueue.update(con, job_id, **row)
    finally:
        con.close()
    return job_id, gui.jobqueue.take_lock(gui.jobqueue.lock_path(directory, f'job-{job_id}'))


def test_the_tab_and_the_web_view_draw_a_plan_made_through_the_cli(qapp, queue_dir):
    """A real ``plan.db`` in the test's queue folder, made with ``triforce plan``; the window's queue read builds its
    document around the queue transaction (the linked job's row beside, not among, the jobs listed)."""
    from triforce import runplan_cli
    now = time.time()
    job_id, lock = queue_job(queue_dir, now, progress={'tracks': {'done': 150, 'total': 250, 'unit': 'tracks',
                                                                  'rate': 0.0625, 'ts': now - 2}})
    try:
        def plan(*args, agent='Lead'):
            assert runplan_cli.main([*map(str, args), '--agent', agent]) == 0, args
        plan('new', '2.0.4.0', '--template', 'none')
        plan('phase', 'add', 'data', '--title', 'Data', '--no-gate')
        plan('phase', 'add', 'stage1', '--title', 'Stage 1', '--on-phase', 'data')
        plan('phase', 'add', 'ppo', '--title', 'PPO arms', '--on-phase', 'stage1')
        plan('add', 'data', 'Tracks rebuilt', '--key', 'tracks', '--owner', 'Stage90', '--estimate', '1h')
        plan('add', 'data', "Ganon's fixes", '--key', 'fixes', '--owner', 'GanonScout')
        plan('add', 'stage1', 'Teacher: ganon', '--key', 'teacher-ganon', '--owner', 'GanonScout',
             '--after', 'fixes', '--estimate', '6h')
        plan('start', 'tracks', '--job', job_id, agent='Stage90')
        plan('block', 'fixes', '--reason', "the owner's ruling", agent='GanonScout')

        jobs, _, doc = gui.read_queue(now, plan_versions=())
        assert [job['id'] for job in jobs] == [job_id] and doc['error'] is None
        shown, = doc['plans']
        ids = {item['key']: item['id'] for item in shown['items']}
        assert shown['now_strip']['running'] == [ids['tracks']] and shown['now_strip']['blocked'] == [ids['fixes']]
        assert shown['default_target'] == 'stage1'
        assert [phase['state'] for phase in shown['phases']] == ['active', 'waiting', 'empty']

        tab = gui.RunPlanTab()
        tab.resize(1400, 900)
        tab.show()
        tab.show_document(doc)
        qapp.processEvents()
        running, = tab.now.running
        assert [bar.counter['numbers'] for bar in running.bars] == ['150 / 250 tracks']
        assert tab.now.lists['blocked'].texts()[1] == "the owner's ruling"
        layout = tab.board.layout_
        assert [column['key'] for column in layout['columns']] == ['data', 'stage1', 'ppo']
        assert layout['target'] == 'stage1'
        assert any(connector['kind'] == 'pole' for connector in layout['connectors'])
        tab.select(ids['teacher-ganon'])
        assert tab.detail.head.texts()[0] == '#3 Teacher: ganon' and not tab.detail_scroll.isHidden()
        assert not tab.grab().isNull()

        page = json.loads(json.dumps(gui.json_safe(gui.web_runplan(doc, now))))
        item = next(item for item in page['plans'][0]['items'] if item['key'] == 'tracks')
        assert item['jobs'][0]['counters'][0]['numbers'] == '150 / 250 tracks' and 'row' not in item['jobs'][0]
    finally:
        os.close(lock)


# ---------------------------------------------------------------------------------------------- the web view

def test_web_runplan_serves_the_document_with_the_windows_lines(qapp, tmp_path, monkeypatch):
    doc = document(plan_fixture())
    monkeypatch.setattr(gui, 'read_queue', lambda now, recent=0, plan_versions=None: ([], {}, doc))
    state = gui.WebState(tmp_path, clock=lambda: NOW, machine=lambda: '', scan_every=0)
    state.refresh()
    server = gui.WebServer(state, '127.0.0.1', 0)
    server.start(poll=False)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/api/runplan") as response:
            assert response.headers['Content-Type'].startswith('application/json')
            served = json.loads(response.read())
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/") as response:
            page = response.read().decode()
    finally:
        server.stop()
    plan, = served['plans']
    assert served['format'] == 1 and plan['plan']['version'] == '2.0.4.0'
    items = {item['id']: item for item in plan['items']}
    job, = items[3]['jobs']
    assert 'row' not in job and job['counters'][0]['numbers'] == '150 / 250 steps'
    assert job['lines'][0]['text'].startswith('job #5501 Stage90-tracks-all')
    assert items[3]['running'][0]['text'] == '#3 Tracks rebuilt and pinned  ·  Stage90'
    assert items[7]['detail']['head'][0]['text'] == '#7 Teacher: ganon'
    assert plan['view']['targets']['stage1']['summary'] == '2 items ahead · at the earliest 40m'
    assert plan['view']['now']['blocked'][1]['text'] == "the owner's ruling on the boomerang"
    edges = plan['view']['edges']
    assert ['pole', {'item': 3}, {'item': 7}, False] in edges['poles']['stage1']
    assert ['blocked', {'item': 5}, {'item': 7}, False] in edges['items']['7']
    # the page has the tab, the hash and the icon table
    assert 'id="tab-runplan"' in page and "'#runplan'" in page and "'api/runplan'" in page
    assert '/*RUNPLAN_LOOKS*/' not in page and '"in_progress": ["▶", "accent", "moving"]' in page


def test_web_state_reads_the_run_plan_every_scan(tmp_path, monkeypatch):
    asked = []

    def fake(now, recent=0, plan_versions=None):
        asked.append(plan_versions)
        return [], {}, document(error='no run plan yet: triforce plan new VERSION')
    monkeypatch.setattr(gui, 'read_queue', fake)
    state = gui.WebState(tmp_path, clock=lambda: NOW, machine=lambda: '', scan_every=0)
    state.refresh()
    state.refresh()
    assert asked == [(), ()]
    assert json.loads(state.runplan_body())['error'].startswith('no run plan yet')
