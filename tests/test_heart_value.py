"""``triforce.heart_value``: V(step, hearts), the chance to reach the next triforce alive, fitted from chain runs."""

import json
import subprocess
from pathlib import Path

import pytest

from triforce import heart_value


def _step(index, room, exit_, way=None):
    return {'index': index, 'level': 9, 'room': room, 'in_cave': False, 'entry': 'S', 'exit': exit_,
            'specialist': 'x', 'way': way, 'visit': 1}


# A safe room, a room that deals 2 to 3 hearts (dies below that), a clip-way-only room, the triforce room.
STEPS = [_step(0, 0x10, 'N'), _step(1, 0x11, 'N'), _step(2, 0x12, 'N', 'clips'), _step(3, 0x13, 'triforce')]


def _visit(step, health_in, health_out, clips=True):
    return {'step': step, 'health_in': health_in, 'health_out': health_out, 'max_health': 4,
            'outcome': 'death' if health_out <= 0 else 'exit-correct', 'clips_allowed': clips}


def _runs():
    runs = []
    for i in range(400):
        hearts = 0.5 * (1 + i % 8)                          # every arrival 0.5 .. 4 hearts
        damage = 2.0 if (i // 8) % 2 else 3.0                 # half the arrivals at each level take each
        out = max(hearts - damage, 0.0)
        rooms = [_visit(0, hearts, hearts), _visit(1, hearts, out)]
        if out > 0:
            rooms += [_visit(2, out, out), _visit(3, out, out)]
        runs.append({'rooms': rooms})
    return runs


def test_fit_prices_hearts_by_the_rooms_ahead(tmp_path):
    chain = tmp_path / 'chain.jsonl'
    chain.write_text(''.join(json.dumps(r) + '\n' for r in _runs()) + '\n')
    table = heart_value.build_table(STEPS, [str(chain)], 'toy')
    assert table['route'] == 'toy' and table['sources'] == ['chain.jsonl']
    rows = table['steps']
    assert [r['room'] for r in rows] == ['9:0x10', '9:0x11', '9:0x12', '9:0x13']
    danger = rows[1]['clips']['values']
    assert len(danger) == 9 and danger[0] == 0.0
    assert danger == sorted(danger), "non-decreasing in hearts"
    assert danger[4] < 0.1 and danger[8] > 0.9                  # 2 hearts die, 4 survive the 3-heart room
    assert 0.3 < danger[5] < 0.7                                  # 2.5 hearts: the 2-heart half survives
    # The safe room before it inherits the danger; the triforce room after it is flat.
    assert rows[0]['clips']['values'] == danger
    assert set(rows[3]['clips']['values'][1:]) == {1.0}
    # The plain way: no visit with the switch off up to the triforce, so no curve at all (not "nothing costs a heart").
    assert rows[2]['plain'] is None and rows[2]['clips'] is not None
    assert [rows[k]['plain'] for k in (0, 1, 3)] == [None, None, None]


def test_a_stretch_no_chain_played_gets_no_curve(tmp_path):
    """Round 26: the route grown by a dungeon: the steps after the fitted triforce have no visits and no curve, the
    steps before it are fitted as without them; a visit anywhere in the new stretch fits all of it."""
    longer = STEPS + [_step(4, 0x14, 'N'), _step(5, 0x15, 'triforce')]
    chain = tmp_path / 'chain.jsonl'
    chain.write_text(''.join(json.dumps(r) + '\n' for r in _runs()))
    before = heart_value.build_table(STEPS, [str(chain)], 'toy')['steps']
    rows = heart_value.build_table(longer, [str(chain)], 'toy')['steps']
    assert rows[:4] == before
    assert [(r['clips'], r['plain']) for r in rows[4:]] == [(None, None), (None, None)]
    played = tmp_path / 'played.jsonl'
    played.write_text(json.dumps({'rooms': [_visit(4, 4.0, 4.0)]}) + '\n')
    rows = heart_value.build_table(longer, [str(chain), str(played)], 'toy')['steps']
    assert rows[4]['clips']['visits'] == 1 and rows[5]['clips']['visits'] == 0 and rows[:4] == before


def test_rare_arrivals_follow_the_damage_prior():
    # Every arrival but one at 4 hearts, each taking 1.5 hearts; one visit at 1 heart that happened to live.
    visits = {0: [_visit(0, 4.0, 2.5) for _ in range(200)] + [_visit(0, 1.0, 0.5)]}
    steps = [_step(0, 0x10, 'triforce')]
    curve = heart_value.fit_way(steps, visits, 'clips')[0]['values']
    # At 1 heart the prior (1.5 hearts of damage kills) outweighs the single survivor 20 to 1.
    assert curve[2] < 0.1 and curve[8] == 1.0


def test_records_without_the_clips_switch_are_refused(tmp_path):
    chain = tmp_path / 'old.jsonl'
    chain.write_text(json.dumps({'rooms': [{'step': 0, 'health_in': 3.0, 'health_out': 3.0, 'max_health': 3,
                                            'outcome': 'exit-correct'}]}) + '\n')
    try:
        heart_value.read_visits([str(chain)])
    except ValueError as e:
        assert 'clips_allowed' in str(e)
    else:
        raise AssertionError("expected a refusal")


def test_chains_of_an_older_route_are_read_onto_the_route_as_it_stands(tmp_path):
    """Round 31: a step that left the route takes its visits with it; the steps after it keep theirs, renumbered."""
    old = STEPS
    new = [STEPS[0], _step(1, 0x21, 'N'), STEPS[2], STEPS[3]]           # 0x11 replaced by a room no chain played
    assert heart_value.step_map(old, new) == {0: 0, 2: 2, 3: 3}
    chain = tmp_path / 'chain.jsonl'
    chain.write_text(''.join(json.dumps(r) + '\n' for r in _runs()))
    before = heart_value.build_table(old, [str(chain)], 'toy')['steps']
    rows = heart_value.build_table(new, [str(chain)], 'toy', measured_on=old)['steps']
    assert rows[2:] == before[2:], "the steps after the change, with all their visits"
    assert rows[1]['clips']['visits'] == 0 and rows[0]['clips']['values'] == rows[1]['clips']['values']
    assert set(rows[1]['clips']['values'][1:]) == {1.0}, "no visit of the new room: it costs nothing yet"
    # A step dropped from the middle of a longer route: the later ones shift down by one.
    shorter = [STEPS[0], STEPS[2], STEPS[3]]
    assert heart_value.step_map(old, shorter) == {0: 0, 2: 1, 3: 2}


def test_the_table_keeps_the_rows_phase_ix_left_alone():
    """Round 31 (phase IX): `heart_value.json` refitted on `d2first` from 1.9.0.0's sources measured on its route
    (`--measured-on 536a2422`): every row whose step and the steps after it up to the next triforce (or the end) are
    1.9.0.0's in the same order is 1.9.0.0's row, its step number shifted."""
    root = Path(__file__).resolve().parent.parent
    try:
        text = subprocess.run(['git', 'show', '536a2422:triforce/heart_value.json'], check=True, capture_output=True,
                              text=True, cwd=root).stdout
        old_steps = heart_value.route_at('536a2422', 'd2first')
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("1.9.0.0 (536a2422) is not in this clone's history")
    old_rows = json.loads(text)['steps']
    rows = json.loads((root / 'triforce' / 'heart_value.json').read_text())['steps']
    from triforce import _native
    new_steps = _native.route_steps('d2first')
    assert [r['room'] for r in rows] == [heart_value.room_key(s) for s in new_steps]
    mapped = heart_value.step_map(old_steps, new_steps)

    def ends(steps):
        return [k for k, s in enumerate(steps) if s['exit'] == 'triforce' or k == len(steps) - 1]

    def end_at(k, steps):
        return next(e for e in ends(steps) if e >= k)

    same = []
    for j, k in mapped.items():
        span = end_at(k, new_steps) - k
        if end_at(j, old_steps) - j == span and all(mapped.get(j + i) == k + i for i in range(span + 1)):
            same.append(k)
            drop = ('step', 'visit')
            assert {f: v for f, v in rows[k].items() if f not in drop} == \
                {f: v for f, v in old_rows[j].items() if f not in drop}, f"step {k} (1.9.0.0's {j})"
    # Dungeon 1 from 0x33 (the bow detour) to its triforce, Dungeon 3 to Dungeon 6's and 8's triforces, and level 9
    # after 0x55: the steps and their rules that phase IX's rooms and sides do not reach.
    assert {52, 63, 64, 100, 205, 262, 268, 276, 290, 292, 312, 353} <= set(same)
    assert not {24, 45, 46, 47, 48, 49, 50, 51, 293, 309, 310, 311} & set(same)


def test_the_d3first_table_prices_the_steps_its_chains_played():
    """Round 32: `heart_value.d3first.json`, fitted on every d3first chain of today's team (the models' segments and
    the planner's, the game start to the ending): it names the route as it stands and no plain-way step has a curve
    (every chain ran with clips on: a family drawing those states prices hearts by the plain health terms there,
    `env::heart_value`); V rises with the hearts in the rooms that kill by hearts (3:0x5b S->N, 4:0x31 W->E,
    Digdogger's 5:0x24 and 7:0x1c).  Round 36 refit it onto the corrected order from the same chains (`--measured-on
    9e2c73d5`): every clip-way step the old order played in the same sequence keeps a curve from at least 20 visits;
    the steps the corrected order added or moved (0x2d's cave to 0x0c with Dungeon 2, which the alignment's longest
    common subsequence leaves to the old order's other side; the dock warp out of 0x55, 0x34's landing, 0x44 from the
    north and its cave; 0x51 to the dock warp out of 0x3f and the graveyard's landing) have no visits yet: the damage
    prior alone, over the next steps' curves, until the new order's chains refit them.  Round 38 (2.0.0.7: 0x2d's
    cave dropped, every step after 90 two lower) refit it the same way onto the 290 steps; round 44 (9x61's block clip
    past the Patra, the owner) onto the 292: the clip way's 9x61 in and out have no visits yet.  2.0.3.0 (no red ring,
    no heart at 0x47: 275 steps) could not refit (no place in the queue before 2.0.2.0 lands): the table was realigned
    (`--realign`, no chain read): rows 0-228, to Dungeon 8's triforce, are the 292-step table's; from 229 the old
    route's rows (fitted with the ring and 15 containers ahead) were then taken out (`--unfit-from 229`, Stage78):
    `unfitted` said so, and no heart was priced there.  D9x86 (Dec 7) refit those rows alone (`--from-step 229`) from
    `gen3-teachers`' chains.  2.0.4.0 refit the whole table from 2.0.3.0's two official 1000-game sets from power on
    (`route-po` seeds 0-999, `route-po-fresh` 1000-1999; no `--from-step`).  2.0.5.0 (HeartScale, Dec 13) refit it
    from 2.0.4.0's chains: its 18 segment chains of 1000 runs (the game start, each dungeon's entrance, each
    triforce) and its two official 1000-game sets (`gen4-one/u-s1`, seeds 0-999 and 1000-1999): every clip-way step
    to Zelda has a curve from at least 900 visits, no realign, refit or unfit marker is left, and Ganon's 9:0x42 and
    Patra 3's 9:0x52 kill by hearts."""
    root = Path(__file__).resolve().parent.parent
    table = json.loads((root / 'triforce' / 'heart_value.d3first.json').read_text())
    from triforce import _native
    steps = _native.route_steps('d3first')
    assert table['route'] == 'd3first'
    assert [r['room'] for r in table['steps']] == [heart_value.room_key(s) for s in steps]
    segments = ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'd8', 'd9', 'game-start'] + [f'post-d{d}' for d in range(1, 9)]
    assert table['sources'] == [f'2.0.4.0-{s}.jsonl' for s in segments] + \
        ['u-s1-0-route-po.jsonl', 'u-s1-1000-route-po.jsonl']
    assert not {'realigned', 'refits', 'pending_refit', 'unfitted'} & table.keys()
    clip_way = [k for k, s in enumerate(steps) if s['way'] in (None, 'clips')]
    assert all(table['steps'][k]['clips'] is not None and table['steps'][k]['clips']['visits'] >= 900
               for k in clip_way)
    last = 1 + max(k for k, s in enumerate(steps) if s['exit'] == 'triforce')
    assert all(table['steps'][k]['clips']['max_hearts'] == 14 for k in clip_way if k >= last)
    for k, room in ((272, '9:0x52'), (273, '9:0x42')):
        values = table['steps'][k]['clips']['values']
        assert table['steps'][k]['room'] == room and values == sorted(values) and values[1] < values[4] < values[8]
    assert all(row['plain'] is None for row in table['steps'])
    assert all(table['steps'][k]['clips'] is None for k, s in enumerate(steps) if s['way'] == 'plain')
    for k, room in ((9, '3:0x5b'), (37, '4:0x31'), (143, '5:0x24'), (171, '7:0x1c')):
        assert table['steps'][k]['room'] == room
        values = table['steps'][k]['clips']['values']
        assert values == sorted(values) and values[2] < values[4] < values[6]


# The 15 dungeon tasks that price hearts (2.0.4.0's) and, since 2.0.5.0, the 10 overworld families.
PRICED_DUNGEON_TASKS = {'boss-digdogger', 'd2-rope', 'darknut', 'equipment-room', 'gibdo', 'goriya', 'lanmola',
                        'like-like', 'moldorm', 'patra', 'stalfos-keese-gel', 'trap-room', 'vire', 'wizzrobe', 'zol'}
OVERWORLD_FAMILIES = {'ow-boulder', 'ow-ghini', 'ow-leever', 'ow-lynel', 'ow-moblin', 'ow-octorok', 'ow-peahat',
                      'ow-start', 'ow-tektite', 'ow-zora'}


def test_the_d3first_tasks_price_hearts_by_one_rule():
    """2.0.5.0 (HeartScale, Dec 13; `specialists/d3first/_heart_price.yaml`): every d3first task that prices hearts
    states the one block `{exit: true, potential: 20, cap: 1, min_per_heart: 0.6}`, the 15 dungeon tasks and the 10
    overworld families (the owner, Dec 10), no task stating its own; every other d3first task prices none. The Dungeon
    9 twins (`specialists/experiments/heart-scale/`) are their tasks with potential 57 alone."""
    import yaml
    from triforce.specialist import load_specialist, task_files
    root = Path(__file__).resolve().parent.parent
    rule = yaml.safe_load((root / 'specialists' / 'd3first' / '_heart_price.yaml').read_text())['reward']['heart_value']
    assert rule == {'exit': True, 'potential': 20, 'cap': 1, 'min_per_heart': 0.6}
    priced = set()
    for path in task_files():
        rel = path.relative_to(root / 'specialists').as_posix()
        if not rel.startswith('d3first/') or '/_' in rel:
            continue
        hv = load_specialist(str(path)).to_dict()['reward']['heart_value']
        if hv['exit'] or hv['potential']:
            priced.add(path.stem)
            assert {k: v for k, v in hv.items() if v} == rule, (rel, hv)
            own = yaml.safe_load(path.read_text()) or {}
            assert '_heart_price.yaml' in own['extends'] and 'heart_value' not in (own.get('reward') or {}), rel
    assert priced == PRICED_DUNGEON_TASKS | OVERWORLD_FAMILIES, priced ^ (PRICED_DUNGEON_TASKS | OVERWORLD_FAMILIES)
    # Each twin against the task its family's stage 1 trains: wizzrobe's own file, patra's stuck overlay (2.0.4.0's
    # others group).
    for family, base in (('wizzrobe', root / 'specialists' / 'd3first' / 'wizzrobe.yaml'),
                         ('patra', root / 'experiments' / 'r44' / 'stuck' / 'patra.yaml')):
        twin = load_specialist(str(root / 'specialists' / 'experiments' / 'heart-scale' / f'{family}-57.yaml')).to_dict()
        task = load_specialist(str(base)).to_dict()
        assert twin['reward']['heart_value']['potential'] == 57
        twin['reward']['heart_value']['potential'] = task['reward']['heart_value']['potential']
        assert twin == task, family


def _floored_fall(values, before, after, potential, floor):
    """`env::heart_value::WayCurve::floored_fall` on the half-heart grid: each cell the larger in size of `potential`
    x its fall of V and `floor` x 0.5."""
    return sum(min(potential * (values[i - 1] - values[i]), -floor * 0.5)
               for i in range(int(2 * after) + 1, int(2 * before) + 1))


def test_no_survived_hit_costs_a_death_under_the_rule():
    """Under 2.0.5.0's rule on the shipped table, no hit Link lives through, of any size from any hearts at any step,
    costs as much in the heart terms as a death's terminal 20 and capped blow (21), and the floor adds at most 0.3 a
    half heart to it: the slow death's premium over quitting stays bounded (FableHeartDesign, Dec 13)."""
    root = Path(__file__).resolve().parent.parent
    table = json.loads((root / 'triforce' / 'heart_value.d3first.json').read_text())
    worst = 0.0
    for row in table['steps']:
        values = (row['clips'] or {}).get('values')
        if values is None:
            continue
        top = len(values) - 1
        for b in range(2, top + 1):
            for a in range(1, b):
                paid = -_floored_fall(values, b / 2, a / 2, 20, 0.6)
                assert paid <= 20 * (values[b] - values[a]) + 0.3 * (b - a) + 1e-9
                worst = max(worst, paid)
    assert worst < 21, worst


def test_a_table_is_realigned_onto_a_changed_route_without_a_fit():
    """`--realign` (2.0.3.0): a table fitted for an older form of the route filed under the route as it stands with no
    chain read: a step both forms have keeps its row, a step that left is dropped, a step with no counterpart borrows
    the row of the old step into its room from the same side, and everything after the last triforce before the first
    change is named pending the refit; a new step with nothing to borrow is refused."""
    def step(room, entry, exit_, way=None):
        return {'level': 9, 'room': room, 'in_cave': False, 'entry': entry, 'exit': exit_, 'way': way,
                'visit': 1, 'specialist': 'patra'}
    old = [step(0x2c, 'S', 'triforce'), step(0x15, 'W', 'E'), step(0x16, 'W', 'S'), step(0x26, 'N', 'E'),
           step(0x16, 'S', 'N'), step(0x06, 'S', 'W')]
    new = [step(0x2c, 'S', 'triforce'), step(0x15, 'W', 'E'), step(0x16, 'W', 'N'), step(0x06, 'S', 'W')]
    table = {'route': 'r', 'prior_visits': 20.0, 'sources': ['a.jsonl'],
             'steps': [{'step': k, 'room': heart_value.room_key(s), 'entry': s['entry'], 'exit': s['exit'], 'visit': 1,
                        'way': None, 'specialist': 'patra', 'plain': None,
                        'clips': {'max_hearts': 1, 'visits': 10 * k, 'values': [0.0, 0.1 * k, 0.1 * k]}}
                       for k, s in enumerate(old)]}
    out = heart_value.realign_table(table, old, new, 'abc')
    assert [(r['step'], r['room'], r['entry'], r['exit'], r['clips']['visits']) for r in out['steps']] == [
        (0, '9:0x2c', 'S', 'triforce', 0), (1, '9:0x15', 'W', 'E', 10), (2, '9:0x16', 'W', 'N', 20),
        (3, '9:0x06', 'S', 'W', 50)]
    assert out['realigned'] == {'from': 'abc', 'steps': [6, 4], 'borrowed': {'2': 2}}
    assert out['pending_refit']['from_step'] == 1 and out['sources'] == ['a.jsonl']
    same = heart_value.realign_table(table, old, old, 'abc')
    assert same['steps'] == table['steps'] and 'pending_refit' not in same and same['realigned']['borrowed'] == {}
    # An unfitted table realigned keeps one marker (FableData82 P3): `pending_refit` from its first bare row.
    bare = heart_value.unfit_table(table, 3, 'no chain yet')
    again = heart_value.realign_table(bare, old, old, 'abc')
    assert 'unfitted' not in again and again['pending_refit']['from_step'] == 3
    assert 'no chain yet' in again['pending_refit']['why']
    with pytest.raises(ValueError, match='no row to borrow'):
        heart_value.realign_table(table, old, new + [step(0x05, 'E', 'cave')], 'abc')
    with pytest.raises(ValueError, match='rows'):
        heart_value.realign_table(table, old[:-1], new, 'abc')


def test_rows_no_chain_can_fit_yet_are_left_without_curves():
    """`--unfit-from` (2.0.3.0, Stage78): every row from the step on keeps its step, room and sides and loses both
    curves; the table says why, and a realigned table's `pending_refit` goes (nothing waits: nothing is priced)."""
    table = {'route': 'r', 'prior_visits': 20.0, 'sources': ['a.jsonl'], 'pending_refit': {'from_step': 1, 'why': 'x'},
             'steps': [{'step': k, 'room': f'9:0x{k:02x}', 'entry': 'S', 'exit': 'N', 'visit': 1, 'way': None,
                        'specialist': 'patra', 'plain': None,
                        'clips': {'max_hearts': 1, 'visits': 10, 'values': [0.0, 0.5, 1.0]}} for k in range(3)]}
    out = heart_value.unfit_table(table, 1, 'no chain yet')
    assert out['unfitted'] == {'from_step': 1, 'why': 'no chain yet'} and 'pending_refit' not in out
    assert out['steps'][0] == table['steps'][0]
    assert [(r['step'], r['room'], r['clips'], r['plain']) for r in out['steps'][1:]] == \
        [(1, '9:0x01', None, None), (2, '9:0x02', None, None)]
    with pytest.raises(ValueError, match='rows'):
        heart_value.unfit_table(table, 3, 'x')


# Two triforce stretches: 0-1 and 2-4, with a plain-way step (3) that chains with clips on never visit.
REFIT_STEPS = [_step(0, 0x10, 'N'), _step(1, 0x11, 'triforce'), _step(2, 0x12, 'N'), _step(3, 0x13, 'N', 'plain'),
               _step(4, 0x14, 'triforce')]


def _chain(path, kill_first, through=False, start_from=None, runs=400):
    """A chain file with its `.meta.json`: `runs` runs through steps 0-1 unhurt, then (`through`) through 2 and 4,
    step 2 dealing 0.5 to 4 hearts by the run (dies below that; the triforce has refilled him to 4) and 4 nothing;
    with `kill_first`, as many more runs killed in step 0, entered at 0.5 to 4 hearts (none reaching step 2)."""
    lines = []
    for i in range(runs):
        damage = 0.5 * (1 + i % 8)
        rooms = [_visit(0, 4.0, 4.0), _visit(1, 4.0, 4.0)]
        if through:
            out = max(4.0 - damage, 0.0)
            rooms.append(_visit(2, 4.0, out))
            if out > 0:
                rooms.append(_visit(4, out, out))
        lines.append(json.dumps({'rooms': rooms}))
        if kill_first:
            lines.append(json.dumps({'rooms': [_visit(0, damage, 0.0)]}))
    path.write_text('\n'.join(lines) + '\n')
    Path(f'{path}.meta.json').write_text(json.dumps({
        'provenance': {'code': 'v-test', 'data': 'd-test', 'start_from': start_from},
        'batches': [{'first_seed': 1000, 'runs': runs}]}))
    return str(path)


def test_the_rows_after_a_triforce_depend_on_their_own_visits_alone(tmp_path):
    """What `--from-step` rests on: two chain sets that differ only before a triforce give the same rows after it."""
    a = _chain(tmp_path / 'a.jsonl', False, through=True)
    b = _chain(tmp_path / 'b.jsonl', True, through=True)
    one, two = (heart_value.build_table(REFIT_STEPS, [p], 'toy')['steps'] for p in (a, b))
    assert one[:2] != two[:2] and one[2:] == two[2:]
    assert one[2]['clips']['values'][2] < one[2]['clips']['values'][8]       # step 2 kills by hearts


def test_the_rows_after_a_triforce_are_refit_alone(tmp_path):
    """`--from-step` (2.0.3.0, D9x86): the rows from a step that follows a triforce take the chains' fit and the rows
    before keep the table's; the fit is listed under `refits` with what each chain is of (its `.meta.json`), a marker
    it covers goes (one from an earlier step stays), and so do the `borrowed` marks of the realigned rows it fits.
    Refused: a step that does not follow a triforce, one past the route, a table whose rows are not the route's, and
    chains that leave a step on both ways without a curve (a plain-way step may have none)."""
    old_chain = _chain(tmp_path / 'old.jsonl', True, through=True)
    new_chain = _chain(tmp_path / 'new.jsonl', False, through=True, start_from='toy_2s_0')
    sources = heart_value.chain_sources([new_chain])
    assert sources == [{'file': 'new.jsonl', 'code': 'v-test', 'data': 'd-test', 'start_from': 'toy_2s_0',
                        'seeds': [[1000, 400]]}]
    old = dict(heart_value.unfit_table(heart_value.build_table(REFIT_STEPS, [old_chain], 'toy'), 2, 'no chain yet'),
               realigned={'from': 'abc', 'steps': [5, 5], 'borrowed': {'1': 1, '2': 3}},
               refits=[{'from_step': 0, 'sources': ['older']}, {'from_step': 2, 'sources': ['old']}])
    fitted = heart_value.build_table(REFIT_STEPS, [new_chain], 'toy')
    out = heart_value.refit_table(old, fitted, 2, sources)
    assert out['steps'][:2] == old['steps'][:2] and out['steps'][2:] == fitted['steps'][2:]
    assert out['steps'][0]['clips'] != fitted['steps'][0]['clips']
    assert out['steps'][3]['plain'] is None and out['steps'][3]['clips'] is None    # the plain way's step: no curve
    assert 'unfitted' not in out and out['sources'] == ['old.jsonl']
    assert out['realigned'] == {'from': 'abc', 'steps': [5, 5], 'borrowed': {'1': 1}}
    assert out['refits'] == [{'from_step': 0, 'sources': ['older']}, {'from_step': 2, 'sources': sources}]
    assert heart_value.refit_table(old, fitted, 0, sources)['refits'] == [{'from_step': 0, 'sources': sources}]
    # Step 0 needs no triforce before it: the whole table is the fit's.
    assert heart_value.refit_table(old, fitted, 0, sources)['steps'] == fitted['steps']
    marked = dict(old, unfitted={'from_step': 1, 'why': 'x'}, pending_refit={'from_step': 2, 'why': 'y'})
    kept = heart_value.refit_table(marked, fitted, 2, sources)
    assert kept['unfitted'] == {'from_step': 1, 'why': 'x'} and 'pending_refit' not in kept
    with pytest.raises(ValueError, match='does not follow a triforce'):
        heart_value.refit_table(old, fitted, 1, sources)
    with pytest.raises(ValueError, match='the route has 5 steps'):
        heart_value.refit_table(old, fitted, 5, sources)
    with pytest.raises(ValueError, match='realign'):
        heart_value.refit_table(dict(old, steps=old['steps'][:3]), fitted, 2, sources)
    # Chains that stop before the triforce give steps 2 and 4 no curve: refused, the table not emptied there.
    short = heart_value.build_table(REFIT_STEPS, [_chain(tmp_path / 'short.jsonl', False)], 'toy')
    with pytest.raises(ValueError, match='no curve to steps 2-4'):
        heart_value.refit_table(old, short, 2, sources)
    (tmp_path / 'bare.jsonl').write_text('')
    with pytest.raises(ValueError, match='meta.json'):
        heart_value.chain_sources([str(tmp_path / 'bare.jsonl')])


def test_from_step_needs_chain_files():
    for argv in (['--from-step', '2'], ['--realign', 'abc', '--from-step', '2'], ['--unfit-from', '3', '--why', 'x',
                                                                                 '--from-step', '2']):
        with pytest.raises(SystemExit):
            heart_value.main(argv)


def test_the_hundred_routes_table_is_flat_until_it_has_games():
    """`--flat` (the lead, Dec 26 and 27): no 100% game to fit from, so every heart is worth the same at every step and at
    any hearts, 1.0 at potential 20, and the last half heart more, so that the killing blow costs the cap; the table says why."""
    from triforce import _native
    root = Path(__file__).resolve().parent.parent
    table = json.loads((root / 'triforce' / 'heart_value.hundred.json').read_text())
    steps = _native.route_steps('hundred')
    assert table == heart_value.flat_table(steps, 'hundred', table['flat']) and 'no 100% games' in table['flat']
    for row, step in zip(table['steps'], steps):
        way = step['way'] or 'clips'
        values = row[way]['values']
        assert len(values) == 2 * 16 + 1 and values[-1] == 1 and values[0] > 0, row
        assert [20 * (b - a) for a, b in zip(values[1:], values[2:])] == pytest.approx([0.5] * 31)     # potential 20
        assert 20 * (values[1] - values[0]) > 1      # cap 1
