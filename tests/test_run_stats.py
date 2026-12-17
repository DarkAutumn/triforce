"""Run statistics (``triforce.run_stats``): the file from a chain's records, an evaluation and a training; the result
flags; the store; the reader and the paired comparison."""

import json

import pytest

from triforce import run_stats as rs
from triforce.eval_batch import D3FIRST_MILESTONES

STEPS = [{'index': i, 'level': 3, 'room': room, 'in_cave': False, 'specialist': family, 'exit': exit_, 'way': None}
         for i, (room, family, exit_) in enumerate([(0x7c, 'zol', 'W'), (0x7b, 'zol', 'N'), (0x6b, 'darknut', 'N'),
                                                    (0x5b, 'zol', 'triforce')])]


def visit(step, outcome='exit-correct', frames=100, health_in=3.0, health_out=3.0, new=True, **extra):
    room = STEPS[step]
    v = {'level': 3, 'room': f"0x{room['room']:02x}", 'in_cave': False, 'specialist': room['specialist'],
         'policy': f"{room['specialist']}@d3first", 'step': step, 'frames': frames, 'health_in': health_in,
         'health_out': health_out, 'max_health': 3, 'outcome': outcome, 'hits': 0, 'keys_in': 1, 'keys_out': 0,
         'bombs_used': 0, 'cheated_bombs': 0, 'cheated_keys': 0, 'cheated_rupees': 0, 'linger': {'max_frames': 5,
                                                                                            'tail_frames': 0},
         'decisions': {'n': 4}, 'beam_shots': 2, 'beam_shots_lined': 1, 'beam_lined': 3, 'beam_lined_unfired': 1,
         'beam_kills_far': 1, 'beam_kills_near': 1, 'beam_kills_other': 0, 'beam_kill_distance': 60,
         'beam_hearts_lost': health_in - health_out, 'beam_beams_lost': int(health_out < health_in)}
    if new:
        v.update({'beam_shots_hit': 1, 'beam_held_frames': frames if health_out == 3.0 else 40,
                  'beam_lost_frame': None if health_out == 3.0 else 40})
    v.update(extra)
    return v


def won(seed, new=True, slow=0):
    rooms = [visit(0, new=new), visit(1, new=new, frames=100 + slow), visit(2, new=new), visit(3, new=new)]
    rooms.append({**visit(3, new=new), 'specialist': '-', 'step': None, 'outcome': 'milestone', 'frames': 0})
    return {'route': 'd3first', 'seed': seed, 'result': 'success', 'reason': 'took the level 3 triforce',
            'frames': sum(v['frames'] for v in rooms), 'rooms': rooms}


def died(seed, new=True):
    rooms = [visit(0, new=new), visit(1, new=new, health_out=2.0),
             visit(2, 'death', new=new, health_in=2.0, health_out=0.0)]
    return {'route': 'd3first', 'seed': seed, 'result': 'failure', 'reason': 'died in (level 3, room 0x6b)',
            'frames': 300, 'rooms': rooms}


def meta(runs, models=('zol@d3first', 'darknut@d3first')):
    return {'provenance': {'route': 'd3first', 'clips': True, 'stop_step': 4,
                           'models': [{'name': m, 'run': 'r'} for m in models]},
            'batches': [{'first_seed': 0, 'runs': runs, 'finished': True}]}


def chain(runs, **kwargs):
    return rs.chain_stats(runs, kwargs.pop('meta', meta(len(runs))), STEPS, 4, source='/x/d3.jsonl', **kwargs)


def codes(stats, level=None):
    return sorted(f['code'] for f in stats['flags'] if level in (None, f['level']))


def test_chain_rate_endings_groups_time_and_beams():
    s = chain([won(0), died(1), won(2, slow=50), died(3)])
    assert s['name'] == 'd3' and s['kind'] == 'chain'
    assert s['rate'] == {'n': 4, 'successes': 2, 'rate': 0.5, 'se': 0.25}
    assert (s['endings']['deaths'], s['endings']['death_rooms']) == (2, {'3:0x6b': 2})
    assert s['triforces'] == {'3': 2}
    step2 = s['by_step']['2']
    assert (step2['visits'], step2['exits'], step2['deaths'], step2['family']) == (4, 2, 2, 'darknut')
    assert step2['hearts_lost'] == {'n': 4, 'sum': 4.0, 'sq': 8.0, 'mean': 1.0, 'se': 0.5774}
    assert step2['enter'] == {'n': 4, 'sum': 850, 'sq': 182500.0, 'mean': 212.5, 'se': 12.5, 'median': 200, 'p90': 250}
    assert s['runs']['furthest'] == [3, 2, 3, 2] and s['time']['3']['sum'] == 650
    assert s['by_family']['zol']['visits'] == 10 and s['all']['keys_used']['mean'] == 1.0
    assert s['all']['frames']['median'] == 100 and s['all']['shots_hit']['sum'] == 14
    # Frames to entering each step, per run, aligned with the seeds; the end for the winners.
    assert s['runs']['seeds'] == [0, 1, 2, 3] and s['runs']['result'] == 'wdwd'
    assert s['runs']['enter']['2'] == [200, 200, 250, 200] and s['runs']['enter']['3'] == [300, None, 350, None]
    assert s['time']['3']['n'] == 2 and s['runs']['end'] == [400, None, 450, None]
    # Beams: the room-level measure (the milestone counts) and round 40's exact frame.
    assert s['runs']['beam_rooms'] == [5, 1, 5, 1] and s['runs']['beam_frames'] == [400, 100, 450, 100]
    assert s['runs']['beam_lost_at'] == [None, 140, None, 140] and s['beams']['never_lost'] == 2
    assert s['records']['counters'] == 'round40' and codes(s) == []
    json.dumps(s)


def test_old_records_are_null_never_zero():
    s = chain([won(0, new=False), died(1, new=False)])
    assert s['all']['shots_hit'] is None and s['all']['held_frames'] is None
    assert s['runs']['shots_hit'] == [None, None] and s['beams']['held_frames'] is None
    assert codes(s) == ['records-old'] and s['flags'][0]['level'] == 'note'


def test_result_flags():
    runs = [won(i) for i in range(120)]
    assert codes(chain(runs)) == ['rate-extreme']
    runs[5] = {**died(5), 'result': 'error', 'reason': 'zol chose masked action'}
    for i in range(6, 16):
        runs[i] = {**died(i), 'reason': 'bounce-limit: zol left into (level 3, room 0x7b)'}
    s = chain(runs, meta=meta(150))
    assert codes(s, 'red') == ['run-error', 'runs-short', 'stuck-share']
    assert s['endings']['stuck_reasons'] == {'bounce-limit': 10}
    shifted = [{**won(i), 'seed': i + 1000} for i in range(3)]
    assert codes(chain(shifted, meta=meta(3))) == ['seeds-nonstandard']
    assert codes(chain([won(0), won(0)], meta=meta(2))) == ['seeds-duplicate']


def test_route_canaries():
    # Step 1 left by its exit in 30 runs and step 2 never entered: the records or the route are broken.
    runs = [{**won(i), 'rooms': [r for r in won(i)['rooms'] if r['step'] != 2]} for i in range(30)]
    s = chain(runs, meta=meta(30, ('zol@d3first',)))
    assert 'step-never-entered' in codes(s, 'red') and 'family-never-played' in codes(s, 'red')
    # A network the team lists for the steps played that made no decision (another played its rooms).
    runs = [won(i) for i in range(30)]
    for run in runs:
        for v in run['rooms']:
            if v['specialist'] == 'darknut':
                v['policy'] = 'darknut'
    assert 'network-no-decisions' in codes(chain(runs, meta=meta(30)), 'red')


def test_evaluation_statistics():
    episodes = [{'start_state': 's0', 'seed': i, 'success': i % 2 == 0, 'ending': 'exit-correct' if i % 2 == 0 else
                 'death', 'frames': 100, 'health': 3.0, 'visits': [{**visit(0), 'room': 0x7c, 'health_lost': 1.0}]}
                for i in range(30)]
    result = {'specialist': 'zol', 'checkpoint': '/m/zol/r1/ckpt.pt', 'records': episodes,
              'config': {'rooms': ['(3, 0x7c)', '(3, 0x7b)']}}
    s = rs.eval_stats(result, '/m/zol/r1/eval.json')
    assert s['rate']['successes'] == 15 and s['endings']['deaths'] == 15
    assert s['by_room']['3:0x7c']['hearts_lost']['mean'] == 1.0
    assert s['runs']['seeds'][0] == 's0#0' and codes(s, 'red') == ['family-room-never-played']
    assert rs.eval_name(result, '/m/zol/r1/eval.json') == 'zol-r1-eval'


def test_training_statistics():
    metrics = [{'iteration': i, 'steps': 1000 * i, 'balanced_success_rate': i / 20, 'success_rate': i / 20}
               for i in range(1, 11)]
    run = {'specialist': 'zol', 'run_id': 'r1', 'args': {'stop_success': 0.95, 'start_state': None},
           'harvested': {'dir': '/h/zol', 'states': 5, 'fraction': 0.25}, 'curriculum': '/t/zol',
           'curriculum_tracks': {}}
    s = rs.train_stats(run, metrics, {'status': 'completed', 'steps_per_second': 900.0}, None)
    assert s['reached']['0.5'] == {'iteration': 10, 'steps': 10000} and s['reached']['0.95'] is None
    assert s['steps_per_second'] == 900.0 and s['final']['success_rate']['n'] == 10
    assert codes(s, 'red') == ['curriculum-empty', 'harvested-none']
    metrics[3]['harvested/episodes'] = 7
    run['curriculum_tracks'] = {'t': 'x'}
    assert codes(rs.train_stats(run, metrics, None, None)) == []


def test_written_registered_moved_listed_shown_and_compared(tmp_path, capsys):
    out = tmp_path / 'd3.jsonl.tmp'
    out.write_text(''.join(json.dumps(r) + '\n' for r in [won(0), died(1)]))
    (tmp_path / 'd3.jsonl.tmp.meta.json').write_text(json.dumps({**meta(2), 'provenance': {'route': 'nowhere'}}))
    written = rs.write_chain(out)
    assert written == tmp_path / 'd3.jsonl.tmp.stats.json'
    stored = rs.store_path() / '0-d3.stats.json'
    assert json.loads(stored.read_text())['job'] == {'id': 0}
    # A batch moves its chain from .tmp: the statistics follow, under the same key.
    final = tmp_path / 'd3.jsonl'
    out.rename(final)
    rs.move_chain(out, final)
    assert not written.exists() and rs.stats_path(final).is_file()
    assert json.loads(stored.read_text())['source'] == str(final.resolve())
    arm = tmp_path / 'arm.jsonl'
    arm.write_text(''.join(json.dumps({**r, 'route': 'nowhere'}) + '\n' for r in [won(0, slow=60), won(1)]))
    rs.write_chain(arm)
    assert rs.main(['list']) == 0
    listed = capsys.readouterr().out
    assert '0-d3' in listed and '0-arm' in listed
    assert rs.main(['show', '0-d3', '--rooms', '2']) == 0
    assert '## Route steps' in capsys.readouterr().out
    assert rs.main(['compare', str(final), str(arm), '--min-pairs', '1']) == 0
    text = capsys.readouterr().out
    assert '| 0-arm | 2 | 2 | 100.0% | 2 | +50.0 ± 50.0 |' in text
    assert '| 2 | 3:0x6b darknut | 2 | 200 | 230 | +30 ± 30 | +0.5 |' in text
    with pytest.raises(SystemExit):
        rs.load('no-such-file')


def test_ingest_registers_without_writing_beside(tmp_path, capsys):
    src = tmp_path / 'theirs.jsonl'
    src.write_text(json.dumps(won(0)) + '\n')
    assert rs.main(['ingest', str(src), '--agent', 'Other', '--task', 'T']) == 0
    assert not rs.stats_path(src).exists()
    stats = rs.load('0-theirs')
    assert (stats['job']['agent'], stats['job']['task']) == ('Other', 'T')
    assert '0-theirs: chain' in capsys.readouterr().out


def test_what_a_row_is():
    command = ['triforce', 'eval-batch', 'x', '--chain',
               'd3: --from 3_7cs_0 --checkpoint zol@d3first=/m/zol/r40-x-s401 --output /o/a.jsonl',
               '--chain', 'd4: --from 4_71s_0 --output /o/b.jsonl']
    assert rs.checkpoint_overrides(command, '/o/a.jsonl') == ['zol@d3first = r40-x-s401']
    assert rs.checkpoint_overrides(command, '/o/b.jsonl') == []
    assert rs.checkpoint_overrides(['eval-chain', '--checkpoint', 'zol=/m/zol/r1/ckpt.pt']) == ['zol = r1']
    s = rs.chain_stats([won(0)], {**meta(1), 'provenance': {**meta(1)['provenance'],
                                                             'start_from': 'd3first_3_7cs_0'}},
                       STEPS, 4, segment='d3', overrides=['zol@d3first = r40-x-s401'])
    assert s['description'] == 'd3 (3_7cs_0 to step 4), 1 runs, zol@d3first = r40-x-s401'


def test_compare_summary_in_the_owners_order():
    base = chain([won(i) if i % 2 else died(i) for i in range(40)], meta=meta(40))
    arm = chain([won(i, slow=30) for i in range(40)], meta=meta(40))
    lines = rs.summary_lines(base, arm, 20)
    assert lines[0].startswith('- rate: 50.0% -> 100.0%, +50.0 ± 8.0 points (40 pairs): **better**')
    assert lines[1].endswith('**better**') and 'hearts lost' in lines[1]
    assert 'within noise' in rs.verdict(0.1, 0.06, True) and rs.verdict(-0.2, 0.06, False) == 'better'
    assert lines[-1].startswith('- time to enter step 3 (3:0x5b)') and lines[-1].endswith('**worse**')


def test_an_evaluations_wrong_exits_are_not_stuck_runs():
    episodes = [{'start_state': 's0', 'seed': i, 'success': False, 'ending': 'exit-wrong', 'frames': 100,
                 'health': 3.0, 'visits': [{**visit(0), 'room': 0x7c, 'health_lost': 0.0}]} for i in range(30)]
    s = rs.eval_stats({'specialist': 'zol', 'checkpoint': '/m/zol/r1/ckpt.pt', 'records': episodes,
                       'config': {'rooms': ['(3, 0x7c)']}})
    assert s['endings']['stuck'] == 30 and codes(s, 'red') == []


def test_route_canaries_skip_the_stop_step_and_other_route_versions():
    runs = [won(i) for i in range(30)]
    stop = {**meta(30), 'provenance': {**meta(30)['provenance'], 'stop_step': 3}}
    for run in runs:            # the stop step is reached (the milestone), never played; a few runs go beyond
        run['rooms'] = [r for r in run['rooms'] if r['step'] != 3]
    runs[0]['rooms'].insert(-1, {**visit(3), 'step': 3})
    assert 'step-never-entered' not in codes(chain(runs, meta=stop))
    renumbered = [won(i) for i in range(30)]
    for run in renumbered:
        run['rooms'][1]['room'] = '0x11'
    s = chain(renumbered, meta=meta(30))
    assert 'route-renumbered' in codes(s, 'note') and 'family-never-played' not in codes(s)


def goal_visit(step, fought=0, cycle_in=0, cycle_kills=0, carrier=0, wraps=0, wrap=0, no_hit=0, hits=0, aimless=0):
    """A visit with round 40's goal fields (crates/zelda/src/goals.rs) and an aimless count."""
    return visit(step, hits=hits, aimless_frames=aimless, goal_wrap_expected=wrap, goal_no_hit_expected=no_hit,
                 goal_carriers_expected=int(step == 2), goal_wraps=wraps, goal_fought=fought, goal_cycle_in=cycle_in,
                 goal_cycle_kills=cycle_kills, goal_carrier_in=carrier, goal_carrier_seen=carrier,
                 goal_carrier_kills=carrier, goal_carrier_bombs=carrier, goal_carrier_bombs_taken=carrier)


def goal_run(seed, kills, carrier, wrapped, hits, aimless):
    rooms = [goal_visit(0, wrap=1, wraps=wrapped, aimless=aimless), goal_visit(1, cycle_kills=kills, aimless=aimless),
             goal_visit(2, cycle_in=kills % 10, cycle_kills=carrier, carrier=carrier, no_hit=1, hits=hits),
             goal_visit(3, fought=1, cycle_kills=3)]
    return {'route': 'd3first', 'seed': seed, 'result': 'success', 'reason': 'took the level 3 triforce',
            'frames': 400, 'rooms': rooms}


def test_route_goals_by_step_per_run_and_compared():
    """Round 40: what each step expected beside what happened, by step and per run, and both files compared."""
    base = chain([goal_run(0, 1, 0, 0, 1, 30), goal_run(1, 0, 1, 1, 0, 10)])
    arm = chain([goal_run(0, 0, 1, 1, 0, 0), goal_run(1, 0, 1, 1, 0, 0)])
    g = base['goals']
    assert g['0']['expects'] == ['wrap'] and (g['0']['wrap_taken']['n'], g['0']['wrap_taken']['successes']) == (2, 1)
    assert g['1']['crossed'] == 2 and g['1']['crossed_kills']['mean'] == 0.5
    assert g['2']['cycle_in'] == {'0': 1, '1': 1} and g['2']['no_hit']['successes'] == 1
    assert g['2']['carrier'] == {'in': 1, 'seen': 1, 'killed': 1, 'bombs': 1, 'taken': 1}
    assert g['2']['crossed_kills']['mean'] == 0.0, "a carrier's death is no stray kill"
    assert g['3']['crossed'] == 0 and g['3']['crossed_kills'] is None, "a fight is no crossing"
    runs = base['runs']
    assert (runs['goal_crossed_kills'], runs['goal_wraps_missed'], runs['goal_planned_hits'],
            runs['goal_carrier_bombs']) == ([1, 0], [1, 0], [1, 0], [0, 1])
    assert chain([won(0)])['runs']['goal_crossed_kills'] == [None], "records without goals: null, never zero"
    text = rs.show(base)
    assert '## Route goals' in text and '| 2 3:0x6b | darknut | carriers, no_hit |' in text
    compared = rs.compare(base, [arm])
    assert '## Kills where the route crosses a run' in compared and '## Route goals by step' in compared


def test_crossed_visits_killed_cleared_detour_and_frames_away():
    """Round 46: a crossed visit's kills, whether it left the room empty, its detour and its frames away from the way
    out with no bomb reason, by step; records without the fields count in none of them."""
    runs = [goal_run(0, 1, 0, 0, 0, 0), goal_run(1, 0, 0, 0, 0, 0), goal_run(2, 0, 0, 0, 0, 0)]
    runs[0]['rooms'][1].update(kills=3, goal_alive_in=3, goal_alive_max=4, goal_alive_out=0, goal_way_known=1,
                               goal_way_in=20, goal_walked=50, goal_detour=12, goal_away_frames=90,
                               goal_away_free_frames=60, goal_reason_kills=0)
    runs[1]['rooms'][1].update(kills=0, goal_alive_in=2, goal_alive_max=2, goal_alive_out=2, goal_way_known=1,
                               goal_way_in=20, goal_walked=22, goal_detour=2, goal_away_frames=0,
                               goal_away_free_frames=0, goal_reason_kills=0)
    g = chain(runs)['goals']['1']
    assert (g['crossed_killed']['successes'], g['crossed_killed']['n']) == (1, 2)
    assert (g['crossed_cleared']['successes'], g['crossed_cleared']['n']) == (1, 2)
    assert g['crossed_detour']['mean'] == 7 and g['crossed_away_free']['mean'] == 30
    assert chain([goal_run(0, 1, 0, 0, 0, 0)])['goals']['1']['crossed_cleared'] is None
    assert '| crossed: cleared |' in rs.show(chain(runs))


def test_aimless_frames_a_visit_and_a_run():
    """Aimless frames (``RoomRecord.aimless_frames``, round 38) in the step, room and family tables and paired."""
    base = chain([goal_run(0, 0, 0, 1, 0, 30), goal_run(1, 0, 0, 1, 0, 10)])
    arm = chain([goal_run(0, 0, 0, 1, 0, 0), goal_run(1, 0, 0, 1, 0, 0)])
    assert base['runs']['aimless_frames'] == [60, 20]
    assert base['by_step']['0']['aimless_frames']['mean'] == 20.0
    assert base['by_family']['zol']['aimless_frames']['n'] == 6
    assert 'aimless frames/visit' in rs.show(base)
    compared = rs.compare(base, [arm])
    assert '## Aimless frames a run' in compared
    assert '| 2 | 40 | 0 | -40 ± 20 |' in compared.split('## Aimless frames a run')[1]


def test_cheated_items_a_run():
    """2.0.5.0: a run's cheated items are summed a run and shown on one line; a record's retired ``b_slot_writes``
    (2.0.5.0's B rule, removed) is read by nothing."""
    def run(seed, cheated_bombs=0):
        r = won(seed)
        r['rooms'][0].update(b_slot_writes=2, cheated_bombs=cheated_bombs)
        return r
    stats = chain([run(0), run(1, cheated_bombs=1)])
    assert stats['runs']['cheated_bombs'] == [0, 1] and 'b_slot_writes' not in stats['runs']
    items = stats['items']
    assert sorted(items) == ['cheated_bombs', 'cheated_keys', 'cheated_rupees']
    assert (items['cheated_bombs']['mean'], items['cheated_bombs']['runs_with']) == (0.5, 1)
    assert 'b_slot_writes' not in stats['by_step']['0']
    line = next(x for x in rs.show(stats).splitlines() if x.startswith('a run: cheated'))
    assert 'bombs 0.50' in line and 'B-slot' not in line


def hands(out=(0, 0, 0, 0), side=(0, 0, 0, 0), killed=(0, 0, 0, 0), fires=(0, 0, 0, 0), hand_out=0, hand_near=0,
          toward=(0, 0, 0, 0)):
    """A visit's ``hand_*`` fields (2.0.4.0 T1, ``crates/zelda/src/hands.rs``), each four N S W E."""
    fields = {'fires_hand_out': hand_out, 'fires_hand_near': hand_near}
    for group, values in (('out', out), ('from', side), ('killed', killed), ('fires', fires), ('toward', toward)):
        fields.update({f'{group}_{s}': n for s, n in zip('nswe', values)})
    return {f'hand_{k}': v for k, v in fields.items()}


def test_wallmaster_hands_by_room_per_run_and_compared():
    """2.0.4.0 T1: the hands by wall and side against the fires by direction, by room; the per-visit check (a fire
    toward a near hand on every side a hand came from); the share of fires with a hand near that went toward its side,
    per run, paired."""
    south = hands(out=(0, 0, 3, 0), side=(0, 3, 0, 0), killed=(0, 0, 3, 0), fires=(0, 6, 0, 0), hand_out=6,
                  hand_near=6, toward=(0, 6, 0, 0))
    # Hands from N and S; fires N (none with a hand near on its side) and S, one with only a far hand out: the visit
    # misses the N side, and the far one is no fire the share counts.
    east = hands(out=(0, 0, 1, 2), side=(1, 2, 0, 0), killed=(0, 0, 1, 0), fires=(1, 4, 0, 0), hand_out=5,
                 hand_near=4, toward=(0, 2, 0, 0))
    late = hands(killed=(0, 0, 0, 1))        # a hand out before the visit, killed: a hands visit, no check
    quiet = hands()                          # no hand, no fire: not a hands visit
    base = chain([{**won(0), 'rooms': [visit(0, **south), visit(1, **east), visit(2, **late), visit(3, **quiet)]},
                  won(1)])
    h = base['hands']['3:0x7c']
    assert (h['visits'], h['out'], h['from'], h['fires']) == (
        1, {'N': 0, 'S': 0, 'W': 3, 'E': 0}, {'N': 0, 'S': 3, 'W': 0, 'E': 0}, {'N': 0, 'S': 6, 'W': 0, 'E': 0})
    assert (h['fires_toward']['successes'], h['covered']['successes']) == (6, 1)
    e = base['hands']['3:0x7b']
    assert e['wall_visits'] == {'N': 0, 'S': 0, 'W': 1, 'E': 1} and e['killed']['W'] == 1
    assert (e['fires_toward']['successes'], e['fires_toward']['n'], e['covered']['successes']) == (2, 4, 0)
    k = base['hands']['3:0x6b']
    assert (k['visits'], k['killed']['E'], k['covered']) == (1, 1, None)
    assert set(base['hands']) == {'3:0x7c', '3:0x7b', '3:0x6b'}, "a visit without hands or fires is left out"
    assert base['runs']['hand_fires_near'] == [10, None], "records without the fields: null, never zero"
    assert base['runs']['hand_toward_share'] == [0.8, None]
    no_fire = chain([{**won(0), 'rooms': [visit(0, **late), visit(1, **quiet), visit(2, **quiet), visit(3, **quiet)]}])
    assert no_fire['runs']['hand_toward_share'] == [None], "no fire with a hand out: no share"
    text = rs.show(base)
    assert "## Wallmaster hands against Link's fires" in text
    assert '| 3:0x7b | 1 | 0 0 1 2 | 0 0 1 1 | 1 2 0 0 | 0 0 1 0 | 1 4 0 0 | 5 | 4 | 0 2 0 0 | 2/4 (50%) | 0/1 (0%) |' \
        in text
    arm = chain([{**won(0), 'rooms': [visit(0, **south), visit(1, **{**east, 'hand_toward_n': 1}),
                                       visit(2, **late), visit(3, **quiet)]}, won(1)])
    compared = rs.compare(base, [arm])
    assert "## Share of the fires made with a Wallmaster hand near" in compared
    assert '| 1 | 0.80 | 0.90 |' in compared.split('## Share of the fires')[1]
    assert "Wallmaster hands against Link's fires (the walls" in compared.split('## Shooting')[0]
    episodes = [{'start_state': 's0', 'seed': 0, 'success': True, 'ending': 'exit-correct', 'frames': 100,
                 'health': 3.0, 'visits': [{**visit(0), 'room': 0x7c, 'health_lost': 0.0, **east}]}]
    s = rs.eval_stats({'specialist': 'zol', 'checkpoint': '/m/zol/r1/ckpt.pt', 'records': episodes}, '/x/eval.json')
    assert s['hands']['3:0x7c']['from'] == {'N': 1, 'S': 2, 'W': 0, 'E': 0}
    assert s['runs']['hand_fires_near'] == [4] and s['runs']['hand_toward_share'] == [0.5]


# The speed card: whole games from power on on d3first's segment table (the game start, each dungeon and leg).
GAME_ROOMS = ['0:0x77', '0:0x74'] + [room for _, target in D3FIRST_MILESTONES for room in target.split(',')]


def game(seed, upto=None, frames=100, slow=None, **cheated):
    """A whole game of 100 frames a room (``slow``: step -> extra frames), won unless ``upto`` (died in that step);
    ``cheated``: a field set on its first room (``cheated_bombs=1``; None drops the field)."""
    last = len(GAME_ROOMS) - 1 if upto is None else upto
    rooms = []
    for step in range(last + 1):
        level, room = GAME_ROOMS[step].split(':')
        rooms.append({**visit(0), 'level': int(level), 'room': room, 'step': step,
                      'frames': frames + (slow or {}).get(step, 0),
                      'outcome': 'death' if step == upto else 'exit-correct'})
    for name, value in cheated.items():
        if value is None:
            del rooms[0][name]
        else:
            rooms[0][name] = value
    total = sum(v['frames'] for v in rooms)
    if upto is None:
        rooms.append({**rooms[-1], 'level': 9, 'room': '0x32', 'step': None, 'outcome': 'milestone', 'frames': 0})
        return {'route': 'd3first', 'seed': seed, 'result': 'success', 'reason': 'the game ended', 'frames': total,
                'rooms': rooms}
    return {'route': 'd3first', 'seed': seed, 'result': 'failure', 'reason': 'died in (level 9, room 0x10)',
            'frames': total, 'rooms': rooms}


def games(runs):
    return rs.chain_stats(runs, {'provenance': {'route': 'd3first', 'power_on': {'name': 'LINK'}, 'clips': True}},
                          None, None, source='/x/route-po.jsonl')


def test_speed_card_leaves_cheated_wins_out():
    stats = games([game(0), game(1, cheated_bombs=1), game(2, cheated_keys=2), game(3, upto=5, cheated_rupees=1),
                   game(4, cheated_rupees=None), game(5, frames=90)])
    card = rs.speed_card(stats)
    assert card['rate']['successes'] == 5 and card['games'] == 6
    assert card['uncheated'] == 2, "a cheated bomb or key, and records without the counters, are not uncheated"
    assert card['unknown_cheated'] == 1
    assert card['uncheated_wins'] == {'n': 2, 'best': 2430, 'p10': 2430, 'median': 2700, 'p90': 2700}
    assert card['wins']['n'] == 5 and card['wins']['best'] == 2430 and card['wins']['median'] == 2700
    assert card['whole_game']
    names = [s['name'] for s in card['segments']]
    assert names[0] == 'game-start' and names[1:3] == ['d3', 'post-d3'] and names[-1] == 'd9' and len(names) == 18
    first, d3, d9 = card['segments'][0], card['segments'][1], card['segments'][-1]
    assert (first['room'], first['end'], first['to_end'], first['frames']) == ('3x7c', '2', 200, 200)
    assert (d3['room'], d3['end'], d3['frames']) == ('ox74', '4', 200), "0x74 before Dungeon 3 is not its end"
    assert (d9['room'], d9['to_end'], d9['frames']) == ('Zelda', 2700, 100)
    with pytest.raises(SystemExit, match='no cheated items a run'):
        rs.speed_card({**stats, 'runs': {k: v for k, v in stats['runs'].items() if k != 'cheated_keys'}})


def test_speed_card_board_time_boundaries():
    assert rs.parse_clock('30:45') == 1845 and rs.parse_clock('1:02:03.5') == 3723.5
    with pytest.raises(SystemExit):
        rs.parse_clock('3045')
    inside = int(35 * 60 * rs.NES_FPS)
    assert inside == 126207, "35:00 on the board: 126,207 frames"
    assert rs.within(inside, 35 * 60) and not rs.within(inside + 1, 35 * 60)
    under = int(1845 * rs.NES_FPS)
    stats = games([game(0), game(1), game(2), game(3)])
    for i, frames in enumerate((under, under + 1, inside, inside + 1)):
        stats['runs']['end'][i] = frames
    card = rs.speed_card(stats, ('30:45',))
    assert [t['clock'] for t in card['thresholds']] == ['30:45', '35:00', '34:00']
    assert [(t['wins'], t['uncheated']) for t in card['thresholds']] == [(1, 1), (3, 3), (2, 2)]
    assert card['wins']['best'] == under
    text = rs.speed_text(card)
    assert '| uncheated wins at or under 30:45 (all wins) | 1 (1) |' in text
    assert '| wins inside 35:00 (uncheated) | 3 (3) |' in text
    assert '| wins inside 34:00 (uncheated) | 2 (2) |' in text
    assert rs.clock(under / rs.NES_FPS).startswith('30:44.99')


def test_speed_card_paired_by_seed():
    base = games([game(0), game(1), game(2, upto=3), game(3), game(9)])
    arm = games([game(3, slow={2: 60}), game(2), game(1, slow={2: 30}, cheated_bombs=1), game(0, upto=4),
                 game(7)])
    pair = rs.speed_pair(base, arm)
    assert pair['pairs'] == 4, "seeds 9 and 7 are in one set only"
    assert pair['win'][0] == 0.0 and pair['win'][1] is not None
    assert pair['uncheated'][0] == -0.25, "seed 1's win is cheated in the arm"
    assert pair['both_won'] == 2 and (pair['median_base'], pair['median_arm']) == (2700, 2760)
    assert pair['median_difference'] == 60 and pair['mean_difference'] == 45
    d3 = next(s for s in pair['segments'] if s['name'] == 'd3')
    assert (d3['base'], d3['arm'], d3['difference']) == (200, 260, 60)
    assert next(s for s in pair['segments'] if s['name'] == 'post-d3')['difference'] == 0
    text = rs.speed_text(rs.speed_card(arm), rs.speed_card(base), pair)
    assert '| paired: route-po − route-po (4 seeds) |' in text
    assert '| d3 | ox74 |' in text and '+1.0 s |' in text
    assert 'games both won (2): median win' in text
