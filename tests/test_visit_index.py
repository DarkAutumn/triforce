"""`triforce.visit_index`: each criterion on a recorded visit (cut from 2.0.4.0's no-pickup whole games,
`tests/fixtures/visit_index/make_fixtures.py`), the sampling rule, and the index's round trip."""

import json
from pathlib import Path

import pytest

from triforce import _native, visit_index as V

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'visit_index'


def played(name: str, **record):
    """The fixture's visit judged frame by frame as `judge_game` does, every criterion applied (no fail-early);
    `record`: fields of its record changed."""
    case = json.loads((FIXTURES / f'{name}.json').read_text())
    route = V.Route('d3first', case['route'])
    player = _native.ReplayPlayer((FIXTURES / f'{name}.tfreplay').read_bytes())
    ram = player.ram()
    judge = V.VisitJudge(route, 0, {**case['record'], **record}, 0, ram, fail_early=False)
    b, at = ram.tobytes(), 0
    while at < case['frames'] and player.step(1):
        pb, ram, at = b, player.ram(), at + 1
        b = ram.tobytes()
        judge.frame(at, pb, b, ram)
    judge.finish(at)
    return judge, {f['reason'] for f in judge.failures}


def test_a_bomb_drop_left_with_a_full_bag_out_passes():
    """The same drop left in 2x3e, had Link left the room with a full bag: nothing lost (the owner, Dec 14)."""
    _, reasons = played('bomb-drop-left', bombs_out=8)
    assert 'bomb-drop' not in reasons


def test_a_hit_hidden_from_health_fails_damage():
    """Gleeok's hit in 4x13 costs less than the half heart the game shows (the partial heart $FF -> $9F): health as
    the game counts it never falls and the record has no hit, but the invincibility timer rises with the clock off."""
    judge, reasons = played('hidden-hit')
    assert reasons == {'hit'}
    assert 'invincibility timer rose 0 -> 24' in judge.failure['detail']


def test_the_whirlwind_and_a_bubble_are_no_hit():
    """The whirlwind's pickup (0x0b) and a Bubble's touch (4x32) raise the timer too; neither is damage."""
    for name in ('whirlwind', 'bubble'):
        _, reasons = played(name)
        assert 'hit' not in reasons, name
    case = json.loads((FIXTURES / 'bubble.json').read_text())
    assert case['record']['bubble_touches'] == 2


def test_a_key_spent_on_a_door_off_the_route_fails():
    """3x59 from N leaves S; a key spent on its locked E door is the critic's wasted key. The same door spent from
    S, where the step leaves E, is the route's."""
    judge, reasons = played('wasted-key')
    assert reasons == {'wrong-door'}
    assert 'opened the E door' in judge.failure['detail']
    case = json.loads((FIXTURES / 'key-on-exit.json').read_text())
    assert case['record']['keys_in'] - case['record']['keys_out'] == 1
    _, reasons = played('key-on-exit')
    assert 'wrong-door' not in reasons


def test_a_bomb_drop_left_in_reach_fails():
    """2x3e: a bomb drop 4 tiles from Link with 510 frames of life, the bag at 1 of 8, left in the room."""
    judge, reasons = played('bomb-drop-left')
    assert reasons == {'bomb-drop'}
    assert 'left in the room' in judge.failure['detail'] and 'bag 1/8' in judge.failure['detail']


def test_a_fairy_skipped_while_a_heart_brings_him_full_passes():
    """2x2e: the fairy is left, but a heart brings Link to full health before he leaves: no failure. The same
    room's fairy left while he leaves hurt fails."""
    _, reasons = played('fairy-skipped-full')
    record = json.loads((FIXTURES / 'fairy-skipped-full.json').read_text())['record']
    assert reasons == set() and record['health_out'] == record['max_health']
    judge_hurt, reasons = played('fairy-skipped-hurt')
    assert reasons == {'heal-drop'} and 'fairy drop' in judge_hurt.failure['detail']


def test_the_rooms_bombs_left_below_the_routes_floor_fail():
    """3x5b's last pass takes the room's bombs below 7 (`treasure_below_rooms`): left with 3 in, the bag at 6."""
    _, reasons = played('bomb-treasure-left')
    assert 'bomb-treasure' in reasons


def test_the_rivers_zora_does_not_fail_cleared():
    """0x47 says clear: true; its Zora (only the magic sword kills one reliably) is alive at the exit."""
    _, reasons = played('zora-left')
    assert 'not-cleared' not in reasons


def test_a_refused_treasure_taken_fails_version_3():
    """5x65 heading W refuses its treasure (routes.yaml `treasure: refuse`, the owner, Dec 17): a visit that takes the
    room's four bombs (its item-taken flag clear as Link comes in, set as he leaves) fails; one that leaves them
    passes."""
    judge, reasons = played('refused-taken')
    assert 'refused-taken' in reasons and judge.refuses and judge.taken_in is False
    assert V.CRITERIA_VERSION == 3 and 'refuse' in V.CRITERIA['treasure']
    _, reasons = played('refused-left')
    assert 'refused-taken' not in reasons


def test_record_failures():
    step = {'way': 'plain', 'stretch': 'd4-island', 'exit': 'N', 'treasure': None}
    visit = {'outcome': 'death', 'cheated_bombs': 1, 'cheated_keys': 0, 'cheated_rupees': 0, 'clip_done': 1,
             'hits': 2, 'health_in': 3.0, 'health_out': 0.0}
    reasons = [f['reason'] for f in V.record_failures(visit, step, boomerangs=1)]
    assert reasons == ['exit', 'cheat', 'clip', 'boomerang', 'hit']


def test_health_reads_both_spellings_of_a_whole_heart():
    ram = bytearray(0x2800)
    ram[V.HEARTS], ram[V.PARTIAL] = 0x34, 0x00           # 4 containers... filled 4 of them, partial empty
    whole = V.health(ram)
    ram[V.HEARTS], ram[V.PARTIAL] = 0x33, 0xA0           # 3 filled and a partial at $A0: the same 4 hearts
    assert V.health(ram) == whole == 4.0
    ram[V.PARTIAL] = 0x40                                # half of the fourth
    assert V.health(ram) == 3.5


def test_the_rooms_bombs_by_the_routes_rule():
    """`zelda::objectives` `step_treasure`: the route's floor (a room's, else `treasure_below`) wins over a step's
    `if_bombs_below` (which `_native.route_steps` writes as text); bombs lying in the room are wanted whatever he came
    in with."""
    steps = _native.route_steps('d3first')
    rules = V.route_bomb_rules('d3first')
    x3f = next(s for s in steps if (s['level'], s['room']) == (8, 0x3f) and s['treasure'])
    assert V.treasure_rule(x3f) == ('if_bombs_below', 5)
    assert V.room_bombs_wanted(x3f, rules, 6, lying=False)          # below the blanket floor of 8, not the step's 5
    x5b = {'exit': 'E', 'treasure': None, 'level': 3, 'room': 0x5b}
    assert V.bomb_floor(x5b, rules) == 7
    assert V.room_bombs_wanted(x5b, rules, 6, lying=False)
    assert V.room_bombs_wanted(x5b, rules, 7, lying=False) is None
    assert V.room_bombs_wanted(x5b, rules, 7, lying=True) == 'lying in the room'
    assert V.room_bombs_wanted({**x5b, 'treasure': 'skip'}, rules, 0, lying=True) is None
    assert V.room_bombs_wanted({**x5b, 'exit': 'triforce'}, rules, 0, lying=True) is None
    assert V.room_bombs_wanted(x5b, {}, 7, lying=False) == 'the step takes them'
    assert V.room_bombs_wanted({**x5b, 'treasure': 'if_bombs_below: 5'}, {}, 5, lying=True) is None


def _row(seed, frames, hearts=3.0, bombs=4, clock=False, waits=0, reversals=0, index=1):
    return {'set': 's', 'seed': seed, 'index': index, 'frames': frames, 'hearts': hearts, 'bombs': bombs,
            'clock': clock, 'waits': waits, 'reversals': reversals}


def test_sample_takes_the_fastest_tier_that_holds_n():
    rows = [_row(s, 100 + s) for s in range(40)]
    picked = V.sample_step(rows, cut10=115, cut20=125, n=10)
    assert picked['tier'] == 'top10' and len(picked['chosen']) == 10 and picked['gap'] == 0
    picked = V.sample_step(rows, cut10=105, cut20=125, n=10)
    assert picked['tier'] == 'top20' and all(r['frames'] <= 125 for r in picked['chosen'])
    picked = V.sample_step(rows, cut10=105, cut20=108, n=50)
    assert picked['tier'] == 'all' and len(picked['chosen']) == 40 and picked['gap'] == 10


def test_sample_caps_games_keeps_groups_and_the_clock():
    rows = [_row(s, 100, hearts=3.0 if s < 60 else 2.0, clock=s % 4 == 0) for s in range(80)]
    rows += [_row(0, 90, index=7)]                       # a second visit of game 0: capped
    picked = V.sample_step(rows, cut10=200, cut20=200, n=40)
    chosen = picked['chosen']
    assert len(chosen) == 40 and len({r['seed'] for r in chosen}) == 40
    groups = {g: sum(V.group_of(r) == g for r in chosen) for g in {(3.0, 4), (2.0, 4)}}
    assert groups == {(3.0, 4): 30, (2.0, 4): 10}
    assert sum(r['clock'] for r in chosen if r['hearts'] == 3.0) == 2      # 5% of 30, rounded half up
    assert sum(r['clock'] for r in chosen if r['hearts'] == 2.0) == 1      # 5% of 10, rounded half up


def test_sample_keeps_the_clock_rare_in_small_groups():
    """Twenty groups of one pick each: no group's 5% reaches one, so the room's N holds exactly one clock visit."""
    rows = [_row(s, 100, hearts=0.5 + (s % 20) / 2, clock=s < 40) for s in range(80)]
    chosen = V.sample_step(rows, cut10=200, cut20=200, n=20)['chosen']
    assert len(chosen) == 20 and sum(r['clock'] for r in chosen) == 1


def test_the_game_cap_applies_within_the_tier():
    """A game with a slow visit of the step it prefers (no waits) and a fast one counts in the 10% tier by its fast
    one: the cap picks among the tier's visits, not before it."""
    rows = [_row(s, 100 + s) for s in range(1, 11)] + [_row(0, 90, waits=3, index=2), _row(0, 300, index=3)]
    picked = V.sample_step(rows, cut10=105, cut20=110, n=5)
    assert picked['tier'] == 'top10' and picked['top10'] == 6


def test_sample_prefers_fewer_waits_and_reversals():
    rows = [_row(s, 100, waits=s % 3, reversals=s % 2) for s in range(30)]
    chosen = V.sample_step(rows, cut10=200, cut20=200, n=5)['chosen']
    assert all(r['waits'] + r['reversals'] == 0 for r in chosen)


def _visit(fought=0, drops=(), health_in=3.0, hits=0, **more):
    return {'goal_fought': fought, 'drops': list(drops), 'health_in': health_in, 'hits': hits, 'bomb_drop_taken': 0,
            'bomb_drop_left': 0, 'bomb_drop_expired': 0, 'bombs_out': 4, **more}


def _drop(kind='heart', deficit=0.0, to_drop=3, hits=0, fate='taken'):
    """A record's drop note (zelda::supply ``DropNote``): the hearts Link missed when it appeared, his walk to it in
    tiles (None: no walk), the hits he took while it lay, what became of it."""
    return {'kind': kind, 'step': 10, 'deficit': deficit, 'to_drop': to_drop, 'to_objective': 5, 'fate': fate,
            'after': 8, 'hits': hits}


def test_a_visits_stratum_is_the_routes_objective_and_a_drop_in_reach_while_hurt():
    """`stratum`: fight or cross by the route's objective in the room (`goal_fought`), `+drop` when a heart or a
    fairy lay in reach while Link was hurt: the situation, whether he took it or not."""
    assert V.stratum(_visit()) == 'cross' and V.stratum(_visit(fought=1)) == 'fight'
    assert V.stratum(_visit(drops=[_drop(deficit=1.0)])) == 'cross+drop'
    assert V.stratum(_visit(fought=1, drops=[_drop(deficit=0.5, fate='left')])) == 'fight+drop'      # left: the same
    assert V.stratum(_visit(fought=1, drops=[_drop(deficit=0.5, fate='expired')])) == 'fight+drop'
    assert V.stratum(_visit(fought=1, drops=[_drop('fairy', hits=1)])) == 'fight+drop'     # hit while it lay
    assert V.stratum(_visit(fought=1, drops=[_drop(), _drop('fairy', deficit=1.5)])) == 'fight+drop'
    assert V.stratum(_visit(fought=1, drops=[_drop()])) == 'fight'                         # at full health
    no_walk = {'deficit': 2.0, 'to_drop': None}                                # no walk led to it when it appeared
    assert V.stratum(_visit(fought=1, drops=[_drop(fate='left', **no_walk)])) == 'fight'
    assert V.stratum(_visit(fought=1, drops=[_drop(fate='expired', **no_walk)])) == 'fight'
    assert V.stratum(_visit(fought=1, drops=[_drop(fate='taken', **no_walk)])) == 'fight+drop'     # and he took it
    assert V.stratum(_visit(fought=1, hits=2)) == 'fight'                                  # hurt, and nothing fell
    assert V.stratum(_visit(bomb_drop_taken=1, bombs_out=8)) == 'cross+bombs'
    assert V.stratum(_visit(fought=1, drops=[_drop(deficit=1.0)], bomb_drop_left=1)) == 'fight+drop+bombs'
    assert V.stratum(_visit(bomb_drop_expired=1, bombs_out=8)) == 'cross'                  # no room in the bag
    for record in ({'step': 245, 'drops': []}, {'step': 245, 'goal_fought': 1}):
        with pytest.raises(V.IndexError_, match='no goal_fought or no drops'):
            V.stratum(record)


def _door():
    """Patra's 9x16 W in small: 300 arrivals, 200 cross in about 400 frames and 100 fight in 900 to 1,400; the
    qualifying visits are 150 crossings and 30 fights (a fight is hit more often), two of the fights hurt with a drop
    in reach."""
    crossed = [_row(s, 380 + s % 40, bombs=6) for s in range(150)]
    fought = [_row(1000 + s, 900 + 15 * s, bombs=2) for s in range(30)]
    for row in crossed:
        row.update(stratum='cross', load='empty')
    for s, row in enumerate(fought):
        row.update(stratum='fight+drop' if s in (7, 20) else 'fight', load='empty')
    strata = {'cross': {'visits': 200, 'frames': sorted(380 + s % 40 for s in range(200))},
              'fight': {'visits': 90, 'frames': sorted(900 + 5 * s for s in range(90))},
              'fight+drop': {'visits': 10, 'frames': sorted(1000 + 30 * s for s in range(10))}}
    return crossed + fought, {name: {**pool, 'loads': {'empty': pool}} for name, pool in strata.items()}


def test_the_fastest_of_a_room_hold_no_fight_and_its_strata_do():
    """One pool cut at the room's own percentiles is all crossings (2.0.6.0's demonstrations of 9x16 W: no fight
    row); by strata the room's 30 are 20 crossings, 9 fights and a fight hurt with a drop, as its 300 arrivals split,
    each the fastest of its own kind."""
    rows, strata = _door()
    frames = sorted(f for s in strata.values() for f in s['frames'])
    cut10, cut20 = V.cuts_of(frames)
    old = V.sample_step(rows, cut10, cut20, n=30)
    assert old['tier'] == 'top20' and {r['stratum'] for r in old['chosen']} == {'cross'}
    assert V.quotas(strata, 30) == {'cross': 20, 'fight': 9, 'fight+drop': 1}
    new = V.sample_step(rows, cut10, cut20, n=30, strata=strata)
    counts = {name: sum(r['stratum'] == name for r in new['chosen']) for name in strata}
    assert counts == {'cross': 20, 'fight': 9, 'fight+drop': 1} and new['gap'] == 0
    assert {name: s['tier'] for name, s in new['strata'].items()} == {'cross': 'top20', 'fight': 'all',
                                                                      'fight+drop': 'top10'}
    assert not any(s['short'] for s in new['strata'].values())
    assert new['tier'] == 'mixed' and new['qualifying'] == 180
    fights = sorted(r['frames'] for r in new['chosen'] if r['stratum'] == 'fight')
    assert fights == sorted(r['frames'] for r in rows if r['stratum'] == 'fight')[:9]     # its fastest
    fight = new['strata']['fight']
    assert (fight['cut10'], fight['share'], fight['visits']) == (V.cuts_of(strata['fight']['frames'])[0], 9, 90)


def test_a_stratum_short_of_its_share_is_taken_whole_and_gives_the_rest_back():
    """7x1c W: 54% of arrivals are hurt with a drop in reach and 18 such visits qualify. The stratum gives all it has,
    marked short, and the rest of its share goes to the step's other strata as their visits split: the step keeps its
    N.  Only when every stratum is taken whole is there a gap."""
    rows, strata = _door()
    rows = [r for r in rows if r['stratum'] != 'fight' or r['seed'] < 1004]       # four qualifying fights
    new = V.sample_step(rows, None, None, n=30, strata=strata)
    counts = {name: sum(r['stratum'] == name for r in new['chosen']) for name in strata}
    assert counts == {'cross': 25, 'fight': 4, 'fight+drop': 1} and new['gap'] == 0 and len(new['chosen']) == 30
    fight, cross = new['strata']['fight'], new['strata']['cross']
    assert (fight['due'], fight['share'], fight['chosen'], fight['short'], fight['pool']) == (9, 4, 4, True, 4)
    assert (cross['due'], cross['share'], cross['chosen'], cross['short']) == (20, 25, 25, False)
    few = [r for r in rows if r['stratum'] != 'cross' or r['seed'] < 10]          # and ten crossings: 16 in all
    new = V.sample_step(few, None, None, n=30, strata=strata)
    assert len(new['chosen']) == 16 and new['gap'] == 14 and new['strata']['fight+drop']['share'] == 2
    assert [s['short'] for s in new['strata'].values()] == [True, True, False]


def test_a_short_stratums_rest_is_shared_again_until_none_runs_short():
    strata = {name: {'visits': visits, 'frames': []} for name, visits in (('cross', 600), ('fight', 300),
                                                                           ('fight+drop', 100))}
    plenty = {'cross': 500, 'fight': 500, 'fight+drop': 500}
    assert V.shares(strata, plenty, 150) == {'cross': 90, 'fight': 45, 'fight+drop': 15}
    assert V.shares(strata, {**plenty, 'fight+drop': 3}, 150) == {'cross': 98, 'fight': 49, 'fight+drop': 3}
    # what it gives back makes the fights run short too: taken whole, the rest to the crossings
    assert V.shares(strata, {'cross': 500, 'fight': 47, 'fight+drop': 3}, 150) == {'cross': 100, 'fight': 47,
                                                                                  'fight+drop': 3}
    assert V.shares(strata, {'cross': 60, 'fight': 47, 'fight+drop': 3}, 150) == {'cross': 60, 'fight': 47,
                                                                                 'fight+drop': 3}


def test_a_room_of_one_stratum_samples_as_one_pool():
    rows = [dict(_row(s, 100 + s, clock=s % 7 == 0, hearts=3.0 if s % 3 else 2.5), stratum='cross', load='empty')
            for s in range(90)]
    frames = sorted(100 + s for s in range(120))
    cut10, cut20 = V.cuts_of(frames)
    for n in (5, 20, 150):
        old = V.sample_step(rows, cut10, cut20, n)
        pool = {'visits': 130, 'frames': frames}
        new = V.sample_step(rows, cut10, cut20, n, strata={'cross': {**pool, 'loads': {'empty': pool}}})
        assert [(r['seed'], r['index']) for r in new['chosen']] == [(r['seed'], r['index']) for r in old['chosen']]
        assert all(new[key] == old[key] for key in ('tier', 'pool', 'top10', 'top20', 'qualifying', 'gap', 'clock'))


def _boss():
    """300 arrivals at a boss, half of them without a bomb; those fights are the slower ones. All got through unhurt."""
    rows = [dict(_row(s, (900 if s % 2 else 400) + s), stratum='fight', bombs=0 if s % 2 else 5,
                 load='empty' if s % 2 else 'bombs') for s in range(300)]
    return rows, V.strata_of((r['stratum'], r['load'], r['frames'], True) for r in rows)


def test_a_sample_holds_empty_bags_as_often_as_arrivals_do():
    """7x2a, 2.0.6.1's games: 48% of arrivals hold no bomb, 1 of the 150 fastest did."""
    rows, strata = _boss()
    picked = V.sample_step(rows, None, None, n=30, strata=strata)
    empty = [r['frames'] for r in picked['chosen'] if r['bombs'] == 0]
    assert len(picked['chosen']) == 30 and len(empty) == 15
    assert max(empty) <= V.cuts_of(strata['fight']['loads']['empty']['frames'])[0]       # the fastest of their own
    few = [r for r in rows if r['bombs'] or r['seed'] < 12]          # six empty bags qualify: all of them, N kept
    picked = V.sample_step(few, None, None, n=30, strata=strata)
    assert len(picked['chosen']) == 30 and sum(r['bombs'] == 0 for r in picked['chosen']) == 6


def test_a_sample_holds_visits_to_rewrite_to_half():
    """6x38: 108 of 150 visits were to rewrite. More than half: each load takes at most half its share from them; a step
    under half keeps the sample it had."""
    rows, strata = _boss()
    plain = V.sample_step(rows, None, None, n=30, strata=strata)
    marred = frozenset(V.visit_key(r) for r in rows if r['frames'] % 100 < 40 or r['frames'] % 3)
    assert sum(V.visit_key(r) in marred for r in plain['chosen']) > 15
    picked = V.sample_step(rows, None, None, n=30, strata=strata, defective=marred)
    assert len(picked['chosen']) == 30 and sum(V.visit_key(r) in marred for r in picked['chosen']) <= 15
    assert sum(r['bombs'] == 0 for r in picked['chosen']) == 15
    some = frozenset(V.visit_key(r) for r in plain['chosen'][:15])
    assert V.sample_step(rows, None, None, n=30, strata=strata, defective=some)['chosen'] == plain['chosen']


def test_n_is_shared_by_the_largest_remainder():
    strata = {name: {'visits': visits, 'frames': []} for name, visits in (('cross', 4074 - 700), ('cross+drop', 610),
                                                                           ('fight', 90))}
    assert V.quotas(strata, 150) == {'cross': 124, 'cross+drop': 23, 'fight': 3}
    assert sum(V.quotas(strata, 7).values()) == 7


def _old_set(tmp_path, runs: list) -> Path:
    """A set with an index from before the strata: its records, an empty replay folder, the index's rows (every
    through visit that took no hit) and its summary, both without strata."""
    records = tmp_path / 'games.jsonl'
    records.write_text(''.join(json.dumps(run) + '\n' for run in runs))
    (tmp_path / 'games').mkdir(exist_ok=True)
    rows, steps = [], {}
    for run in runs:
        for k, v in enumerate(run['rooms']):
            if v.get('step') is None:
                continue
            s = steps.setdefault(str(v['step']), {
                'step': v['step'], 'room': '9x16', 'entry': 'W', 'exit': 'N', 'specialist': 'patra', 'visits': 0,
                'outcomes': {}, 'through': 0, 'frames': [], 'qualifying': 0, 'clock': 0, 'failed': {}, 'reasons': {},
                'examples': {}})
            s['visits'] += 1
            if v['outcome'] == 'exit-correct':
                s['through'] += 1
                s['frames'] = sorted([*s['frames'], v['frames']])
                if not v['hits']:
                    s['qualifying'] += 1
                    rows.append({'seed': run['seed'], 'step': v['step'], 'index': k, 'frames': v['frames'],
                                 'hearts': v['health_in'], 'bombs': v['bombs_in'], 'clock': False, 'waits': 0, 'reversals': 0})
    header = {'kind': 'visit-index', 'criteria_version': V.CRITERIA_VERSION, 'route_identity': 'r', 'games': len(runs),
              'visits': sum(s['visits'] for s in steps.values()), 'qualifying': len(rows)}
    V.write_lines(tmp_path / f'games{V.INDEX_SUFFIX}', [header, *rows])
    (tmp_path / f'games{V.SUMMARY_SUFFIX}').write_text(json.dumps({'steps': steps}))
    return records


def test_an_index_from_before_the_strata_takes_them_from_its_records(tmp_path, capsys):
    """The existing index of 2.0.5.0's games has no strata: each row's and each step's are read from the set's
    records (nothing is played), a sample then holds the fight; records that are not the index's are refused."""
    def game(seed):
        fought = seed % 3 == 0                       # a third of the arrivals fight
        visit = _visit(fought=int(fought), hits=int(fought and seed % 2), step=245, outcome='exit-correct',
                       frames=(900 if fought else 400) + seed, max_health=6, bombs_in=4)
        off_route = {'step': None, 'outcome': 'exit-correct', 'frames': 50}
        died = _visit(fought=1, hits=3, step=245, outcome='death', frames=300, max_health=6, bombs_in=4)
        return {'seed': seed, 'rooms': [off_route, visit] + ([died] if seed == 5 else [])}

    records = _old_set(tmp_path, [game(seed) for seed in range(60)])
    said = []
    mined = V.Mined([records], log=said.append)
    assert len(said) == 1 and 'from before the strata' in said[0]
    assert {r['stratum'] for r in mined.rows[245]} == {'cross', 'fight'}
    strata = mined.summary[245]['strata']
    assert {name: s['visits'] for name, s in strata.items()} == {'cross': 40, 'fight': 21}     # the death is a fight
    assert len(strata['fight']['frames']) == 20 and sum(len(s['frames']) for s in strata.values()) == 60
    picked = V.sample(mined, 12)[245]
    assert {name: s['share'] for name, s in picked['strata'].items()} == {'cross': 8, 'fight': 4}
    assert sorted(r['frames'] for r in picked['chosen'] if r['stratum'] == 'fight') == [900, 906, 912, 918]
    out = tmp_path / 'sample.jsonl'
    assert V.main(['sample', str(records), '--out', str(out), '--n', '12']) == 0
    assert 'from before the strata' in capsys.readouterr().err
    header, *rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert header['steps']['245']['strata']['fight']['chosen'] == 4 and len(rows) == 12
    assert {(r['stratum'], r['sample_tier']) for r in rows} == {('cross', 'top20'), ('fight', 'all')}
    # the records of another set (a visit more): refused, not sampled on the wrong shares
    records.write_text(records.read_text() + json.dumps(game(61)) + '\n')
    with pytest.raises(V.IndexError_, match="are not those of the index's summary"):
        V.Mined([records])


def test_a_stale_index_is_refused(tmp_path):
    path = tmp_path / 'x.visits.jsonl.gz'
    V.write_lines(path, [{'kind': 'visit-index', 'criteria_version': V.CRITERIA_VERSION - 1}])
    with pytest.raises(V.IndexError_):
        V.load_index(path)


# ------------------------------------------------------------------------------------------------ mined demonstrations

def _mined(name: str) -> dict:
    return json.loads((FIXTURES / f'mined-{name}.json').read_text())


def _demo_hits():
    import importlib.util
    spec = importlib.util.spec_from_file_location('demo_hits', FIXTURES.parents[2] / 'scripts' / 'demo_hits.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_sampled_visit_becomes_todays_rows_with_the_old_actions(tmp_path):
    """4x32 W->cave (route-po seed 350): played from its entry state through like-like@d3first, decision for decision
    at the replay's frames and on its machine: 78 rows of today's observation and mask, each the recorded action in
    today's indices and legal under the mask. Its Bubble's touch is a hit to demo_hits' rule and none to the index's
    (`--bubbles`)."""
    from triforce.demos import action_indices, legal, write_demos
    row = _mined('bubble')
    [(_, arrays, drop)] = V.convert_game(('d3first', str(FIXTURES), [row]))
    assert drop is None and arrays['actions'].shape == (78, 3) and arrays['mask'].shape[0] == 78
    replay = _native.Replay((FIXTURES / row['replay']).read_bytes())
    decisions = replay.decisions()
    recorded = [action_indices(V.action_text(replay.meta['actions'], a)) for f, a in
                zip(decisions['frame'], decisions['action']) if row['frame_in'] <= f < row['frame_out']]
    assert [tuple(a) for a in arrays['actions']] == recorded
    assert all(legal(m, tuple(a)) for m, a in zip(arrays['mask'], arrays['actions']))
    assert arrays['obs/entity_threat'].any() and arrays['obs/chase'].any()
    # Today's observation (schema 14, docs/bomb-proximity.md): every key at `OBS_SPEC`'s width, the bomb columns too.
    assert _native.OBS_SCHEMA_VERSION == 14
    for key, spec in _native.OBS_SPEC.items():
        name = 'mask' if key == 'action_mask' else f'obs/{key}'
        assert arrays[name].shape[1:] == tuple(spec['shape']), (key, arrays[name].shape)
    assert arrays['obs/entity_features'].shape[2] == 41 and arrays['obs/link'].shape[1] == 104
    write_demos(path := tmp_path / 'rows.npz', arrays)
    hits = _demo_hits()
    assert hits.main([str(path)]) == 1 and hits.main(['--bubbles', str(path)]) == 0


def _diverging(tmp_path: Path, name: str) -> dict:
    """Fixture `name`'s visit (its sample row) beside its replay under `tmp_path`, from its entry state with the
    random register's first byte ($0018) written another value: a machine the chain never had."""
    import shutil
    shutil.copy(FIXTURES / f'mined-{name}.tfreplay', tmp_path)
    state = (FIXTURES / f'mined-{name}.state').read_bytes()
    game = _native.Game()
    game.load(state, randomize_rng=False, controllable=True)
    (tmp_path / f'mined-{name}.state').write_bytes(bytes(_native.state_poke(state, [(0x18, game.read(0x18) ^ 0xFF)])))
    return _mined(name)


def test_a_cave_entry_converts_from_the_index_state():
    """0x2f's take-any cave from S (route-po-fresh seed 1988, the cave's third visit): the index's entry state is the
    cave init's last frame, 36 frames after the chain's executor began its cave wait. The executor counts that wait
    from the init's end (`CAVE_COOLDOWN`), so today's env decides on the chain's frame and machine (CaveEntry, Dec 17:
    counted from the load, it decided 37 frames late and the visit was dropped as diverged)."""
    [(_, arrays, drop)] = V.convert_game(('d3first', str(FIXTURES), [_mined('take-any')]))
    assert drop is None and arrays['actions'].shape == (1, 3)


def test_a_visit_that_leaves_the_replay_is_dropped(tmp_path):
    """The take-any visit from another machine than the chain's (its random register written): the machine differs
    at decision 0."""
    [(_, arrays, drop)] = V.convert_game(('d3first', str(tmp_path), [_diverging(tmp_path, 'take-any')]))
    assert arrays is None and drop[0] == 'diverged' and drop[1].startswith('decision 0 (frame 25)')


def test_the_power_on_start_converts_from_the_replays_machine():
    """0x77 from the game's start: from the index's entry state today's env decides a frame before the chain did;
    from the replay's machine `START_LEAD` frames before the chain's first decision it decides on the chain's frame
    and machine, and the visit converts whole (15 decisions)."""
    [(_, arrays, drop)] = V.convert_game(('d3first', str(FIXTURES), [_mined('start')]))
    assert drop is None and arrays['actions'].shape == (15, 3)


def test_an_action_todays_mask_forbids_drops_the_visit(monkeypatch):
    """The whole visit goes at the first recorded action today's mask leaves out (here: every swing, forbidden)."""
    from triforce import demos
    sword = list(_native.ACTION_KINDS).index('SWORD')
    original = demos.legal
    monkeypatch.setattr(demos, 'legal', lambda mask, indices: indices[0] != sword and original(mask, indices))
    [(_, arrays, drop)] = V.convert_game(('d3first', str(FIXTURES), [_mined('bubble')]))
    assert arrays is None and drop[0] == 'masked' and 'SWORD' in drop[1]


def test_action_text_reads_the_replays_table():
    table = _native.Replay((FIXTURES / 'mined-bubble.tfreplay').read_bytes()).meta['actions']
    kinds = table['kinds']
    assert V.action_text(table, [kinds.index('MOVE'), 3, 2]) == 'MOVE E 16'
    assert V.action_text(table, [kinds.index('WAIT'), 0, 1]) == 'WAIT N 4'
    assert V.action_text(table, [kinds.index('SWORD'), 1, 0]) == 'SWORD S'
    assert V.action_text(table, [kinds.index('SWORD'), 1, 1]) == 'SWORD S SPLIT'
    assert V.action_text(table, [kinds.index('RECORDER'), 0, 0]) == 'RECORDER'


def test_parts_merge_into_one_file_a_step_and_the_tally(tmp_path):
    """`demos` then `demos-merge` on a three-visit sample: the converted steps' files under their doors, the dropped
    one (the take-any visit from a machine the chain never had, `_diverging`) tallied with its reason and no file; a
    skipped door converts nothing and is tallied as kept scripted; `--only` converts and tallies its doors alone."""
    import shutil
    import numpy as np
    from triforce.demos import load_demos, recorded_switches
    (tmp_path / 'fx.jsonl').write_text('')
    (tmp_path / 'replays' / 'fx').mkdir(parents=True)
    cases = (('bubble', 1), ('take-any', 2), ('start', 3))
    for name in ('bubble', 'start'):
        for suffix in ('tfreplay', 'state'):
            shutil.copy(FIXTURES / f'mined-{name}.{suffix}', tmp_path)
    _diverging(tmp_path, 'take-any')
    rows = [{**_mined(name), 'set': 'fx', 'seed': seed} for name, seed in cases]
    sample = tmp_path / 'sample.jsonl'
    sample.write_text('\n'.join(json.dumps(x) for x in [{'kind': 'visit-sample', 'sets': [str(tmp_path / 'fx.jsonl')]},
                                                       *rows]) + '\n')
    out = tmp_path / 'build'
    assert V.main(['demos', str(sample), '--out', str(out)]) == 0
    assert V.main(['demos-merge', str(sample), '--out', str(out), '--table', str(tmp_path / 't.md')]) == 0
    tally = json.loads((out / V.DEMOS_TALLY).read_text())
    steps = {t['step']: t for t in tally['steps']}
    assert steps[38]['file'] == 'mined-4_32w.npz' and steps[38]['converted'] == 1 and steps[38]['rows'] == 78
    assert steps[0]['file'] == 'mined-0_77start.npz' and steps[0]['rows'] == 15
    assert steps[187]['file'] is None and steps[187]['dropped'] == {'diverged': 1}
    assert tally['families'] == {'like-like': {'files': ['mined-4_32w.npz'], 'groups': ['4_32w']},
                                 'ow-start': {'files': ['mined-0_77start.npz'], 'groups': ['0_77start']}}
    assert load_demos([out / 'mined-4_32w.npz'])[2].shape == (78, 3)
    with np.load(out / 'mined-4_32w.npz') as data:
        assert recorded_switches(data) == V.task_switches('like-like', 'd3first')
        assert recorded_switches(data)['threat'] and recorded_switches(data)['chase']
    assert sorted(p.name for p in out.iterdir()) == ['mined-0_77start.npz', 'mined-4_32w.npz', V.DEMOS_TALLY]
    assert '| like-like | 1 | 1 | 1 | 0 | 78 |' in (tmp_path / 't.md').read_text()
    skipped = tmp_path / 'skipped'
    assert V.main(['demos', str(sample), '--out', str(skipped), '--skip', '0_2fcave']) == 0
    assert V.main(['demos-merge', str(sample), '--out', str(skipped)]) == 0
    steps = {t['step']: t for t in json.loads((skipped / V.DEMOS_TALLY).read_text())['steps']}
    assert steps[187]['skipped'] and steps[187]['dropped'] == {} and steps[38]['converted'] == 1
    alone = tmp_path / 'alone'
    assert V.main(['demos', str(sample), '--out', str(alone), '--only', '0_77start']) == 0
    assert V.main(['demos-merge', str(sample), '--out', str(alone)]) == 0
    steps = json.loads((alone / V.DEMOS_TALLY).read_text())['steps']
    assert [(t['step'], t['converted'], t['rows']) for t in steps] == [(0, 1, 15)]
    assert sorted(p.name for p in alone.iterdir()) == ['mined-0_77start.npz', V.DEMOS_TALLY]
