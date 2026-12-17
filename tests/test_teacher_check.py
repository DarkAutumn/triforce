"""A teacher's exit check (``triforce.lab.teacher_check``, docs/lab.md "A teacher's exit check"): the decisions are
decoded into WAITs and MOVE reversals; an evaluation's record becomes the start room's row; a NEW teacher slower,
dithering, hit more, dying more or leaving its drops is flagged against the base, and one drawn from the same
distribution passes; a room entry with too few visits is not judged; the plan keeps the rooms asked for and the
states both codes have; the overlay fixes the hearts and the state order; on recorded visits
(``tests/fixtures/teacher_check/make_fixtures.py``), a stall waiting on a burning tree, a bomb wall, the draining
pond or a kill's drop is not counted, and every other stall is."""

import json
from pathlib import Path

import numpy as np
import pytest

from triforce import _native
from triforce.lab import teacher_check as tc

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'teacher_check'


def _joint(kind: int, direction: int, duration: int = 3) -> str:
    return f"{kind * 32 + direction * 4 + duration:02x}"


def _record(seed: int, frames: int, *, hits=0, lost=0.0, actions='', ending='exit-correct', bombs=0,
            dropped=None, taken=None, room=(3, 0x7b), entry='e') -> dict:
    dropped, taken = dropped or {}, taken or {}
    return {'start_state': f"d3first_{room[0]}_{room[1]:02x}{entry}_0", 'room': [room[0], room[1], False],
            'seed': seed, 'ending': ending, 'success': ending in ('exit-correct', 'triforce-collected'),
            'entry': entry, 'hearts': {'dropped': dropped.get('heart', 0), 'taken': taken.get('heart', 0)},
            'visits': [{'level': room[0], 'room': room[1], 'in_cave': False, 'frames': frames, 'hits': hits,
                        'health_lost': lost, 'decisions': {'actions': actions}, 'bomb_placed': bombs,
                        'bomb_tenth_tries': 0, 'cheated_bombs': 0, 'bomb_dropped': dropped.get('bombs', 0),
                        'bomb_drop_taken': taken.get('bombs', 0), 'drops': dropped, 'pickups': taken}]}


def _rows(records, hearts='full') -> list:
    return [tc.visit_row(r, 'zol', hearts) for r in records]


def _side(rows) -> dict:
    return {'teacher': 'x', 'rows': rows, 'hearts': {'full': 1.0}}


def test_decode_counts_waits_and_reversals():
    w, e, n, s = (_joint(0, d) for d in (2, 3, 0, 1))
    wait = _joint(1, 0, 0)
    assert tc.decode(w + e + w + e) == (4, 0, 3)            # W32 <-> E32 three times
    assert tc.decode(w + wait + e) == (3, 1, 0)             # a WAIT between breaks the pair
    assert tc.decode(n + s + _joint(0, 1, 0)) == (3, 0, 1)  # N -> S at any length, S -> S is no reversal
    assert tc.decode(_joint(0, 4) + _joint(0, 7)) == (2, 0, 1)   # NW <-> SE
    assert tc.decode('ff' + w + e) == (3, 0, 1)             # a kind past the byte is no MOVE
    assert tc.decode('') == (0, 0, 0)


def test_names_rooms_and_hearts():
    assert tc.parse_rooms('3x7b, 9:0x30') == {(3, 0x7b), (9, 0x30)}
    assert tc.parse_rooms(None) is None
    assert tc.state_room('d3first_3_7be_0') == (3, 0x7b, 'e')
    assert tc.state_room('d3first_9_04c_v2_1') == (9, 0x04, 'c')
    assert tc.parse_hearts('full,half,0.25') == {'full': 1.0, 'half': 0.5, 'f0.25': 0.25}


def test_visit_row_reads_the_start_room():
    record = _record(2000, 300, hits=2, lost=1.5, actions=_joint(0, 2) + _joint(0, 3) + _joint(1, 0, 0), bombs=1,
                     dropped={'bombs': 2, 'rupee': 1, 'blue_rupee': 1, 'heart': 1},
                     taken={'bombs': 1, 'rupee': 3, 'heart': 1})
    row = tc.visit_row(record, 'zol', 'full')
    assert (row['level'], row['room'], row['entry'], row['frames'], row['hits'], row['lost']) == \
        (3, 0x7b, 'E', 300, 2, 1.5)
    assert (row['decisions'], row['waits'], row['reversals'], row['bombs']) == (3, 1, 1, 1)
    assert row['dropped'] == {'bombs': 2, 'hearts': 1, 'rupees': 2, 'fairies': 0}
    assert row['taken'] == {'bombs': 1, 'hearts': 1, 'rupees': 2, 'fairies': 0}       # no more taken than dropped
    record['visits'][0]['room'] = 0x6b
    assert tc.visit_row(record, 'zol', 'full') is None


def test_the_same_play_passes_and_a_slow_dithering_one_is_flagged():
    rng = np.random.default_rng(1)
    base = _rows(_record(2000 + i, int(rng.normal(285, 15))) for i in range(100))
    same = _rows(_record(2000 + i, int(rng.normal(285, 15))) for i in range(100))
    check = tc.judge(_side(same), _side(base))
    assert check['verdict'] == 'PASS'
    assert check['rooms']['3x7b']['verdict'] == 'PASS'
    walk = (_joint(0, 2) + _joint(0, 3)) * 4
    slow = _rows(_record(2000 + i, int(rng.normal(420, 40)) + (600 if i % 3 == 0 else 0), actions=walk)
                 for i in range(100))
    check = tc.judge(_side(slow), _side(base))
    entry, = check['entries']
    assert check['verdict'] == 'LOOK' and entry['verdict'] == 'LOOK'
    assert {'p50', 'p90', 'reversals'} <= set(entry['flags'])
    assert '3x7b E (zol, full)' in entry['look'] and '--room 3:0x7b' in entry['look']
    assert [r['seed'] for r in entry['worst']['p90']] == [r['seed'] for r in sorted(slow, key=lambda r: -r['frames'])[:3]]
    assert '**LOOK**' in tc.card(check)


def test_hits_deaths_and_left_drops_are_flagged():
    base = _rows(_record(2000 + i, 500, hits=int(i % 10 == 0), lost=0.5 * (i % 10 == 0),
                         dropped={'bombs': 1}, taken={'bombs': 1}) for i in range(100))
    worse = _rows(_record(2000 + i, 500, hits=1 + (i % 2), lost=1.0 + (i % 2),
                          ending='death' if i % 5 == 0 else 'exit-correct',
                          dropped={'bombs': 1}, taken={'bombs': int(i % 4 == 0)}) for i in range(100))
    entry, = tc.judge(_side(worse), _side(base))['entries']
    assert {'hits', 'lost', 'wins', 'end:death', 'taken:bombs'} <= set(entry['flags'])
    assert 'p50' not in entry['flags']


def test_small_differences_stay_under_the_floors():
    base = _rows(_record(2000 + i, 1000 + i) for i in range(400))
    # 10% slower and a few more hits on many visits: beyond 2.5 SE, under the floors
    near = _rows(_record(2000 + i, 1100 + i, hits=int(i % 10 == 0)) for i in range(400))
    entry, = tc.judge(_side(near), _side(base))['entries']
    assert entry['flags'] == []


def test_too_few_visits_are_not_judged():
    base = _rows(_record(2000 + i, 300) for i in range(tc.MIN_VISITS - 1))
    entry, = tc.judge(_side(base), _side(base))['entries']
    assert entry['verdict'] == 'NOT JUDGED' and entry['metrics'] == []


def test_plan_keeps_the_rooms_asked_for_and_the_shared_states():
    keys = ['zol@d3first', 'gibdo@d3first']
    new = {'zol@d3first': {'states': ['d3first_3_7be_0', 'd3first_3_6bs_0', 'd3first_4_40s_0']},
           'gibdo@d3first': {'states': ['d3first_5_66w_0']}}
    base = {'zol@d3first': {'states': ['d3first_3_7be_0', 'd3first_4_40s_0']}, 'gibdo@d3first': {'states': []}}
    chosen, notes = tc.plan(keys, new, base, {(3, 0x7b), (3, 0x6b)}, None)
    assert chosen == {'zol@d3first': ['d3first_3_7be_0']}
    assert notes == ["zol@d3first d3first_3_6bs_0: not a start state of the base's task (not compared)"]
    chosen, _ = tc.plan(keys, new, None, None, {'gibdo'})
    assert chosen == {'gibdo@d3first': ['d3first_5_66w_0']}


def _filed(episodes: int, states: dict, tag: str) -> dict:
    """A filed record of ``states`` ({key: states}) at seed 2000 and ``episodes`` a state, one row a state and hearts
    level marked ``tag``."""
    rows = [{'family': key.split('@')[0], 'state': state, 'hearts': hearts, 'tag': tag}
            for key, found in states.items() for state in found for hearts in ('full', 'half')]
    return {'seed': 2000, 'episodes_per_state': episodes, 'act': 'temperature:0.5+relax:16',
            'hearts': {'full': 1.0, 'half': 0.5}, 'states': states, 'rows': rows}


def test_base_records_of_other_settings_hide_no_older_rooms():
    # Backlog 4894b557, gen4-walkers/s1: three records at 100 episodes a state (one of them filed again later), then
    # 4x12 alone at 200. The whole group's check compares against the 100-episode set, every room, the refiled
    # rooms' later rows; a check of 4x12 alone takes the newer 200-episode record; a check whose rooms no one set
    # holds is refused, naming what each lacks.
    skg = {'stalfos-keese-gel@d3first': ['d3first_1_53s_0', 'd3first_1_23e_0']}
    vire = {'vire@d3first': ['d3first_4_12s_0', 'd3first_6_39w_0']}
    filed = [_filed(100, skg, 'old'), _filed(100, vire, 'old'), _filed(100, skg, 'new'),
             _filed(200, {'vire@d3first': ['d3first_4_12s_0']}, '4x12')]
    candidates = tc.merge_records(filed, 'gen4-walkers/s1')
    assert [c['episodes_per_state'] for c in candidates] == [100, 200]
    every = {**skg, **vire}
    base = tc.choose_base(candidates, every, 'gen4-walkers/s1')
    assert base['episodes_per_state'] == 100 and base['states'] == {k: sorted(v) for k, v in every.items()}
    assert {(r['family'], r['tag']) for r in base['rows']} == {('stalfos-keese-gel', 'new'), ('vire', 'old')}
    assert len(base['rows']) == 8
    alone = tc.choose_base(candidates, {'vire@d3first': ['d3first_4_12s_0']}, 'gen4-walkers/s1')
    assert alone['episodes_per_state'] == 200 and {r['tag'] for r in alone['rows']} == {'4x12'}
    # a 4x12 record of a state the 100-episode set never played: no set holds both, refused
    candidates = tc.merge_records([*filed[:3], _filed(200, {'vire@d3first': ['d3first_4_12n_0']}, '4x12')], 'w')
    with pytest.raises(SystemExit, match=r'no filed record set holds every start state asked for(.|\n)*'
                                         r'seed 2000, 100 episodes.*lacks 1 of 5 \(vire d3first_4_12n_0\)(.|\n)*'
                                         r'seed 2000, 200 episodes.*lacks 4 of 5'):
        tc.choose_base(candidates, {**every, 'vire@d3first': [*vire['vire@d3first'], 'd3first_4_12n_0']}, 'w')


def test_overlay_fixes_hearts_and_states():
    text = tc.overlay_text('/x/specialists/d3first/zol.yaml', 'zol', 'half', 0.5, ['d3first_3_7be_0', 'd3first_4_40s_0'])
    assert 'extends: /x/specialists/d3first/zol.yaml' in text
    assert 'start_states: [d3first_3_7be_0, d3first_4_40s_0]' in text
    assert 'hp: [0.5, 0.5]' in text and 'chain_hp: null' in text and 'chain_bombs: null' in text


def test_judge_again_from_a_folder(tmp_path, capsys):
    rows = _rows(_record(2000 + i, 300) for i in range(30))
    for side in ('new', 'base'):
        (tmp_path / f'{side}.record.json').write_text(json.dumps(_side(rows)), encoding='utf-8')
    assert tc.main(['--judge', str(tmp_path)]) == 0
    assert json.loads((tmp_path / 'check.json').read_text())['verdict'] == 'PASS'
    assert (tmp_path / 'card.md').read_text().startswith('# Teacher exit check')
    assert 'PASS' in capsys.readouterr().out


def test_spoiled_bombs_and_fuse_swings_are_flagged():
    def bombing(rows, spoiled_every, swing_every):
        for i, row in enumerate(rows):
            row.update(bombs=2, nothing=0, parried=0, judged=2, spoiled=int(i % spoiled_every == 0),
                       swing=2 if i % swing_every == 0 else 1)
        return rows
    base = bombing(_rows(_record(2000 + i, 500) for i in range(200)), 10, 4)      # 5% spoiled, 62% swings
    worse = bombing(_rows(_record(2000 + i, 500) for i in range(200)), 3, 1)      # 17% spoiled, 100% swings
    entry, = tc.judge(_side(worse), _side(base))['entries']
    assert {'spoiled', 'swing'} <= set(entry['flags'])
    same, = tc.judge(_side(base), _side(base))['entries']
    assert same['flags'] == []


def _visit(name: str) -> tuple[list, list]:
    """A fixture's decisions: (input frames, joint codes)."""
    found = _native.Replay((FIXTURES / f'{name}.tfreplay').read_bytes()).decisions()
    return ([int(f) for f in found['frame']],
            [min(255, k * 32 + d * 4 + u) for k, d, u in found['action'].tolist()])


def _scanned(name: str, level: int, room: int) -> tuple[dict, dict]:
    """A fixture's row as the record counts it, and after its stalls waiting on an event are taken out."""
    _, codes = _visit(name)
    decisions, waits, reversals = tc.decode(bytes(codes).hex())
    raw = {'decisions': decisions, 'waits': waits, 'reversals': reversals, 'exempt': None}
    row = dict(raw)
    assert tc.exempt_stalls(row, tc.event_waits(str(FIXTURES / f'{name}.tfreplay'), level, room))
    return raw, row


def test_waiting_on_a_burning_tree_is_not_counted():
    """ox6d N (gen5-overworld/r1): Link steps N and S while his fire burns Level 8's tree (the owner, Dec 15)."""
    raw, row = _scanned('ox6dN-burn', 0, 0x6d)
    assert (raw['waits'], raw['reversals']) == (0, 16)
    assert (row['waits'], row['reversals']) == (0, 0)
    assert [e['kind'] for e in row['exempt']['events']] == ['burn']


def test_waiting_on_a_bomb_wall_is_not_counted_overworld_and_dungeon():
    """ox05 E's rock wall (its 5 WAITs on entering wait on a kill's drop) and 5x65 E's W wall."""
    raw, row = _scanned('ox05E-rock-wall', 0, 0x05)
    assert (raw['waits'], raw['reversals']) == (5, 6)
    assert (row['waits'], row['reversals']) == (0, 0)
    assert [e['kind'] for e in row['exempt']['events']] == ['drop', 'bomb-wall']
    raw, row = _scanned('5x65E-bomb-wall', 5, 0x65)
    assert (raw['waits'], raw['reversals']) == (7, 4)
    assert (row['waits'], row['reversals']) == (0, 0)
    event, = row['exempt']['events']
    assert event['kind'] == 'bomb-wall' and event['frame'] - event['from'] == 80   # laid, blast over, 8 to open


def test_waiting_on_the_pond_is_not_counted_but_the_stairs_overshoot_is():
    """ox42 S: 6 reversals while the recorder drains the pond; 2 more at the stairs 20 and 28 frames after they
    appear (the longest wait outside the drain in the owner's ox42 clips) still count."""
    raw, row = _scanned('ox42S-pond', 0, 0x42)
    assert (raw['waits'], raw['reversals']) == (0, 8)
    assert (row['waits'], row['reversals']) == (0, 2)
    assert [e['kind'] for e in row['exempt']['events']] == ['pond']


def test_a_stall_with_no_bomb_fire_drain_or_drop_is_counted():
    """The owner's negative: 0x38 W's 19 WAITs, in a room where Link bombs, burns and plays nothing."""
    raw, row = _scanned('0x38W-waits', 0, 0x38)
    assert raw['waits'] == 19
    assert row == {**raw, 'exempt': {'decisions': 33, 'waits': 0, 'reversals': 0, 'events': []}}


def test_waiting_on_a_kills_drop_is_not_counted():
    """ox05 E half, seed 2017: 15 WAITs (frames 90-104) while a sword kill's death sparkle turns into its drop (the
    owner, Dec 15: "waiting on a drop is fine")."""
    raw, row = _scanned('ox05E-kill-drop', 0, 0x05)
    assert raw['waits'] == 15
    assert row['waits'] == 0
    drop = row['exempt']['events'][0]
    assert drop['kind'] == 'drop' and drop['frame'] - drop['from'] == 19          # the sparkle, kill to drop


def test_waiting_after_a_kill_that_drops_nothing_is_counted():
    """ox05 E half, seed 2072: the same kill drops nothing, and its 9 WAITs (frames 90-98) count."""
    raw, row = _scanned('ox05E-kill-no-drop', 0, 0x05)
    assert raw['waits'] == 9
    assert row['waits'] == 9
    assert [e['kind'] for e in row['exempt']['events']] == ['bomb-wall']


def test_the_burn_is_exempt_and_the_overshoot_after_it_counts():
    """The owner's ox6d N clip (23 reversals, 459 frames): Link waits while the tree burns (not counted), then misses
    Level 8's entrance walking too high, overshoots it and stalls a bit before entering (counted, though short)."""
    raw, row = _scanned('ox6dN-burn-overshoot', 0, 0x6d)
    assert raw['reversals'] == 23
    assert row['reversals'] == 8
    burn, = row['exempt']['events']
    frames, codes = _visit('ox6dN-burn-overshoot')
    after = burn['frame'] + tc.EVENT_AFTER
    counted = [f for f, mark in zip(frames, tc.stalls(codes)) if mark == 'reversal' and f > after]
    assert len(counted) == 8 and min(counted) - burn['frame'] > 4 * tc.EVENT_AFTER    # 36 frames after the burn


def test_judge_again_scans_kept_replays_once(tmp_path):
    """``--judge`` on a folder whose records predate the exemption: the kept replays are scanned, the records
    rewritten, and a second judge takes nothing out twice."""
    _, codes = _visit('ox6dN-burn')
    rows = []
    for i in range(30):
        record = _record(2000 + i, 380, actions=bytes(codes).hex(), room=(0, 0x6d), entry='n')
        row = tc.visit_row(record, 'ow', 'full')
        row.pop('exempt')                       # a record from before Dec 15
        row['replay'] = 'replays/ox6dN-burn.tfreplay'
        rows.append(row)
    for side in ('new', 'base'):
        (tmp_path / side / 'replays').mkdir(parents=True)
        (tmp_path / side / rows[0]['replay']).write_bytes((FIXTURES / 'ox6dN-burn.tfreplay').read_bytes())
        (tmp_path / f'{side}.record.json').write_text(json.dumps(_side(rows)), encoding='utf-8')
    for _ in range(2):
        assert tc.main(['--judge', str(tmp_path)]) == 0
        new = json.loads((tmp_path / 'new.record.json').read_text())
        assert {(r['reversals'], r['exempt']['reversals']) for r in new['rows']} == {(0, 16)}


def test_judge_again_rescans_a_record_from_before_the_drops(tmp_path):
    """A row exempted before the kill's drop was an event (its ``exempt`` names 'secrets') is scanned again: its
    record counts are restored first, so nothing is taken out twice."""
    (tmp_path / 'replays').mkdir()
    (tmp_path / 'replays' / 'drop.tfreplay').write_bytes((FIXTURES / 'ox05E-kill-drop.tfreplay').read_bytes())
    _, codes = _visit('ox05E-kill-drop')
    decisions, waits, reversals = tc.decode(bytes(codes).hex())
    assert (waits, reversals) == (15, 4)
    row = {'level': 0, 'room': 0x05, 'decisions': decisions, 'waits': 15, 'reversals': 0,
           'replay': 'replays/drop.tfreplay', 'exempt': {'decisions': decisions, 'waits': 0, 'reversals': 4,
                                                         'secrets': [{'kind': 'bomb-wall'}]}}
    assert tc.rescan_stalls([row], tmp_path, procs=1) == (1, 0)
    assert (row['waits'], row['reversals'], row['exempt']['waits'], row['exempt']['reversals']) == (0, 0, 15, 4)
    assert tc.rescan_stalls([row], tmp_path, procs=1) == (0, 0)
