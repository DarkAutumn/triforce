"""Bomb-wall rooms that are also fights (2.0.3.0, docs/experiments/wall-fights.md; ``triforce.wall_fights``): the
finder names the owner's four rooms and tells the near misses apart; the switch and the reward term are off as
shipped; the chain records' table and the frame-by-frame reader measure a visit's bombs."""

import json
from pathlib import Path

from triforce import _native, wall_fights
from triforce.wall_fights import BLAST, CLOUDS, FUSE, Bomb, BombWatch

from .conftest import REPO_STATES_DIR, require_rom

ROOT = Path(__file__).resolve().parents[1]
TAKE = 'replays/owner/darknut/blue_darknut-bombs_with_melee.tfreplay'


def keyed(rows):
    return [(r['level'], r['room'], r['entry'], r['exit'], r['way']) for r in rows]


def test_the_finder_names_the_owners_four_rooms():
    """`~/zelda/2.0.3.0-takes.md` (Dec 3): on `d3first` four steps open a bomb wall and fight the room on the same
    visit: 3x5b's last pass, 1x53, 9x56, and 9x20 on the plain way.  1x53 (decisions 2026-12-05 "Stage 1's open
    choices") and 9x56 (2.0.4.0, the owner, Dec 8) are listed in the switch."""
    fights = wall_fights.fight_steps()
    assert keyed(fights) == [(3, 0x5b, 'W', 'E', None), (1, 0x53, 'S', 'N', None), (9, 0x56, 'S', 'W', None),
                             (9, 0x20, 'cave', 'N', 'plain')]
    assert [(r['monsters'], r['kills'], r['why']) for r in fights] == [
        (3, 3, "the room's bombs"), (5, 5, "the room's key"), (4, 4, "the room's key"), (5, 5, 'treasure: clear')]
    assert keyed(r for r in wall_fights.wall_steps() if r['listed']) == [(1, 0x53, 'S', 'N', None),
                                                                          (9, 0x56, 'S', 'W', None)]
    text = wall_fights.format_rooms(wall_fights.wall_steps())
    assert [line.split()[1] for line in text.splitlines()[1:]] == ['3x5b', '1x53', '9x56', '9x20']


def test_the_finder_tells_the_near_misses_apart():
    """The sheet's "not on the list": 9x10 out S leaves by the wall 9x20's bomb opened from the other side (and 9x07
    out S by 9x17's, while the ring stretch is on the route); 9x06's one "monster" is the old man and 4x11 is the
    rupee room; 8x6e's Manhandla is crossed, as 9x20 is on the clips way."""
    rows = wall_fights.wall_steps()
    by_index = {r['index']: r for r in rows}

    def kinds(level, room, entry, exit_):
        return [r for r in rows if (r['level'], r['room'], r['entry'], r['exit']) == (level, room, entry, exit_)]

    after_cellar = kinds(9, 0x10, 'cave', 'S')
    assert after_cellar and all(r['kind'] == 'open' for r in after_cellar)
    assert all((by_index[r['opened_by']]['level'], by_index[r['opened_by']]['room']) == (9, 0x20) for r in after_cellar)
    ring = kinds(9, 0x07, 'cave', 'S')
    assert all(r['kind'] == 'open' and by_index[r['opened_by']]['room'] == 0x17 for r in ring)
    assert [r['kind'] for r in kinds(9, 0x06, 'S', 'W')] == ['empty']
    assert [r['kind'] for r in kinds(4, 0x11, 'S', 'N')] == ['empty']
    assert [r['kind'] for r in kinds(8, 0x6e, 'S', 'N')] == ['crossing']
    assert [(r['way'], r['kind']) for r in kinds(9, 0x20, 'cave', 'N')] == [('clips', 'crossing'), ('plain', 'fight')]
    assert all(r['kind'] != 'fight' for r in rows if r['exit'] == 'cave'), "no rock wall is a fight"
    assert "the wall is open" in wall_fights.describe(after_cellar[0], rows)
    assert wall_fights.parse_room('1x53') == wall_fights.parse_room('1:0x53') == (1, 0x53)


def test_the_tasks_ship_with_the_wall_bombs_reward_off():
    """`reward.wall_bomb_kill` is 0 in every d3first task and absent from its JSON (the pinned task hashes), and the
    term is a name the metrics know."""
    for family in ('stalfos-keese-gel', 'like-like', 'darknut', 'wizzrobe', 'boss-manhandla'):
        reward = _native.SpecialistConfig.load(f'specialists/d3first/{family}.yaml').to_dict()['reward']
        assert 'wall_bomb_kill' not in reward, family
    assert 'reward-wall-bomb-kill' in _native.REWARD_TERMS


def test_off_no_bomb_is_offered_at_the_door_of_a_fight():
    """As shipped the four rooms are fights from the door: BOMB is masked on the first decision, whatever the bag
    (the walked states' own bombs: 1x53 none, the others 4 to 6), and no reset pays the wall bomb's term."""
    require_rom()
    bomb = list(_native.ACTION_KINDS).index('BOMB')
    for family, state in (('stalfos-keese-gel', 'd3first_1_53s_0'), ('like-like', 'd3first_9_56s_0'),
                          ('darknut', 'd3first_3_5bw_0')):
        config = _native.SpecialistConfig.load(f'specialists/d3first/{family}.yaml')
        env = _native.Env(config, explicit_starts=True, strict_actions=False, seed=0, states_dir=str(REPO_STATES_DIR))
        for seed in (1, 2, 3):
            env.reset(seed=seed, options={'start_state': state})
            if bytes(env.state.ram)[0x50] == 9:         # the 10th kill's bomb is its own rule
                continue
            assert not env.mask[bomb], (state, seed)
            _, _, _, _, info = env.step('WAIT N 4')
            assert 'reward-wall-bomb-kill' not in info['rewards']
        env.close()


def frames_of_one_visit():
    """A synthetic visit: a bomb at the N wall's hotspot (120, 93) on frame 10 (fuse 48 frames, blast 24, clouds 12:
    asm:Bomb_StateTimes), three monsters: slot 1 inside the blast from its start, dying on its second frame; slot 2
    across the room; slot 3 walking into it and losing 4 of 10 health; a second bomb in the open on frame 70; an E
    shutter opening on frame 85 (no bomb near it) and the N wall on frame 90; Link losing half a heart on frame 30."""
    out = []
    for t in range(150):
        first = FUSE if 10 <= t < 58 else BLAST if 58 <= t < 82 else CLOUDS if 82 <= t < 94 else 0
        second = FUSE if 70 <= t < 118 else BLAST if 118 <= t < 142 else CLOUDS if 142 <= t else 0
        bombs = {0x10: (first, 120, 93) if first else (0, 0, 0), 0x11: (second, 60, 150) if second else (0, 0, 0)}
        monsters = [
            {'index': 1, 'x': 130, 'y': 100, 'health': 2 if t < 59 else 0, 'dying': t >= 59},
            {'index': 2, 'x': 200, 'y': 150, 'health': 2, 'dying': False},
            {'index': 3, 'x': 160 if t < 62 else 140, 'y': 93, 'health': 10 if t < 64 else 6, 'dying': False},
        ]
        doors = (1 if t >= 85 else 0) | (8 if t >= 90 else 0)
        out.append((t, bombs, monsters, doors, 3.0 if t < 30 else 2.5))
    return out


def test_the_bomb_watch_reads_a_visits_bombs():
    watch = BombWatch()
    for frame in frames_of_one_visit():
        watch.frame(*frame)
    assert watch.bombs == [Bomb(10, 120, 93, 'N', 3, caught=[1, 3], hurt=[1, 3], killed=[1]),
                           Bomb(70, 60, 150, None, 2)]
    assert (watch.wall, watch.wall_open) == ('N', 90), "the wall its bomb reached, 80 frames after the bomb"
    assert watch.wall_open - watch.bombs[0].frame == wall_fights.FUSE_TO_OPEN
    assert (watch.hearts_lost, watch.alive_in, watch.alive_out) == (0.5, 3, 2)
    # The hotspots are the game's (asm:Bomb_WallHotspotsX), each under $18 pixels on both axes.
    assert [wall_fights.wall_in_reach(x, y) for x, y in ((0x78, 0x5D), (0x78, 0x5D + 23), (0x78, 0x5D + 24),
                                                          (0xD0, 0x8D), (0x20, 0x8D), (0x78, 0xBD), (0x78, 0x8D))] \
        == ['N', 'N', None, 'E', 'W', 'S', None]


def test_the_reader_measures_a_take_frame_by_frame():
    """The owner's Darknut lesson (5x05, six Blue Darknuts of two bombs each, asm:Obj_TypeHpPairs): six bombs, each
    with the monsters its blast hurt and killed, read from the take's RAM alone."""
    require_rom()
    passes = wall_fights.read_passes((ROOT / TAKE).read_bytes(), TAKE, rooms={(5, 0x05)})
    assert len(passes) == 1
    p = passes[0]
    assert (p.room, p.entry, p.alive_in, p.alive_out, p.hearts_lost) == ('5x05', 'E', 6, 0, 2.0)
    assert [(b.frame, b.wall, b.alive, b.hurt, b.killed) for b in p.bombs] == [
        (286, 'N', 6, [5, 6], []), (480, None, 6, [6, 4], [6]), (968, None, 5, [3, 4], [4]),
        (1171, 'W', 4, [], []), (1415, None, 4, [5, 3], [5, 3]), (2181, 'N', 2, [1, 2], [2])]
    assert all(later.frame - earlier.frame > 48 for earlier, later in zip(p.bombs, p.bombs[1:])), "one fuse at a time"
    assert p.wall is None and p.wall_bomb() is None and p.summary()['wall_bomb_frame'] is None


def test_the_records_table_counts_a_fight_rooms_visits(tmp_path):
    """One row a fight room from chain records: the visits on the step, the ones out by the right door, the median
    frames of those, hearts lost (healed hearts counted back), bombs, and the wall bomb's columns from the records
    that hold them (a record made before 2.0.3.0 has none)."""
    step = next(r for r in wall_fights.fight_steps() if (r['level'], r['room']) == (1, 0x53))

    def visit(**values):
        return {'level': 1, 'room': '0x53', 'step': step['index'], 'clips_allowed': True, 'outcome': 'exit-correct',
                'frames': 800, 'health_in': 5.0, 'health_out': 5.0, 'hearts_healed': 0.0, 'hits': 0, 'bombs_in': 0,
                'bombs_used': 1, 'cheated_bombs': 1, 'bomb_hits': 0, 'goal_alive_out': 0, **values}

    wall = {'wall_bomb_laid': 1, 'wall_bomb_laid_frame': 70, 'wall_bomb_laid_alive': 5, 'wall_bomb_hits': 2,
            'wall_bomb_kills': 2, 'wall_bomb_opened': 1, 'wall_bomb_open_frame': 152}
    runs = [
        {'rooms': [visit(), {**visit(), 'step': step['index'] + 1}, {**visit(), 'room': '0x63'}]},
        {'rooms': [visit(frames=400, health_out=4.0, hearts_healed=1.0, hits=2, bomb_hits=2, bombs_in=3,
                         cheated_bombs=0, **wall)]},
        {'rooms': [visit(outcome='death', frames=90, health_out=0.0, hits=3, **dict.fromkeys(wall, 0))]},
    ]
    path = tmp_path / 'runs.jsonl'
    path.write_text(''.join(json.dumps(run) + '\n' for run in runs))
    rows = {r['room']: r for r in wall_fights.record_rows([path])}
    row = rows['1x53 S -> N']
    assert (row['visits'], row['out'], row['deaths'], row['frames']) == (3, 2, 1, 600)
    assert row['hearts_lost'] == (0.0 + 2.0 + 5.0) / 3 and row['hurt'] == 2 / 3
    assert (row['bombs'], row['bomb_hit'], row['empty_bag']) == (1, 1 / 3, 2 / 3)
    assert (row['wall_records'], row['wall_laid'], row['wall_laid_frame'], row['wall_hit']) == (2, 0.5, 70, 0.5)
    assert (row['wall_kills'], row['wall_open_frame'], row['wall_laid_alive'], row['wall_goal']) == (1.0, 152, 5, 0.5)
    assert rows['9x56 S -> W']['visits'] == 0 and rows['9x56 S -> W']['frames'] is None
    text = wall_fights.format_records('two arms', list(rows.values()))
    assert text.splitlines()[0] == 'two arms' and '1x53 S -> N' in text and ' - ' in text


def test_the_goal_column_counts_the_wall_bombed_while_monsters_live(tmp_path):
    """The owner's goal (Dec 3, 1x53: "bomb the wall while enemies are alive, bonus if they hit enemies"): the share
    of visits holding the wall's fields whose wall bomb went down with a monster alive; one laid after the fight (as
    today) or none laid does not count, nor does a record made before 2.0.3.0."""
    step = next(r for r in wall_fights.fight_steps() if (r['level'], r['room']) == (1, 0x53))

    def visit(laid=None, alive=0):
        room = {'level': 1, 'room': '0x53', 'step': step['index'], 'clips_allowed': True, 'outcome': 'exit-correct',
                'frames': 800, 'health_in': 5.0, 'health_out': 5.0}
        if laid is not None:
            room.update({'wall_bomb_laid': laid, 'wall_bomb_laid_frame': 70 if laid else 0,
                         'wall_bomb_laid_alive': alive, 'wall_bomb_hits': 0, 'wall_bomb_kills': 0,
                         'wall_bomb_opened': int(laid > 0), 'wall_bomb_open_frame': 150 if laid else 0})
        return room

    runs = [{'rooms': [visit(1, alive=5)]}, {'rooms': [visit(2, alive=1)]}, {'rooms': [visit(1, alive=0)]},
            {'rooms': [visit(0)]}, {'rooms': [visit()]}]
    path = tmp_path / 'runs.jsonl'
    path.write_text(''.join(json.dumps(run) + '\n' for run in runs))
    row = next(r for r in wall_fights.record_rows([path]) if r['room'] == '1x53 S -> N')
    assert (row['visits'], row['wall_records'], row['wall_laid'], row['wall_goal']) == (5, 4, 3 / 4, 2 / 4)
    head, line = wall_fights.format_records('goal', [row]).splitlines()[1:3]
    assert head.split('|')[1].split()[0] == 'live' and line.split('|')[1].split()[0] == '50%'
