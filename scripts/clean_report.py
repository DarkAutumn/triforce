"""The report of a run of games stopped at their first cheated item (``clean_games.py report``): ``write`` makes
``OUT/report/`` from the run's slim records (``clean_games.slim``): ``report.md``, ``win-times.svg``, ``ends.svg``,
``runs.csv`` (a line a game) and ``rooms.csv`` (a line a room and route step)."""
import csv
import math
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import full_runs

from triforce import _native
from triforce.board import NES_FPS, clock
from triforce.run_stats import board_tag, quantile

# How a run ended, in the report's groups, with their colours (never red against green: the owner is colourblind).
GROUPS = {'clean win': '#3d8bff', 'cheated': '#9aa3b5', 'died': '#ff4d5e', 'stuck': '#a95cf0',
          'left the route': '#f2c14e', 'other': '#5b6475', 'error': '#111111'}
STUCK = ('room-limit', 'no-room-progress', 'room-step-cap', 'stalled', 'bounce-limit', 'wrong-exit-limit',
         'retreat-limit', 'run-step-cap')
LEFT = ('off-route', 'dock-warp-missed')
WIN_BIN = 15                                    # seconds a bar of the win times
UNDER = ('31:00', '30:30', '30:00')
QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
TOP_ROOMS = 40                                  # rooms a table of the report shows; rooms.csv has them all


def group(end: str) -> str:
    """The report's group of a slim record's ``end``."""
    if end in STUCK:
        return 'stuck'
    if end in LEFT:
        return 'left the route'
    return {'win': 'clean win', 'cheat': 'cheated', 'death': 'died', 'error': 'error'}.get(end, 'other')


def tag(room: str) -> str:
    """A room in the owner's notation: 3x4d, ox55, ox77 cave."""
    return board_tag(room) + (' cave' if room.endswith(':cave') else '')


def percent(n: int, total: int) -> str:
    """``n`` of ``total`` in per cent with its binomial standard error, to two places."""
    p, se = full_runs.rate(n, total)
    return '–' if p is None else f'{100 * p:.2f} ± {100 * se:.2f}'


def named(room: str, names: dict) -> str:
    return tag(room) + (f" ({names[room]})" if names.get(room) else '')


def room_names() -> dict:
    """{room key: its name} of the rooms that have one (game.yaml)."""
    return {f"{level}:0x{room:02x}" + (':cave' if cave else ''): found['name']
            for (level, room, cave), found in _native.game_rooms().items() if found.get('name')}


# ----------------------------------------------------------------------------------------------------- the counts

def longest_stay(record: dict) -> tuple:
    """(actions, room, step) of the visit a game took the most actions in."""
    return max(((visit[3], visit[1], visit[0]) for visit in record['visits']), key=lambda stay: stay[0],
               default=(0, None, None))


def bombs(record: dict) -> tuple:
    """(drops taken, bombs gained, bombs of his own laid) in a game. Gained: what the bags and the bombs laid say, a
    drop of 4 into a bag of 6 being 2. A cut visit whose bag is not known (``clean_games.cut``) is left out."""
    drops = gained = laid = 0
    for visit in record['visits']:
        bag_in, bag_out, picked, used, cheated = visit[7:12]
        if used is None:
            continue
        own = used - cheated if record.get('item') == 'bombs' or not cheated else used
        drops, laid = drops + picked, laid + own
        gained += bag_out - bag_in + own
    return drops, gained, laid


def taken(record: dict, triforces: dict) -> set:
    """The dungeons a game took the triforce of (``triforces``: route step -> level); a win Dungeon 9 too."""
    found = {triforces[visit[0]] for visit in record['visits'] if visit[0] in triforces and visit[2] == 'exit-correct'}
    return found | {9} if record['end'] == 'win' else found


def by_place(records: list) -> dict:
    """{(step, room): {'visits', 'games', 'ends': Counter of ends there, 'items': Counter of first cheats there}}."""
    places = defaultdict(lambda: {'visits': 0, 'games': 0, 'ends': Counter(), 'items': Counter(), 'cheats': []})
    for record in records:
        for place, visits in Counter((visit[0], visit[1]) for visit in record['visits']).items():
            places[place]['visits'] += visits
            places[place]['games'] += 1
        if record['end'] != 'win' and record['room'] is not None:
            place = places[record['step'], record['room']]
            place['ends'][record['end']] += 1
            if record['end'] == 'cheat':
                place['items'][record['item']] += 1
                place['cheats'].append(record)
    return places


# ----------------------------------------------------------------------------------------------------- the charts

def bars(title: str, x_label: str, edges: range, name_of, series: dict, every: int) -> str:
    """An SVG of stacked bars, one an edge (``name_of(edge)``; those ``every`` divides are written), ``series``
    {name: (colour, [a height a bar])}."""
    width, height, left, top, bottom = 1200, 440, 60, 50, 60
    totals = [sum(heights) for heights in zip(*(heights for _, heights in series.values()))]
    peak = max([*totals, 1])
    unit = 10 ** math.floor(math.log10(peak))
    unit = next(unit * factor for factor in (0.1, 0.2, 0.5, 1, 2) if peak <= 10 * unit * factor)
    unit = max(1, math.ceil(unit))
    ceiling = unit * math.ceil(peak / unit)
    step = (width - left - 20) / len(edges)

    def y(value):
        return height - bottom - (height - top - bottom) * value / ceiling
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" '
           f'font-size="13"><rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{left}" y="24" font-size="17">{escape(title)}</text>']
    for value in range(0, ceiling + 1, unit):
        out.append(f'<line x1="{left}" x2="{width - 20}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="#dddddd"/>'
                   f'<text x="{left - 6}" y="{y(value) + 4:.1f}" text-anchor="end">{value}</text>')
    for index, edge in enumerate(edges):
        x, base = left + index * step, 0
        for name, (colour, heights) in series.items():
            if heights[index]:
                out.append(f'<rect x="{x + step * 0.05:.2f}" y="{y(base + heights[index]):.2f}" '
                           f'width="{step * 0.9:.2f}" height="{y(base) - y(base + heights[index]):.2f}" '
                           f'fill="{colour}"><title>{escape(f"{name_of(edge)}: {name} {heights[index]}")}</title></rect>')
                base += heights[index]
        if edge % every == 0:
            out.append(f'<text x="{x:.1f}" y="{height - bottom + 18}" text-anchor="middle">{escape(name_of(edge))}</text>')
    out.append(f'<text x="{width / 2}" y="{height - 14}" text-anchor="middle">{escape(x_label)}</text>')
    if len(series) > 1:
        x = left + 420
        for name, (colour, _) in series.items():
            out.append(f'<rect x="{x}" y="12" width="13" height="13" fill="{colour}"/>'
                       f'<text x="{x + 18}" y="23">{escape(name)}</text>')
            x += 40 + 8 * len(name)
    return '\n'.join([*out, '</svg>', ''])


def win_chart(wins: list) -> str:
    """The clean wins' board times, ``WIN_BIN`` seconds a bar."""
    counts = Counter(int(record['seconds'] // WIN_BIN) for record in wins)
    edges = range(min(counts), max(counts) + 1)
    return bars(f"Clean wins by board time ({len(wins)} games, {WIN_BIN} s a bar)", 'board time (minutes:seconds)',
                edges, lambda edge: f'{edge * WIN_BIN // 60}:{edge * WIN_BIN % 60:02d}',
                {'clean win': (GROUPS['clean win'], [counts[edge] for edge in edges])}, 60 // WIN_BIN)


def end_chart(records: list) -> str:
    """When the games ended, by how, a minute a bar."""
    minutes = [int(record['frames'] / NES_FPS // 60) for record in records]
    counts = Counter((minute, group(record['end'])) for minute, record in zip(minutes, records))
    edges = range(0, max(minutes) + 1)
    present = [name for name in GROUPS if any(counts[edge, name] for edge in edges)]
    return bars(f"When and how the games ended ({len(records)} games)", 'minutes of play', edges, str,
                {name: (GROUPS[name], [counts[edge, name] for edge in edges]) for name in present}, 2)


# ----------------------------------------------------------------------------------------------------- the tables

def ends_section(records: list) -> list:
    frames = defaultdict(lambda: defaultdict(list))         # group -> kind of end in it -> the frames at the end
    for record in records:
        kind = f"first cheat: {record['item']}" if record['end'] == 'cheat' else record['end']
        frames[group(record['end'])][kind].append(record['frames'])

    def row(label, ends):
        return [label, len(ends), percent(len(ends), len(records)), clock(quantile(sorted(ends), 0.5) / NES_FPS)[:-4]]
    rows = []
    for name in (name for name in GROUPS if name in frames):
        rows.append(row(f'**{name}**', [end for ends in frames[name].values() for end in ends]))
        if name not in ('clean win', 'died', 'error'):
            rows += [row(f'– {kind}', ends) for kind, ends in sorted(frames[name].items(), key=lambda k: -len(k[1]))]
    return ['## How the games ended', '',
            *full_runs.table(['end', 'games', '% of all games', 'median time at the end'], rows), '',
            '![When and how the games ended](ends.svg)', '']


def times_section(wins: list, total: int) -> list:
    lines = ['## Win times', '']
    if not wins:
        return [*lines, 'No clean win.', '']
    seconds = sorted(record['seconds'] for record in wins)
    rows = [['best', clock(seconds[0])], *([f'{100 * q:g}%', clock(quantile(seconds, q))] for q in QUANTILES),
            ['worst', clock(seconds[-1])]]
    under = [[limit, sum(s < 60 * int(limit[:2]) + int(limit[3:]) for s in seconds)] for limit in UNDER]
    best = sorted(wins, key=lambda record: record['seconds'])[:20]
    return [*lines, f"{len(wins)} clean wins, on the speedrun board's clock (from the first frame Link can be "
            'controlled to the touch of Zelda, at 60.0988 frames a second).', '',
            '![Clean wins by board time](win-times.svg)', '',
            *full_runs.table(['share of the wins at or under', 'time'], rows), '',
            *full_runs.table(['under', 'games', '% of the clean wins', '% of all games'],
                             [[limit, n, percent(n, len(wins)), percent(n, total)] for limit, n in under]), '',
            '### The best twenty', '',
            *full_runs.table(['', 'time', 'seed', 'file'],
                             [[i + 1, clock(r['seconds']), r['seed'], f"`{r['file']}`"] for i, r in enumerate(best)]),
            '']


def place_rows(places: dict, kinds, names: dict, detail=None) -> list:
    """Rows of the places where ends of ``kinds`` came, most first: room, step, the count, the visits, per visit and
    ``detail(place)``'s cells."""
    counted = [(sum(place['ends'][kind] for kind in kinds), key, place) for key, place in places.items()]
    counted = sorted(((n, key, place) for n, key, place in counted if n),
                     key=lambda item: (-item[0], item[1][0] is None, item[1][0], item[1][1]))
    return [[named(room, names), '–' if step is None else step, n, place['visits'], percent(n, place['visits']),
             *(detail(place) if detail else ())] for n, (step, room), place in counted]


def place_table(columns: list, rows: list) -> list:
    """The table of ``place_rows``' rows, the first ``TOP_ROOMS`` of them; nothing for no rows."""
    if not rows:
        return ['None.', '']
    more = [f'The {TOP_ROOMS} with the most of {len(rows)} places; `rooms.csv` has the rest.', '']
    return [*full_runs.table(['room', 'route step', *columns], rows[:TOP_ROOMS]), '',
            *(more if len(rows) > TOP_ROOMS else [])]


def rooms_section(places: dict, names: dict) -> list:
    deaths = place_rows(places, ['death'], names)
    left = place_rows(places, [*STUCK, *LEFT, 'other'], names, lambda place: [', '.join(
        f'{kind} {n}' for kind, n in place['ends'].most_common() if kind not in ('death', 'cheat'))])

    def cheat_cells(place):
        mean = [sum(values) / len(place['cheats']) for values in zip(*(bombs(r) for r in place['cheats']))]
        return [', '.join(f'{item} {n}' for item, n in place['items'].most_common()), *(f'{m:.1f}' for m in mean)]
    cheats = place_rows(places, ['cheat'], names, cheat_cells)
    return ['## Where the games ended', '',
            'A game stops at its first cheat, so few games reach the later rooms and the counts there are small because '
            'the visits are: **compare rooms by the ends per visit, not by the counts.** The games that do reach a '
            'late room are those whose bombs lasted, so its rate is that of such games.', '',
            '### Deaths', '', *place_table(['deaths', 'visits', '% of visits'], deaths),
            '### Stuck, or left the route by a wrong exit', '',
            *place_table(['games', 'visits', '% of visits', 'how'], left),
            '### First cheats', '',
            'By then, a mean over the games that cheated there: the bomb drops Link had taken, the bombs they gave him '
            '(a full bag takes fewer than 4) and the bombs of his own he had laid.', '',
            *place_table(['games', 'visits', '% of visits', 'item', 'drops taken', 'bombs gained', 'bombs laid'], cheats)]


def dungeons_section(records: list, triforces: dict) -> list:
    order = [*dict.fromkeys(level for _, level in sorted(triforces.items())), 9]
    took = [taken(record, triforces) for record in records]
    rows, before = [], len(records)
    ended = Counter()
    for record, levels in zip(records, took):
        if record['end'] != 'win':
            ended[next((level for level in order if level not in levels), 9), group(record['end'])] += 1
    for level in order:
        clean = sum(level in levels for levels in took)
        rows.append([f'Dungeon {level}' + (' and the end' if level == 9 else ''), clean, percent(clean, len(records)),
                     percent(clean, before), *(ended[level, name] for name in ('cheated', 'died', 'stuck',
                                                                               'left the route'))])
        before = clean
    return ['## Still clean after each dungeon', '',
            'Games still going with nothing cheated once they had its triforce, and what ended the others on the way '
            'there from the dungeon before.', '',
            *full_runs.table(['after', 'games', '% of all games', '% of those clean at the dungeon before', 'cheated',
                              'died', 'stuck', 'left the route'], rows), '']


def stays_section(wins: list, places: dict, names: dict, limit: int) -> list:
    lines = ['## Longest stay in a room', '',
             f'Actions in one visit to one room; a game is stopped, stuck, at {limit}.', '']
    if wins:
        stays = sorted(((*longest_stay(record), record) for record in wins), key=lambda stay: -stay[0])
        actions = sorted(stay[0] for stay in stays)
        lines += [f"The longest stay of each clean win: median {quantile(actions, 0.5)}, 90% {quantile(actions, 0.9)}, "
                  f"99% {quantile(actions, 0.99)} actions. The ten longest:", '',
                  *full_runs.table(['actions', 'room', 'route step', 'seed', 'time'],
                                   [[n, named(room, names), '–' if step is None else step, record['seed'],
                                     clock(record['seconds'])] for n, room, step, record in stays[:10]]), '']
    rows = place_rows(places, ['room-limit'], names)
    return [*lines, f"Games stopped at {limit} actions in a room: {sum(row[2] for row in rows)}.", '',
            *place_table(['games', 'visits', '% of visits'], rows)]


# ----------------------------------------------------------------------------------------------------- the files

def write_runs(path: Path, records: list, triforces: dict):
    with open(path, 'w', newline='', encoding='utf-8') as file:
        out = csv.writer(file)
        out.writerow(['seed', 'group', 'end', 'item', 'room', 'step', 'frames', 'seconds', 'board_seconds', 'actions',
                      'visits', 'triforces', 'longest_stay', 'longest_stay_room', 'drops_taken', 'bombs_gained',
                      'bombs_laid', 'file', 'reason'])
        for r in records:
            stay, room, _ = longest_stay(r)
            out.writerow([r['seed'], group(r['end']), r['end'], r.get('item', ''), r['room'], r['step'], r['frames'],
                          f"{r['frames'] / NES_FPS:.3f}", r.get('seconds', ''), r['steps'], len(r['visits']),
                          len(taken(r, triforces)), stay, room, *bombs(r), r.get('file', ''), r['reason']])


def write_rooms(path: Path, places: dict):
    kinds = [kind for kind in ('death', 'cheat', *STUCK, *LEFT, 'other', 'error')
             if any(place['ends'][kind] for place in places.values())]
    with open(path, 'w', newline='', encoding='utf-8') as file:
        out = csv.writer(file)
        out.writerow(['step', 'room', 'games', 'visits', *kinds])
        for (step, room), place in sorted(places.items(), key=lambda item: (item[0][0] is None, item[0])):
            out.writerow([step, room, place['games'], place['visits'], *(place['ends'][kind] for kind in kinds)])


def markdown(records: list, spec: dict) -> str:
    """``report.md`` of a run's records."""
    triforces = full_runs.route_facts(_native.route_steps(spec['route']))['triforces']
    names, places = room_names(), by_place(records)
    wins = [record for record in records if record['end'] == 'win']
    limit = spec['limits']['max_room_steps']
    frames = sum(record['frames'] for record in records)
    head = [f"# {len(records)} whole games of {spec['team']}, each stopped at its first cheat", '',
            f"From console power on, seeds {records[0]['seed']} to {records[-1]['seed']}. A game ends at Zelda, at a "
            f"death, at the first bomb, key or rupee the harness gives that Link uses, stuck ({limit} actions in one "
            f"room, or going back and forth), or on a wrong exit off the route. {frames / NES_FPS / 3600:,.0f} hours of "
            'play. "±" is the standard error.', '']
    if len(records) < spec['runs']:
        head += [f"**Not finished: {len(records)} of {spec['runs']} games.** The short games of a chunk end first, so "
                 'an unfinished run shows too few wins.', '']
    return '\n'.join([*head, *ends_section(records), *times_section(wins, len(records)),
                      *dungeons_section(records, triforces), *rooms_section(places, names),
                      *stays_section(wins, places, names, limit),
                      '`runs.csv` has a line a game, `rooms.csv` a line a room and route step.', ''])


def write(out: Path, records: list, spec: dict) -> Path:
    """Writes ``OUT/report/``; the report's path."""
    if not records:
        raise SystemExit(f"clean_report: no games in {out}")
    folder = out / 'report'
    folder.mkdir(parents=True, exist_ok=True)
    triforces = full_runs.route_facts(_native.route_steps(spec['route']))['triforces']
    (folder / 'report.md').write_text(markdown(records, spec), encoding='utf-8')
    (folder / 'ends.svg').write_text(end_chart(records), encoding='utf-8')
    wins = [record for record in records if record['end'] == 'win']
    if wins:
        (folder / 'win-times.svg').write_text(win_chart(wins), encoding='utf-8')
    write_runs(folder / 'runs.csv', records, triforces)
    write_rooms(folder / 'rooms.csv', by_place(records))
    return folder / 'report.md'
