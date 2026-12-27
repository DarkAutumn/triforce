"""What a heart is worth at every route step: V(step, hearts), fitted from chain runs, for the reward's heart terms.

    python -m triforce.heart_value CHAIN.jsonl... [--route ROUTE] [--out triforce/heart_value.json] [--measured-on REV]

A fit is a job of the machine's queue (``jobs.require_job``; it reads every chain file given): ``triforce job run
--agent A --task T --subtask S --desc '...' --timeout 20m -- python -m triforce.heart_value ...``; the chain files
read of the total are its progress.

V(k, h) is the chance that a run entering route step k's room with h hearts is alive when it takes the next
triforce (which refills him): 0 at no hearts, non-decreasing in h, flat where nothing downstream can kill him before
the refill.  A specialist whose ``reward.heart_value`` turns a term on prices hearts by it (``env::heart_value``):
the success terminal's health part by V of the step Link leaves into, and every change of hearts in a room by the
change of V at the room's step.

The fit, per way of the route (``clips`` from the visits with the run-time clips switch on, ``plain`` from those
with it off; a step on one way only has no table on the other), backwards from each triforce:

- Each step's visit is a transition of hearts: in at ``health_in``, out at ``health_out`` or dead.  Per half-heart
  arrival bin the empirical transitions are mixed with ``PRIOR_VISITS`` pseudo-visits of a prior that assumes the
  damage a room deals does not depend on the hearts Link brings: a Kaplan-Meier estimate of the damage (half
  hearts, a gain negative) over every visit of the step, a death at h censoring it at "at least h".  Rare
  arrivals (a room usually entered at full health) follow the prior; common ones their own data.
- V(k, h) = the expected V(next step, hearts out) over that transition (V = 1 after a triforce step, and after the
  route's last step: round 29's ending), then made
  non-decreasing in h (weighted pool-adjacent-violators).

Refit after every round that changes the team or the route (the env refuses a table whose steps no longer match the
route, but only for families that turn a term on).  Chains measured from a segment start enter its first room at
the start state's hearts only: give the fit the full route's runs as well as the segment runs.  Fit on the longest
route: a table prices its own route and every route whose steps are its first ones (``HeartValues::prices``; round
27: fitted on the scouting route ``d6`` from round 24's chains and Dungeon 6's, it priced ``d2first`` as well, whose
rows it reproduced, since V at a step depends only on the steps up to the next triforce; at 1.7.0.0 ``d6`` merged
into ``d2first`` and the table refit on it from both lines' sources is the two tables' rows, identical; round 28: on
``d8``, from those, Dungeon 7's and Dungeon 8's chains, pricing ``d2first`` and ``d8``; round 29: on ``d9``, from
those and the Dungeon 9 team's chains, rows 0-296 unchanged, pricing all three; its third round refitted level 9
from the second team's ``post-d8`` and ``d9`` chains, which give the leg's steps their first visits; at 1.9.0.0
``d8`` and ``d9`` merged into ``d2first``, the table names ``d2first``, and the refit on it from the same 30 sources is
byte-identical).

Chains measured on an older form of the route (``--measured-on REV``: the git revision whose routes.yaml numbered
their steps) are read onto the route as it stands: the two step lists are aligned on (room, entry, exit, way), and a
visit of an old step that has no counterpart is left out (round 31, phase IX: Dungeon 1's key rooms and 9:0x65 left
the route, its new steps have no visits yet; a step whose rules changed but not its room and sides, 6:0x29 now taking
its key, keeps the visits of its old play until the new team's chains refit it).  A row whose step and every step
after it up to the next triforce have their old counterparts in the same order comes out as before.

    python -m triforce.heart_value --realign REV [--route ROUTE] [--out FILE]

A route change that no chain has played yet and no fit may run for (2.0.3.0: the red ring's stretch and 0x47's heart
left ``d3first`` while the queue was closed to it) is carried by ``--realign``: no chain is read and no job is needed
(the table and two step lists, a second).  The table's rows, fitted for the route as ``REV`` numbered it, are filed
under the same steps of the route as it stands (``step_map``); a step with no counterpart borrows the row of the old
step into the same room from the same side (0x38 from W, 9:0x16 from W: its other exit's).  Exact up to the last
triforce before the first change (those rows a refit reproduces); from there to the next triforce (``pending_refit``:
``from_step``) every row is the old route's value of its room, a stand-in that keeps the table loading: refit from
the new route's chains before a family that prices hearts trains there (``docs/training-preflight.md`` P2;
``triforce.inputs.check_pending_refit`` refuses such a training until then, the native loader ignoring the marker).

    python -m triforce.heart_value --flat --why TEXT [--route ROUTE] [--out FILE]

A route no network of its own has played yet has no games to fit (the 100% route, Dec 26: another network's survival
would misprice its rooms). ``--flat`` writes a table on which every heart is worth the same at every step: V rises on a
straight line, ``FLAT_HEART`` a heart, so at ``potential`` 20 a heart lost costs 1.0, one gained pays 1.0, and the hearts he
leaves with count in the exit's share; V at no hearts is ``FLAT_LAST`` lower still, so the killing blow costs the cap, as a
fitted table's does. (Until Dec 27 V was 1 at any hearts above none: a heal and the hearts carried out paid nothing.)

    python -m triforce.heart_value --unfit-from STEP --why TEXT [--route ROUTE] [--out FILE]

Rows no chain of the route as it stands can fit yet are taken out instead (``--unfit-from``; no chain, no job): every
row from ``STEP`` on keeps its step, room and sides and loses its curves (``clips`` and ``plain`` null, as a plain-way
step on a table fitted on clips alone), and the table says so (``unfitted: {from_step, why}``; ``pending_refit`` is
dropped).  A step without a curve prices no heart (``env::heart_value``: no in-room term, the exit's health part
Link's hearts over his containers, as a family without ``reward.heart_value``), so a training there is not refused.
2.0.3.0 (Stage78): ``d3first`` from 229, Dungeon 9 without the red ring, which no chain had played; the realigned rows
were fitted from 2.0.0.0's team's chains, with 15 containers and, from 9:0x06 on, the ring's quarter damage (from
9:0x4f's cave on V was 0.89 or more at 6 hearts of 15).  2.0.3.0 (D9x86) filled them with ``--from-step 229``.

    python -m triforce.heart_value CHAIN.jsonl... --from-step STEP [--route ROUTE] [--out FILE]

A fit of the rows from ``STEP`` on alone (``--from-step``, a job like any fit): the table at ``--out`` keeps its rows
before ``STEP`` and takes the chains' fit from ``STEP`` on.  ``STEP`` must follow a triforce (or be 0): V at a step
depends only on the steps up to the next triforce, so the rows from there are fitted from the chains' visits of
those steps alone, and the rows before are untouched (fitted from older chains, perhaps of an older route).  The table
lists the fit under ``refits`` (``{from_step, sources}``, each source its file with the code, game data, start state
and seeds its ``.meta.json`` gives; a later fit from the same step or before replaces it), drops the ``borrowed``
marks of the realigned rows it fits and its ``unfitted`` or ``pending_refit`` marker when the fit covers it, and
refuses chains that leave a step on both ways without a curve (none of them played it).  2.0.3.0 (D9x86):
``d3first`` from 229, Dungeon 9 without the red ring, from ``gen3-teachers``' chains (the whole route, Dungeon 9 from
its entrance and from Dungeon 8's triforce, 300 runs each, clips on).
"""

import argparse
import collections
import difflib
import json
import os
import subprocess
from typing import Dict, Iterable, List, Optional, Tuple

from . import jobs
from .events import write_json_atomic

TABLE_PATH = os.path.join(os.path.dirname(__file__), 'heart_value.json')
# Pseudo-visits of the damage prior mixed into every arrival bin.
PRIOR_VISITS = 20.0
WAYS = ('clips', 'plain')


def table_path(namespace: Optional[str]) -> str:
    """The table of a route of start-state namespace ``namespace`` (None: bare names), as ``chain_hp.table_path``."""
    return TABLE_PATH if namespace is None else f'{os.path.splitext(TABLE_PATH)[0]}.{namespace}.json'


def room_key(step: dict) -> str:
    """'1:0x44', '0:0x77:cave' (``env::config::room_key``)."""
    return f"{step['level']}:0x{step['room']:02x}" + (':cave' if step['in_cave'] else '')


def _identity(step: dict) -> Tuple[str, str, str, Optional[str]]:
    """What aligns a step of an older route with one of the route as it stands."""
    return room_key(step), step['entry'], step['exit'], step['way']


def route_at(revision: str, route: str) -> List[dict]:
    """The steps of ``route`` as triforce/routes.yaml at git ``revision`` numbered them (each with its ``level``,
    ``room``, ``in_cave``, ``entry``, ``exit`` and ``way``; a ``stretch:`` block is its clip way's steps, then its
    plain way's, as ``zelda::game_map`` numbers them; an ``include:`` is its block's elements)."""
    import yaml  # pylint: disable=import-outside-toplevel
    text = subprocess.run(['git', 'show', f'{revision}:triforce/routes.yaml'], check=True, capture_output=True,
                          text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout
    routes = yaml.safe_load(text)

    def elements(items: List[dict]) -> List[dict]:
        steps = []
        for item in items:
            if 'include' in item:
                steps += elements(routes['blocks'][item['include']])
            elif 'stretch' in item:
                steps += [dict(s, way=way) for way in ('clips', 'plain') for s in item[way]]
            else:
                steps.append(dict(item, way=None))
        return steps

    def flat(name: str) -> List[dict]:
        body = routes[name]
        if isinstance(body, list):
            return elements(body)
        return (flat(body['extends']) if 'extends' in body else []) + elements(body['steps'])

    return [{'level': s['level'], 'room': int(str(s['room']), 16), 'in_cave': bool(s.get('in_cave')),
             'entry': s['entry'], 'exit': s['exit'], 'way': s['way']} for s in flat(route)]


def step_map(old: List[dict], new: List[dict]) -> Dict[int, int]:
    """Old step index -> the index of the same step (room, entry, exit, way) on ``new``, by the longest common
    subsequence of the two lists; an old step with no counterpart is left out."""
    matcher = difflib.SequenceMatcher(None, [_identity(s) for s in old], [_identity(s) for s in new], autojunk=False)
    return {a + i: b + i for a, b, size in matcher.get_matching_blocks() for i in range(size)}


def _damage_prior(visits: List[dict]):
    """Kaplan-Meier pmf of the damage a visit takes (half hearts; negative = healed) and the mass beyond the last
    observed survivor; a death at h is censored at "at least 2h"."""
    exact = [int(round(2 * (v['health_in'] - v['health_out']))) for v in visits if v['outcome'] != 'death']
    censored = [max(1, int(round(2 * v['health_in']))) for v in visits if v['outcome'] == 'death']
    if not visits:
        return {0: 1.0}, 0.0
    survive, pmf = 1.0, {}
    for x in sorted(set(exact)):
        at_risk = sum(1 for e in exact if e >= x) + sum(1 for c in censored if c > x)
        if at_risk == 0:
            break
        p = survive * sum(1 for e in exact if e == x) / at_risk
        pmf[x] = p
        survive -= p
    return pmf, max(survive, 0.0)


def _isotonic(values: List[float], weights: List[float]) -> List[float]:
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence."""
    blocks: List[List[float]] = []
    for value, weight in zip(values, weights):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            total = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / total if total > 0 else (v1 + v2) / 2, total, c1 + c2])
    out: List[float] = []
    for value, _, count in blocks:
        out.extend([value] * int(count))
    return out


def _on_way(step: dict, way: str) -> bool:
    return step['way'] is None or step['way'] == way


def fit_way(steps: List[dict], visits: Dict[int, List[dict]], way: str,
             max_hearts_seen: Optional[Dict[int, int]] = None) -> Dict[int, dict]:
    """step index -> {max_hearts, values (V at 0, 0.5, ... max hearts), visits} for the steps on ``way``.  A step
    with no visits on this way takes its max hearts from ``max_hearts_seen`` (either way's visits), else the step
    before's.  The steps up to a triforce none of which has a visit on this way (round 26: a stretch of the route
    no chain has played yet) get no curve at all rather than the prior's "nothing here costs a heart": a family
    that prices hearts by the table then falls back to the plain health terms there (``env::heart_value``)."""
    on_way = [k for k, s in enumerate(steps) if _on_way(s, way)]
    max_hearts: Dict[int, int] = {}
    last = 3
    for k in on_way:
        counts = collections.Counter(v['max_health'] for v in visits.get(k, []))
        if counts:
            last = counts.most_common(1)[0][0]
        elif max_hearts_seen and k in max_hearts_seen:
            last = max_hearts_seen[k]
        max_hearts[k] = last
    table: Dict[int, dict] = {}
    following: Optional[List[float]] = None
    played = False
    for k in reversed(on_way):
        if steps[k]['exit'] == 'triforce' or k == on_way[-1]:
            following = None
            stretch = [j for j in on_way if j <= k]
            previous = next((j for j in reversed(stretch[:-1]) if steps[j]['exit'] == 'triforce'), -1)
            played = any(visits.get(j) for j in stretch if j > previous)
        if not played:
            continue

        def after(half_hearts: int, nxt=following) -> float:
            if nxt is None:
                return 1.0
            return nxt[min(max(half_hearts, 0), len(nxt) - 1)]

        top = 2 * max_hearts[k]
        here = visits.get(k, [])
        pmf, _ = _damage_prior(here)
        bins: Dict[int, List[dict]] = collections.defaultdict(list)
        for v in here:
            bins[min(max(int(round(2 * v['health_in'])), 1), top)].append(v)
        values, weights = [], []
        for i in range(1, top + 1):
            prior = sum(p * after(i - x) for x, p in pmf.items() if x < i)
            seen = bins.get(i, [])
            observed = sum(after(int(round(2 * v['health_out']))) for v in seen if v['outcome'] != 'death')
            values.append((observed + PRIOR_VISITS * prior) / (len(seen) + PRIOR_VISITS))
            weights.append(len(seen) + PRIOR_VISITS)
        curve = [0.0] + _isotonic(values, weights)
        table[k] = {'max_hearts': max_hearts[k], 'values': curve, 'visits': len(here)}
        following = curve
    return table


def read_visits(paths: Iterable[str], steps_of: Optional[Dict[int, int]] = None) -> Dict[str, Dict[int, List[dict]]]:
    """way -> route step -> room records of the chain jsonl files (by each visit's run-time clips switch).  With
    ``steps_of`` (``step_map``: the chains' step -> the route's) each record is filed under its step on the route as
    it stands, and a record of a step that is no longer on it is left out."""
    by_way: Dict[str, Dict[int, List[dict]]] = {way: collections.defaultdict(list) for way in WAYS}
    paths = list(paths)
    for done, path in enumerate(paths, 1):
        with open(path, encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                for room in json.loads(line)['rooms']:
                    if room.get('step') is None:
                        continue
                    if 'clips_allowed' not in room:
                        raise ValueError(f"{path}: room records without clips_allowed (round 22 on); refit from newer chains")
                    step = room['step'] if steps_of is None else steps_of.get(room['step'])
                    if step is None:
                        continue
                    way = 'clips' if room['clips_allowed'] else 'plain'
                    by_way[way][step].append(room)
        jobs.progress(done, len(paths), 'files')
    return by_way


def build_table(steps: List[dict], paths: List[str], route: str, measured_on: Optional[List[dict]] = None) -> dict:
    """The table ``env::heart_value`` reads: per route step its identity (checked against the route) and V per way.
    ``measured_on``: the steps of the route the chains were measured on, when it is not ``steps`` (``route_at``)."""
    visits = read_visits(paths, None if measured_on is None else step_map(measured_on, steps))
    seen: Dict[int, int] = {}
    for k in range(len(steps)):
        counts = collections.Counter(v['max_health'] for way in WAYS for v in visits[way].get(k, []))
        if counts:
            seen[k] = counts.most_common(1)[0][0]
    fitted = {way: fit_way(steps, visits[way], way, seen) for way in WAYS}
    rows = []
    for k, step in enumerate(steps):
        row = {'step': k, 'room': room_key(step), 'entry': step['entry'], 'exit': step['exit'], 'visit': step['visit'],
               'way': step['way'], 'specialist': step['specialist']}
        for way in WAYS:
            entry = fitted[way].get(k)
            row[way] = None if entry is None else {
                'max_hearts': entry['max_hearts'], 'visits': entry['visits'],
                'values': [round(v, 4) for v in entry['values']]}
        rows.append(row)
    return {'route': route, 'prior_visits': PRIOR_VISITS, 'sources': [os.path.basename(p) for p in paths],
            'steps': rows}


def realign_table(table: dict, old: List[dict], new: List[dict], revision: str) -> dict:
    """``table`` (fitted for the route as ``old`` numbered it) on the route as it stands (``new``: its steps with
    ``visit`` and ``specialist``), without a fit: the module doc's ``--realign``."""
    if len(table['steps']) != len(old):
        raise ValueError(f"the table has {len(table['steps'])} rows, the route at {revision} {len(old)} steps")
    forward = step_map(old, new)
    same = {b: a for a, b in forward.items()}
    spare: Dict[tuple, List[int]] = collections.defaultdict(list)
    for a, step in enumerate(old):
        if a not in forward:
            spare[(room_key(step), step['entry'], step['way'])].append(a)
    rows, borrowed = [], {}
    for k, step in enumerate(new):
        a = same.get(k)
        if a is None:
            candidates = spare[(room_key(step), step['entry'], step['way'])]
            if not candidates:
                raise ValueError(f"step {k} {room_key(step)} from {step['entry']} has no row to borrow: fit the table")
            a = borrowed[k] = candidates.pop(0)
        rows.append(dict(table['steps'][a], step=k, room=room_key(step), entry=step['entry'], exit=step['exit'],
                         visit=step['visit'], way=step['way'], specialist=step['specialist']))
    changed = min([k for k in range(len(new)) if same.get(k) != k] or [len(new)])
    triforces = [k for k, step in enumerate(new) if step['exit'] == 'triforce' and k < changed]
    # One marker (FableData82 P3): an `unfitted` table realigned waits for its refit from its first row without curves
    # at the latest, under `pending_refit` alone (a later `--unfit-from` drops `pending_refit` in turn).
    out = {key: value for key, value in table.items() if key not in ('steps', 'realigned', 'pending_refit', 'unfitted')}
    out['realigned'] = {'from': revision, 'steps': [len(old), len(new)],
                        'borrowed': {str(k): a for k, a in borrowed.items()}}
    starts, whys = [], []
    if changed < len(new):
        starts.append(max(triforces, default=-1) + 1)
        whys.append(f"rows of the route at {revision}, not fitted on the route as it stands")
    bare = [k for k, row in enumerate(rows) if row.get('clips') is None and row.get('plain') is None]
    if 'unfitted' in table and bare:
        starts.append(bare[0])
        whys.append(f"unfitted: {table['unfitted']['why']}")
    if starts:
        out['pending_refit'] = {'from_step': min(starts), 'why': '; '.join(whys)}
    out['steps'] = rows
    return out


# On a flat table: what a heart is worth (1.0 at potential 20; the fitted any% table's average is 0.92), what the last half heart is
# worth beyond its part of the line, and the containers its curves go up to (the game's most).
FLAT_HEART, FLAT_LAST, FLAT_HEARTS = 0.05, 0.05, 16


def flat_table(steps: List[dict], route: str, why: str) -> dict:
    """A table of ``route`` that prices every heart alike (the module doc); ``why``: kept in the table."""
    line = [round(1 - FLAT_HEART * (FLAT_HEARTS - half / 2), 4) for half in range(2 * FLAT_HEARTS + 1)]
    curve = {'max_hearts': FLAT_HEARTS, 'visits': 0, 'values': [round(line[0] - FLAT_LAST, 4)] + line[1:]}
    return {'route': route, 'flat': why, 'sources': [], 'steps': [
        {'step': k, 'room': room_key(s), 'entry': s['entry'], 'exit': s['exit'], 'visit': s['visit'], 'way': s['way'],
         'specialist': s['specialist'], **{way: dict(curve) if _on_way(s, way) else None for way in WAYS}}
        for k, s in enumerate(steps)]}


def unfit_table(table: dict, from_step: int, why: str) -> dict:
    """``table`` with every row from ``from_step`` on left without curves: the module doc's ``--unfit-from``."""
    if not 0 <= from_step < len(table['steps']):
        raise ValueError(f"step {from_step}: the table has {len(table['steps'])} rows")
    out = {key: value for key, value in table.items() if key not in ('steps', 'pending_refit', 'unfitted')}
    out['unfitted'] = {'from_step': from_step, 'why': why}
    out['steps'] = [row if row['step'] < from_step else dict(row, clips=None, plain=None) for row in table['steps']]
    return out


def chain_sources(paths: Iterable[str]) -> List[dict]:
    """What each chain file is of, from its ``.meta.json`` (eval-chain's sidecar): the file's name, the code and game
    data that played it, the state it started from (None: the game start) and its seeds (first, runs)."""
    out = []
    for path in paths:
        meta = f'{path}.meta.json'
        if not os.path.isfile(meta):
            raise ValueError(f"{path}: no {os.path.basename(meta)} (what the chain is of); refit from eval-chain's output")
        with open(meta, encoding='utf-8') as file:
            record = json.load(file)
        provenance = record['provenance']
        out.append({'file': os.path.basename(path), 'code': provenance['code'], 'data': provenance['data'],
                    'start_from': provenance['start_from'],
                    'seeds': [[b['first_seed'], b['runs']] for b in record.get('batches', [])]})
    return out


def refit_table(table: dict, fitted: dict, from_step: int, sources: List[dict]) -> dict:
    """``table`` with its rows from ``from_step`` on taken from ``fitted`` (``build_table`` of the route as it stands,
    from the chains ``sources`` describes: ``chain_sources``): the module doc's ``--from-step``.  Refused when a row it
    would take for a step on both ways has no curve (a stretch none of the chains played); a step of one way alone may
    have none (the plain way's, after chains with clips on)."""
    steps = fitted['steps']
    if not 0 <= from_step < len(steps):
        raise ValueError(f"step {from_step}: the route has {len(steps)} steps")
    if from_step and steps[from_step - 1]['exit'] != 'triforce':
        raise ValueError(f"step {from_step} ({steps[from_step]['room']}) does not follow a triforce: the rows before it "
                         f"would price its hearts from the old fit")
    same = ('step', 'room', 'entry', 'exit', 'visit', 'way')
    if len(table['steps']) != len(steps) or any(tuple(a[f] for f in same) != tuple(b[f] for f in same)
                                                for a, b in zip(table['steps'], steps)):
        raise ValueError("the table's rows are not the route's steps: realign it first (--realign REV)")
    bare = [row['step'] for row in steps[from_step:]
            if row['way'] is None and row['clips'] is None and row['plain'] is None]
    if bare:
        raise ValueError(f"the chains give no curve to steps {bare[0]}-{bare[-1]} ({len(bare)} rows on both ways): "
                         f"no chain played them; refit from chains that do, or leave them --unfit-from")
    out = {key: value for key, value in table.items() if key not in ('steps', 'refits', 'unfitted', 'pending_refit')}
    for marker in ('unfitted', 'pending_refit'):
        if marker in table and table[marker]['from_step'] < from_step:
            out[marker] = table[marker]
    if 'realigned' in table:
        # A borrowed row the fit replaces is a fitted row now.
        out['realigned'] = dict(table['realigned'], borrowed={
            k: a for k, a in table['realigned']['borrowed'].items() if int(k) < from_step})
    out['refits'] = [r for r in table.get('refits', []) if r['from_step'] < from_step] + [
        {'from_step': from_step, 'sources': sources}]
    out['steps'] = table['steps'][:from_step] + steps[from_step:]
    return out


def main(argv=None):
    """Command line."""
    parser = argparse.ArgumentParser(prog='python -m triforce.heart_value', description=__doc__.split('\n\n')[0])
    parser.add_argument('chains', nargs='*', help="chain run jsonl files (clips on and off; the full route too)")
    parser.add_argument('--route', default='d2first')
    parser.add_argument('--out', default=None,
                        help="default triforce/heart_value.json; a route with a start-state namespace NS (phase X) "
                             "triforce/heart_value.NS.json, the table its states' trainings read")
    parser.add_argument('--measured-on', metavar='REV',
                        help="the git revision whose routes.yaml numbered the chains' steps (default: the route as it is)")
    parser.add_argument('--realign', metavar='REV',
                        help="no fit: the table at --out, fitted for the route as git REV numbered it, filed under "
                             "the route as it stands (no chains, no job; the module doc)")
    parser.add_argument('--unfit-from', metavar='STEP', type=int,
                        help="no fit: the table at --out without curves from STEP on (no chains, no job; --why "
                             "says why; the module doc)")
    parser.add_argument('--flat', action='store_true',
                        help="no fit: every heart alike at every step (no chains, no job; --why says why; the module doc)")
    parser.add_argument('--why', default=None, help="--unfit-from, --flat: why there is no fit (kept in the table)")
    parser.add_argument('--from-step', metavar='STEP', type=int,
                        help="with chains: fit the rows from STEP on (STEP follows a triforce) and keep the table's "
                             "rows before it (the table at --out; the module doc)")
    args = parser.parse_args(argv)
    if sum(map(bool, (args.chains, args.realign, args.unfit_from is not None, args.flat))) != 1:
        parser.error("chain files to fit from, --realign REV, --unfit-from STEP or --flat (one of them)")
    if (args.unfit_from is not None or args.flat) and not args.why:
        parser.error("--unfit-from and --flat need --why")
    if args.from_step is not None and not args.chains:
        parser.error("--from-step needs chain files")
    if args.realign or args.unfit_from is not None or args.flat:
        from . import _native
        namespace = _native.route_namespace(args.route)
        path = args.out or table_path(namespace)
        if args.flat:
            table = flat_table(_native.route_steps(args.route), args.route, args.why)
            write_json_atomic(path, table, indent=1)
            print(f"{path}: {len(table['steps'])} steps, every heart alike")
            return 0
        with open(path, encoding='utf-8') as file:
            table = json.load(file)
        if args.realign:
            table = realign_table(table, route_at(args.realign, args.route), _native.route_steps(args.route),
                                  args.realign)
            print(f"{path}: {table['realigned']}; pending refit: {table.get('pending_refit')}")
        else:
            table = unfit_table(table, args.unfit_from, args.why)
            print(f"{path}: no curves from step {args.unfit_from} on ({len(table['steps']) - args.unfit_from} rows)")
        write_json_atomic(path, table, indent=1)
        return 0
    jobs.require_job()
    from . import _native
    namespace = _native.route_namespace(args.route)
    if args.out is None:
        args.out = table_path(namespace)
    steps = _native.route_steps(args.route)
    measured_on = None if args.measured_on is None else route_at(args.measured_on, args.route)
    table = build_table(steps, args.chains, args.route, measured_on)
    if args.from_step is not None:
        with open(args.out, encoding='utf-8') as file:
            table = refit_table(json.load(file), table, args.from_step, chain_sources(args.chains))
    write_json_atomic(args.out, table, indent=1)
    for row in table['steps'][args.from_step or 0:]:
        curves = []
        for way in WAYS:
            entry = row[way]
            if entry is not None:
                values = entry['values']
                curves.append(f"{way} n={entry['visits']:5} " + ' '.join(f"{v:.2f}" for v in values[2::2]))
        print(f"{row['step']:3} {row['room']:12} {row['entry']:>5}->{row['exit']:8} {row['specialist']:18} "
              + ' | '.join(curves))
    return 0


if __name__ == '__main__':
    main()
