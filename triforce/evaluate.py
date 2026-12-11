"""Evaluate one specialist on its own rooms: N episodes from every seed start state.

    python -m triforce.evaluate --specialist NAME [--checkpoint PATH | --run-id ID] [--models-dir DIR]
        [--episodes-per-state 100] [--parallel 1] [--threads N] [--seed 0] [--act model|MODE]
        [--clips on|off|both] [--output PATH] [--replays DIR [--streams LIST] [--keyframe-frames N]
        [--state embed|path]] [--events JSONL]

Training metrics mix start states and ``eval-chain`` plays the whole route; this measures one model in
isolation.  Every seed savestate of the specialist (``SpecialistConfig.resolve_start_states``) is played
``--episodes-per-state`` times in a native ``EvalTask`` pool of ``--parallel`` envs (same rewards, end conditions
and RAM randomization as training), episode ``i`` seeded with ``seed + i``.  The network acts inside the pool
(``EnvPool.play`` with its Rust copy, docs/rust-actor.md) the way the run acts (``--act model``, the default: its
registry act mode, ``registry.act_mode``) or as told (an act mode spelling: ``sample``, ``argmax``, ``floor:0.03``,
...; docs/rust-actor.md "Act modes"); every draw uses Gumbel noise keyed to (episode seed, decision), so an episode
plays the same whichever env or thread runs it.
``--replays`` records every episode as a replay file (``triforce.replay``).  The checkpoint defaults to the
specialist's promoted model; records are sorted by seed.  The result goes to ``<checkpoint dir>/eval.json`` only
for the canonical evaluation (the run's own act mode, ``--episodes-per-state 100``, ``--seed 0``, and the
specialist the checkpoint was trained for); otherwise to
``eval[-<specialist>][-<act>][-e<N>][-s<seed>][-clips<mode>].json``, each part only where it differs
(``default_output``).  Writes are atomic (``write_result``).  Every result names
what produced it: ``act`` (the canonical act mode), ``checkpoint_sha1`` (of ``ckpt.pt``),
``model_hash`` (the Rust network's), ``config`` (the specialist config as JSON), ``code`` and ``data``
(``replay.code_version``/``data_hash``).  ``read_evaluation`` finds a run's evaluation in a given act mode.
``mean_health_change`` is hearts at the episode's end minus hearts at its start (after hp randomization);
``mean_start_health_fraction`` divides the start hearts by the max hearts at the start (``start_max_health``; a
heart container picked up later doesn't count), ``mean_health_fraction`` the end hearts by the max at the end.
Dropped hearts are kept per episode (``records[i]['hearts']``); ``mean_health_change_total``
adds the hearts wasted by picking them up at (or near) full health, and ``hearts_dropped`` / ``hearts_taken`` /
``hearts_left`` are means per episode (also per room and per start state).  ``mean_bombs_used`` are bombs placed per
episode (``records[i]['bombs']``), ``mean_bomb_<stat>`` its ``_native.BOMB_STATS`` (placed, hits, misses, damage,
tenth_kills, tenth_tries, armed, picked_up: crates/zelda/src/bombs.rs) and ``mean_cheated_bombs`` / ``mean_cheated_keys`` / ``mean_cheated_rupees``
/ ``mean_cheated_candles`` cheated items used per episode (``records[i]['cheated']``: a bomb Link asked for on demand at
a wall or in a ``bomb_weapon`` room, a rupee for Gohma's or Ganon's arrow, a key at a locked route door, rupees in
``requires_rupees`` shops, the blue candle's flame given back at a route's tree (``cheats: {blue_candle: true}``):
crates/zelda/src/cheats.rs), also per room and per start state.  ``mean_boss_stuns`` / ``mean_boss_eats`` are
Dodongo stuns (a bomb's smoke; the sword can kill him then) and bombs he swallowed per episode
(``records[i]['boss']``: ``stuns``, ``eats``;
crates/env/src/critic.rs ``BossTransitions``), and ``stun_kill_rate`` the share of successful episodes won by
stun-and-sword alone (a stun, no swallow), also per room and per start state.  ``mean_clips_<stat>`` are grid-point
skips per episode for each of ``_native.CLIP_STATS`` (``records[i]['clips']``: ``done``, ``aborted``,
``done_n``/``done_s``/``done_w``/``done_e``; crates/zelda/src/clips.rs), also per room and per start state.  Records
carry the route step's ``target`` exit and ``entry`` (routes.yaml strings, ``-`` off the route), and
``by_state_target`` groups by ``<start state>:<target>`` so one room trained toward two exits reads apart.

The run-time clips switch (round 22, ``triforce.clips``): ``--clips both`` (the default for a family with clips
enabled; ``on`` for the others) plays every start state with the switch on and with it off, as far as the state
allows (a start state the route enters on one way of a stretch only fixes it: 4:0x21 from S plays on, 4:0x30 from
E off), ``--clips on|off`` one of them (``clips.episode_jobs``; the switch-on half of ``both`` is the ``on``
evaluation).  ``clips`` names the mode; every record carries ``clips_allowed`` (the switch it played) and
``clips_fixed``.  The top-level figures (``success_rate``, ``mean_health_change`` and every group) are over every
episode, both switch states together: a model weak without clips can't hide behind its clip runs.  ``by_clips``
holds the same summary per switch state (``on`` / ``off``: ``episodes``, ``success_rate``, ``mean_health_change``,
``mean_health_change_total``, ``mean_steps``, the hearts, ``by_room``, ``by_state``, ``by_state_target``).
Lingering records retain longest quiet streak, terminal tail, visit time and boss/pickup milestones. Overall,
room and start-state aggregates report mean longest/tail steps and frames plus the worst measured streak.

``format: 2`` evaluations also keep every room visit (``zelda::visits``): ``records[i]['visits']`` lists the
episode's visits in order (``level``, ``room``, ``in_cave``, ``steps``, ``frames``, ``health_in``/``health_out``,
``max_health``, ``health_lost``/``health_gained`` summed over the visit, ``hits`` = steps that lost health,
``hits_dealt``, ``bubble_touches`` = steps a Bubble's touch landed in (it blocks the sword: no health lost, no hit;
round 38), ``sword_blocked_frames`` (the frames of the steps begun with the sword blocked), the aimless score's
``_native.AIMLESS_FIELDS`` (``aimless_frames``, ``calm_frames``, ``calm_needed_frames``, ``calm_stretches``,
``calm_decisions``, ``calm_away``, ``calm_reversals``: ``zelda::aimless``, round 38), ``drops``/``pickups``
per item kind (bombs, rupee, blue_rupee, heart, fairy, clock; zeros
omitted), ``keys_gained`` (natural keys: a cheated key is no gain), ``bombs_used`` (bombs placed),
``bomb_<stat>`` (``_native.BOMB_STATS``), ``cheated_<item>`` (``_native.CHEAT_ITEMS``: cheated items used),
``boss_stuns``/``boss_eats`` (Dodongo stunned, bombs swallowed), ``clip_<stat>`` (``_native.CLIP_STATS``) and ``exit``:
``n``/``s``/``e``/``w`` or ``cave`` when Link left the room, else how the episode ended there,
``death``/``success``/``timeout``/``other``).  ``visited_rooms`` aggregates them per
room entered (keyed like ``by_room``, which only knows start rooms): ``visits``, ``episodes``, ``deaths``,
``death_rate``, ``exits`` and per-visit means (``steps_per_visit``, ``health_lost/gained/change_per_visit``,
``hits_per_visit``, ``no_hit_rate``, ``hits_dealt_per_visit``, ``bubble_touches_per_visit``,
``sword_blocked_frames_per_visit``, ``<aimless field>_per_visit``, ``keys_per_visit``, ``bombs_used_per_visit``,
``bomb_<stat>_per_visit``,
``cheated_<item>_per_visit``, ``boss_stuns_per_visit``,
``boss_eats_per_visit``, ``clip_<stat>_per_visit``, ``drops_per_visit``,
``pickups_per_visit``), tagged with the ``specialist``.  Readers
merging several evaluations weight by visits.
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

from . import __version__, _native, manifest, paths, registry, replay, store
from .clips import MODES as CLIPS_MODES, default_mode as default_clips_mode, episode_jobs, name as switch_name
from .events import LOGS_DIR_ENV, EventLog, has_plan, logged_job, write_json_atomic
from .inputs import MissingInput, check_start_states
from .jobs import announce, work
from .jobs import progress as job_progress
from .metrics import heart_change_total
from .provenance import checkpoint_description, code_version, data_hash, replay_models
from .replay import ReplayDir
from .specialist import SpecialistConfig, load_specialist
from .variety import VISIT_RISK_KEYS, decisions_of, risk, sequence, variety


FORMAT = 2
DEFAULT_EPISODES_PER_STATE = 100
DEFAULT_SEED = 0
# Dropped-item kinds of the visit records (zelda::visits::ITEM_KINDS).
ITEM_KINDS = ('bombs', 'rupee', 'blue_rupee', 'heart', 'fairy', 'clock')


def _room_key(room) -> str:
    level, location, in_cave = room
    return f"{level}:0x{location:02x}" + (":cave" if in_cave else "")


def _play(pool, policy, act: str, total: int, on_episode: Optional[Callable[[dict, int, int], None]],
          replays: Optional[ReplayDir]) -> list[dict]:
    """Lets the eval pool play until every job ran; returns the records in completion order.  ``replays``: the
    folder every episode's recording (a ``replay`` event) is written to."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    records = []
    pool.play([policy], act=act)
    while True:
        idle = pool.wait_idle(timeout=0.1)
        for event in pool.poll_events():
            if event['type'] == 'eval':
                records.append(event['record'])
                if on_episode is not None:
                    on_episode(records[-1], len(records), total)
            elif event['type'] == 'replay' and replays is not None:
                replays.add(int(event['job']), event['data'])
        if idle:
            return records


def _heart_stats(records: list[dict]) -> dict:
    """Means per episode of the total heart change (real + wasted) and the dropped-heart counts."""
    count = len(records)
    hearts = [r.get('hearts') or {} for r in records]
    return {'health_change_total': sum(heart_change_total(r['health'] - r['start_health'], h)
                                       for r, h in zip(records, hearts)) / count,
            'hearts_dropped': sum(h.get('dropped', 0) for h in hearts) / count,
            'hearts_taken': sum(h.get('taken', 0) for h in hearts) / count,
            'hearts_left': sum(h.get('left', 0) for h in hearts) / count}


def _linger_stats(records: list[dict]) -> dict:
    """Means and maxima over measured episodes only; historical absence is not a zero streak."""
    measured = [r['linger'] for r in records if r.get('linger')]
    if not measured:
        return {}
    result = {f'linger_{key}': sum(linger[key] for linger in measured) / len(measured)
              for key in ('max_steps', 'max_frames', 'tail_steps', 'tail_frames')}
    result.update({f'linger_worst_{unit}': max(linger[f'max_{unit}'] for linger in measured)
                   for unit in ('steps', 'frames')})
    return result


def _block_stats(records: list[dict]) -> dict:
    measured = [record['blocks'] for record in records if 'blocks' in record]
    return {'blocks': sum(measured) / len(measured)} if measured else {}


def _cheat_stats(records: list[dict]) -> dict:
    """Bombs placed and cheated items used per episode, over records that count them."""
    result = {}
    bombs = [record['bombs'] for record in records if 'bombs' in record]
    if bombs:
        result['mean_bombs_used'] = sum(b['used'] for b in bombs) / len(bombs)
        result.update({f'mean_bomb_{stat}': sum(b.get(stat, 0) for b in bombs) / len(bombs)
                       for stat in _native.BOMB_STATS})
    cheated = [record['cheated'] for record in records if 'cheated' in record]
    if cheated:
        # A record from before the cheated blue candle (Dec 11) has no `candles`: none were cheated then.
        result.update({f'mean_cheated_{item}': sum(c.get(item, 0) for c in cheated) / len(cheated)
                       for item in _native.CHEAT_ITEMS})
    return result


def _boss_stats(records: list[dict]) -> dict:
    """Dodongo stuns and swallowed bombs per episode, over records that count them, and ``stun_kill_rate``: the share
    of those that succeeded with at least one stun and no swallow (absent without a measured success)."""
    measured = [record for record in records if 'boss' in record]
    if not measured:
        return {}
    result = {'mean_boss_stuns': sum(r['boss']['stuns'] for r in measured) / len(measured),
              'mean_boss_eats': sum(r['boss']['eats'] for r in measured) / len(measured)}
    wins = [r['boss'] for r in measured if r['success']]
    if wins:
        result['stun_kill_rate'] = sum(b['stuns'] > 0 and b['eats'] == 0 for b in wins) / len(wins)
    return result


def _clip_stats(records: list[dict]) -> dict:
    """Grid-point skips per episode, over records that count them."""
    measured = [record['clips'] for record in records if 'clips' in record]
    if not measured:
        return {}
    return {f'mean_clips_{stat}': sum(c.get(stat, 0) for c in measured) / len(measured)
            for stat in _native.CLIP_STATS}


def _group(records: list[dict], key) -> dict:
    groups = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    return {name: {'episodes': len(items),
                   'success_rate': sum(r['success'] for r in items) / len(items),
                   'health_change': sum(r['health'] - r['start_health'] for r in items) / len(items),
                   **_heart_stats(items),
                   **_linger_stats(items),
                   **_block_stats(items),
                   **_cheat_stats(items),
                   **_boss_stats(items),
                   **_clip_stats(items),
                   'endings': dict(Counter(r['ending'] for r in items)),
                   # how the unsuccessful episodes ended, e.g. {'death': 4}
                   'failures': dict(Counter(r['ending'] for r in items if not r['success'])),
                   'risk': _risk(items),
                   'variety': variety([sequence(r.get('visits') or ()) for r in items],
                                      [r['frames'] for r in items if 'frames' in r])}
            for name, items in sorted(groups.items())}


def _risk(records: list[dict]) -> dict:
    """``variety.risk`` per episode over the records' visits."""
    return risk(([decisions_of(visit) for visit in record.get('visits') or ()] for record in records), 'episode')


def _room_visit_stats(visits: list[dict]) -> dict:
    """Counts, exits and means over one room's visits."""
    count = len(visits)

    def mean(value) -> float:
        return sum(value(visit) for visit in visits) / count

    def items(field: str) -> dict:
        totals = Counter()
        for visit in visits:
            totals.update(visit[field])
        return {kind: totals[kind] / count for kind in ITEM_KINDS if totals[kind]}

    deaths = sum(visit['exit'] == 'death' for visit in visits)
    return {
        'level': visits[0]['level'], 'room': visits[0]['room'], 'in_cave': visits[0]['in_cave'],
        'visits': count, 'deaths': deaths, 'death_rate': deaths / count,
        'steps_per_visit': mean(lambda v: v['steps']),
        'health_lost_per_visit': mean(lambda v: v['health_lost']),
        'health_gained_per_visit': mean(lambda v: v['health_gained']),
        'health_change_per_visit': mean(lambda v: v['health_out'] - v['health_in']),
        'hits_per_visit': mean(lambda v: v['hits']),
        'no_hit_rate': mean(lambda v: v['hits'] == 0),
        'hits_dealt_per_visit': mean(lambda v: v['hits_dealt']),
        'bubble_touches_per_visit': mean(lambda v: v.get('bubble_touches', 0)),
        'sword_blocked_frames_per_visit': mean(lambda v: v.get('sword_blocked_frames', 0)),
        **{f'{name}_per_visit': mean(lambda v, name=name: v.get(name, 0)) for name in _native.AIMLESS_FIELDS},
        'keys_per_visit': mean(lambda v: v['keys_gained']),
        'bombs_used_per_visit': mean(lambda v: v.get('bombs_used', 0)),
        **{f'bomb_{stat}_per_visit': mean(lambda v, stat=stat: v.get(f'bomb_{stat}', 0))
           for stat in _native.BOMB_STATS},
        **{f'cheated_{item}_per_visit': mean(lambda v, item=item: v.get(f'cheated_{item}', 0))
           for item in _native.CHEAT_ITEMS},
        'boss_stuns_per_visit': mean(lambda v: v.get('boss_stuns', 0)),
        'boss_eats_per_visit': mean(lambda v: v.get('boss_eats', 0)),
        **{f'clip_{stat}_per_visit': mean(lambda v, stat=stat: v.get(f'clip_{stat}', 0))
           for stat in _native.CLIP_STATS},
        'drops_per_visit': items('drops'),
        'pickups_per_visit': items('pickups'),
        'exits': dict(Counter(visit['exit'] for visit in visits)),
        **{key: value for key, value in risk(([decisions_of(visit)] for visit in visits), 'visit').items()
           if key in VISIT_RISK_KEYS},
        'variety': variety([sequence([visit]) for visit in visits],
                           [visit['frames'] for visit in visits if 'frames' in visit]),
    }


def _visited_rooms(records: list[dict], specialist: str) -> dict:
    """Per room any episode entered (``records[i]['visits']``): ``_room_visit_stats`` plus the number of
    episodes that entered it and the evaluated specialist."""
    rooms = {}
    for index, record in enumerate(records):
        for visit in record.get('visits', ()):
            key = _room_key((visit['level'], visit['room'], visit['in_cave']))
            rooms.setdefault(key, []).append((index, visit))
    return {key: {**_room_visit_stats([visit for _, visit in entries]),
                  'episodes': len({index for index, _ in entries}), 'specialist': specialist}
            for key, entries in sorted(rooms.items())}


def evaluate_specialist(specialist: str | SpecialistConfig, checkpoint, episodes_per_state: int = 100,
                        parallel: int = 1, seed: int = 0, act: Optional[str] = None,
                        on_episode: Optional[Callable[[dict, int, int], None]] = None, *,
                        threads: Optional[int] = None, states_dir=None, events=None, replays=None,
                        streams=(), state: str = 'embed',
                        keyframe_frames: int = replay.DEFAULT_KEYFRAME_FRAMES, clips: Optional[str] = None) -> dict:
    """Plays every seed start state `episodes_per_state` times on `parallel` envs and returns the summary dict
    (see module doc).  ``on_episode(record, done, total)`` is called as each episode finishes (completion order).
    ``act``: an act mode spelling; None follows the run's act mode (``registry.act_mode``).
    ``threads``: the pool's worker threads (default min(parallel, cores)); ``states_dir``: where start states
    resolve (default the states directory); ``events``: an ``EventLog`` that
    gets ``eval_start`` and ``eval_progress`` (at most once a second) for the training GUI (the caller emits
    ``eval``, ``eval_event`` fields, once it has written the result).  ``replays``: a folder every episode is
    recorded into as ``<seed>-<ending>.tfreplay`` (``streams``, ``state`` and ``keyframe_frames`` as
    ``replay.record_options``).  ``clips``: ``on`` / ``off`` / ``both`` (default ``clips.default_mode``)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    config = load_specialist(specialist) if isinstance(specialist, str) else specialist
    states_dir = None if states_dir is None else str(states_dir)
    clips = default_clips_mode(config) if clips is None else clips
    jobs = episode_jobs(config, episodes_per_state, seed, clips, states_dir)

    network, saved = registry.load_model(checkpoint)
    registry.check_split(saved, checkpoint, [config])
    policy = network.to_native()
    act = registry.act_mode(checkpoint) if act is None else registry.parse_act(act)
    checkpoint_sha1 = registry.checkpoint_sha1(checkpoint)
    record = None
    if replays is not None:
        models = replay_models([config.name], [policy], [act],
                               {config.name: checkpoint_description(network, saved, checkpoint)})
        record = replay.record_options(replay.meta('eval', models, specialist=config.name), streams, state,
                                       keyframe_frames)
        replays = ReplayDir(replays)
    task = _native.EvalTask(config, jobs, states_dir=states_dir)
    if events is not None:
        events.emit('eval_start', checkpoint=str(checkpoint), episodes_per_state=episodes_per_state,
                    episodes=len(jobs), parallel=parallel, act=act)
        on_episode = _progress_events(events, on_episode)
    with _native.EnvPool(task, num_envs=max(1, min(parallel, len(jobs))), threads=threads, seed=seed,
                         record=record) as pool:
        records = _play(pool, policy, act, len(jobs), on_episode, replays)
    records.sort(key=lambda r: r['seed'])

    return {
        'format': FORMAT,
        'specialist': config.name, 'checkpoint': str(checkpoint), 'episodes_per_state': episodes_per_state,
        'seed': seed, 'act': act, 'clips': clips,
        'checkpoint_sha1': checkpoint_sha1, 'model_hash': f'{policy.hash:016x}',
        'config': json.loads(config.to_json()), 'version': __version__, 'code': code_version(),
        'data': data_hash(),
        **_summary(records, config.name),
        'by_clips': {name: _summary(items, config.name) for name, items in _by_switch(records).items()},
        'records': records,
    }


def _by_switch(records: list[dict]) -> dict[str, list[dict]]:
    """Records by the run-time clips switch they played (``on`` first; records without it played on)."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(switch_name(record.get('clips_allowed')), []).append(record)
    return {name: groups[name] for name in ('on', 'off') if name in groups}


def _summary(records: list[dict], specialist: str) -> dict:
    """The headline figures and groups of a set of records (the whole evaluation, or one switch state)."""
    count = len(records)
    hearts = _heart_stats(records)
    return {
        'episodes': count,
        'success_rate': sum(r['success'] for r in records) / count,
        'mean_health_fraction': sum(r['health'] / r['max_health'] if r['max_health'] else 0.0
                                    for r in records) / count,
        # the same at reset (hp is randomized there), so the end figure has something to compare with
        'mean_start_health_fraction': _start_health_fraction(records),
        'mean_health_change': sum(r['health'] - r['start_health'] for r in records) / count,
        'mean_health_change_total': hearts['health_change_total'],
        **hearts,
        **_linger_stats(records),
        **_block_stats(records),
        **_cheat_stats(records),
        **_boss_stats(records),
        **_clip_stats(records),
        'mean_steps': sum(r['steps'] for r in records) / count,
        'mean_frames': sum(r['frames'] for r in records) / count,
        'outcomes': dict(Counter(r['outcome'] for r in records)),
        'endings': dict(Counter(r['ending'] for r in records)),
        'risk': _risk(records),
        'by_room': _group(records, lambda r: _room_key(r['room'])),
        'by_state': _group(records, lambda r: r['start_state']),
        'by_state_target': _group(records, lambda r: f"{r['start_state']}:{r.get('target', '-')}"),
        'visited_rooms': _visited_rooms(records, specialist),
    }


def _start_health_fraction(records: list[dict]) -> float:
    """Mean start hearts over the max hearts at the start (``start_max_health``; ``max_health`` in records that
    predate it)."""
    def fraction(record):
        maximum = record.get('start_max_health', record['max_health'])
        return record['start_health'] / maximum if maximum else 0.0
    return sum(map(fraction, records)) / len(records)


def write_result(result: dict, path) -> Path:
    """Writes an evaluation result atomically (the file is the previous one or complete) and its statistics
    (``run_stats.write_eval``: ``<path>.stats.json``, registered); returns the path."""
    from .run_stats import write_eval  # pylint: disable=import-outside-toplevel
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = write_json_atomic(path, result)
    write_eval(result, path)
    return written


def default_output(checkpoint, specialist: str, act: str, episodes_per_state: int, seed: int,
                   clips: Optional[str] = None) -> Path:
    """Where an evaluation goes by default: ``<run dir>/eval.json`` for the canonical one, else
    ``eval[-<specialist>][-<act>][-e<N>][-s<seed>][-clips<mode>].json`` with each part only where it differs from
    canonical: ``specialist`` other than the checkpoint's, ``act`` (``model`` or an act mode, canonical spelling)
    other than the run's act mode, episodes per state other than 100, seed other than 0, ``clips`` (``on|off|both``)
    other than the family's default (``clips.default_mode``; None: the default)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    path = Path(checkpoint)
    path = path / registry.CHECKPOINT_NAME if path.is_dir() else path
    parts = ['eval']
    if registry.load_checkpoint(path, check_schema=False).get('specialist') != specialist:
        parts.append(specialist)
    act = registry.parse_act(act, allow_model=True)
    if act != registry.MODEL_ACT and act != registry.act_mode(path):
        parts.append(act)
    if episodes_per_state != DEFAULT_EPISODES_PER_STATE:
        parts.append(f'e{episodes_per_state}')
    if seed != DEFAULT_SEED:
        parts.append(f's{seed}')
    if clips is not None and clips != default_clips_mode(load_specialist(specialist)):
        parts.append(f'clips{clips}')
    return path.parent / ('-'.join(parts) + '.json')


def read_evaluation(run_dir, mode: Optional[str] = None) -> tuple[Path, dict]:
    """(path, result) of the evaluation of the run's current checkpoint in ``mode`` (default: the run's act mode):
    ``eval.json`` if it was measured in that mode and (when it records one) for the current ``ckpt.pt`` sha1, else
    ``eval-<mode>.json`` under the same checks.  Raises LookupError naming what it found otherwise."""
    path = Path(run_dir)
    checkpoint = path / registry.CHECKPOINT_NAME if path.is_dir() else path
    mode = registry.act_mode(checkpoint) if mode is None else registry.parse_act(mode)
    sha1 = registry.checkpoint_sha1(checkpoint)
    found = []
    for name in ('eval.json', f'eval-{mode}.json'):
        candidate = checkpoint.parent / name
        if not candidate.is_file():
            continue
        try:
            result = json.loads(candidate.read_text(encoding='utf-8'))
        except ValueError as error:
            found.append(f"{name} is unreadable ({error})")
            continue
        measured = registry.eval_mode(result)
        if measured != mode:
            found.append(f"{name} was measured by {measured}")
        elif result.get('checkpoint_sha1') not in (None, sha1):
            found.append(f"{name} is of other weights (sha1 {result['checkpoint_sha1']})")
        else:
            return candidate, result
    raise LookupError(f"{checkpoint.parent}: no {mode} evaluation of the current checkpoint "
                      f"({'; '.join(found) if found else f'no eval.json or eval-{mode}.json'})")


def _progress_events(events, on_episode):
    """``on_episode`` that also emits ``eval_progress`` (done, episodes, running success_rate) at most once a
    second and on the last episode, and reports the episodes as the job's progress (``jobs.progress``, labelled by
    the stream)."""
    progress = {'successes': 0, 'last': 0.0}

    def emit(record: dict, done: int, total: int):
        progress['successes'] += bool(record['success'])
        job_progress(done, total, 'episodes', events.path.stem)
        now = time.monotonic()
        if now - progress['last'] >= 1.0 or done == total:
            progress['last'] = now
            events.emit('eval_progress', done=done, episodes=total, success_rate=progress['successes'] / done)
        if on_episode is not None:
            on_episode(record, done, total)
    return emit


def eval_event(result: dict) -> dict:
    """The fields of an event stream's ``eval`` event (triforce/events.py) for an ``evaluate_specialist`` result:
    headline numbers, per-room and per-state success, room failures and the flat ``linger_*`` stats plus
    ``by_room_linger`` / ``by_state_linger``; ``act`` (the act mode), ``risk`` (the decision statistics per episode,
    ``variety.risk``) and ``clips`` (the mode) and ``by_clips`` (per switch state: ``episodes``, ``success_rate``,
    ``health_change``, ``by_room``, ``by_state``) when the evaluation has them."""
    linger = {key: value for key, value in result.items() if key.startswith('linger_')}
    linger_groups = {
        f'{group}_linger': {name: {key: value for key, value in stats.items() if key.startswith('linger_')}
                            for name, stats in result[group].items() if 'linger_max_steps' in stats}
        for group in ('by_room', 'by_state')}
    switch = {}
    if 'by_clips' in result:
        switch = {'clips': result.get('clips'),
                  'by_clips': {name: {'episodes': s['episodes'], 'success_rate': s['success_rate'],
                                      'health_change': s['mean_health_change'],
                                      'by_room': {room: r['success_rate'] for room, r in s['by_room'].items()},
                                      'by_state': {state: r['success_rate'] for state, r in s['by_state'].items()}}
                               for name, s in result['by_clips'].items()}}
    return {'success_rate': result['success_rate'], 'episodes': result['episodes'],
            'act': result['act'], 'risk': result.get('risk') or {},
            'health': result['mean_health_fraction'], 'start_health': result['mean_start_health_fraction'],
            'health_change': result['mean_health_change'], 'health_change_total': result['mean_health_change_total'],
            'hearts_dropped': result['hearts_dropped'], 'hearts_taken': result['hearts_taken'],
            'hearts_left': result['hearts_left'],
            'by_room': {room: stats['success_rate'] for room, stats in result['by_room'].items()},
            'by_room_failures': {room: {'episodes': stats['episodes'], 'failures': stats['failures']}
                                 for room, stats in result['by_room'].items()},
            'by_state': {state: stats['success_rate'] for state, stats in result['by_state'].items()},
            **linger, **linger_groups, **switch}


def format_report(result: dict) -> str:
    """Total line plus one line per room, worst success rate first; with both clips switch states played, a line
    per switch state and each room's figures per switch state.  Health change is real (total incl. hearts wasted
    at full health); hearts are dropped/taken/left per episode."""
    successes = sum(r['success'] for r in result['records'])
    lines = [f"{result['specialist']}: success {successes}/{result['episodes']} = {result['success_rate']:.0%}  "
             f"health change {result['mean_health_change']:+.2f} (total {result['mean_health_change_total']:+.2f}) "
             f"hearts  dropped/taken/left {_fmt_hearts(result)}  steps {result['mean_steps']:.0f}"
             f"{_fmt_linger(result)}"]
    if result.get('risk'):
        lines.append('  ' + _fmt_risk(result['risk'], result['by_state']))
    switches = result.get('by_clips') or {}
    split = len(switches) > 1
    for name, stats in switches.items() if split else ():
        lines.append(f"  clips {name:3}: success {stats['success_rate']:.0%} of {stats['episodes']}  "
                     f"health change {stats['mean_health_change']:+.2f}  steps {stats['mean_steps']:.0f}")
    for room, stats in sorted(result['by_room'].items(), key=lambda item: (item[1]['success_rate'], item[0])):
        top = max(stats['endings'].items(), key=lambda item: item[1])[0]
        per_switch = ''.join(f"  {name} {_fmt_switch_room(s['by_room'][room])}"
                             for name, s in switches.items() if split and room in s['by_room'])
        lines.append(f"  {room:12} {stats['success_rate']:5.0%}  {stats['health_change']:+5.2f} "
                     f"({stats['health_change_total']:+5.2f}) hearts  {_fmt_hearts(stats)}  "
                     f"{stats['episodes']:4}  {top}{per_switch}{_fmt_linger(stats)}")
    return '\n'.join(lines)


def _fmt_risk(stats: dict, by_state: dict) -> str:
    """Low-probability moves per episode (and the share followed by a hit / death), the acting entropy and the
    mean distinct-sequence share over the start states."""
    def rate(value):
        return '-' if value is None else f"{value:.0%}"
    rates = [s['variety']['distinct_rate'] for s in by_state.values() if 'distinct_rate' in s.get('variety', {})]
    distinct = f"  distinct {sum(rates) / len(rates):.0%}" if rates else ''
    return (f"moves <1% {stats['low1_per_episode']:.2f}/ep (hit {rate(stats['low1_hit_rate'])}, death "
            f"{rate(stats['low1_death_rate'])})  <5% {stats['low5_per_episode']:.2f}/ep (hit "
            f"{rate(stats['low5_hit_rate'])})  acting entropy {stats['act_entropy_per_decision'] or 0:.2f}{distinct}")


def _fmt_switch_room(stats: dict) -> str:
    return f"{stats['success_rate']:.0%}/{stats['health_change']:+.2f}"


def _fmt_hearts(stats: dict) -> str:
    return f"{stats['hearts_dropped']:.2f}/{stats['hearts_taken']:.2f}/{stats['hearts_left']:.2f}"


def _fmt_linger(stats: dict) -> str:
    if 'linger_max_steps' not in stats:
        return ''
    return (f"  linger max/tail/worst {stats['linger_max_steps']:.0f}/{stats['linger_tail_steps']:.0f}/"
            f"{stats['linger_worst_steps']:.0f} steps "
            f"({stats['linger_max_frames']:.0f}/{stats['linger_tail_frames']:.0f}/"
            f"{stats['linger_worst_frames']:.0f} frames)")


def build_parser() -> argparse.ArgumentParser:
    """The command line (``triforce.eval_batch`` checks a batch's evaluation entries with it)."""
    parser = argparse.ArgumentParser(prog='python -m triforce.evaluate', description=__doc__.split('\n\n')[0])
    parser.add_argument('--specialist', required=True, help="specialist name or YAML path")
    parser.add_argument('--checkpoint', default=None,
                        help="checkpoint file, run dir or store run FAMILY/RUN (default: promoted)")
    parser.add_argument('--run-id', default=None, help="evaluate <models>/<specialist>/<run-id>/ckpt.pt")
    parser.add_argument('--models-dir', default=None, help=f"default ${registry.MODELS_DIR_ENV} or <repo>/models")
    parser.add_argument('--team', default=None,
                        help="the store's team whose run is evaluated (NAME, current, NAME+SLOT=RUN...); the result "
                             "of a store run is filed by this job, indexed by the run")
    parser.add_argument('--episodes-per-state', type=int, default=DEFAULT_EPISODES_PER_STATE)
    parser.add_argument('--parallel', type=int, default=1, help="envs in the evaluation pool")
    parser.add_argument('--threads', type=int, default=None, help="pool worker threads (default min(parallel, cores))")
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--act', type=registry.act_argument(), default=registry.MODEL_ACT,
                        help=f"model: the run's act mode (registry); else the {registry.ACT_HELP}")
    parser.add_argument('--clips', choices=CLIPS_MODES, default=None,
                        help="the run-time clips switch: every start state with it on, off, or both (as far as the "
                             "state allows); default both for a family with clips enabled, else on")
    parser.add_argument('--output', default=None,
                        help="JSON output (default: <checkpoint dir>/eval.json for the canonical evaluation, else "
                             "eval[-<specialist>][-<act>][-e<N>][-s<seed>][-clips<mode>].json; a store run's in this "
                             "job's folder of the store)")
    replay.add_arguments(parser, default_state='embed')
    parser.add_argument('--logs-dir', default=None, help=f"event logs root (default ${LOGS_DIR_ENV} or <repo>/logs)")
    parser.add_argument('--no-log', action='store_true', help="no event-log folder (the training GUI won't show it)")
    parser.add_argument('--events', default=None, metavar='JSONL',
                        help="write the eval events to this stream: in a folder with a plan its driver (e.g. triforce "
                             "eval-batch) owns it and writes the final 'end'; else this evaluation writes the plan")
    return parser


def resolve_checkpoint(name: str, checkpoint=None, run_id: Optional[str] = None, models_dir=None) -> Path:
    """The ``ckpt.pt`` an evaluation plays: ``checkpoint`` (file or run dir), else ``run_id``'s, else the promoted
    run's.  Raises FileNotFoundError when it doesn't exist."""
    if checkpoint and not Path(checkpoint).exists() and '/' in checkpoint and paths.store_exists():
        path = Path(store.get_run(store.parse_run(checkpoint))['path']) / registry.CHECKPOINT_NAME
    elif checkpoint:
        path = Path(checkpoint)
        path = path / registry.CHECKPOINT_NAME if path.is_dir() else path
    elif run_id:
        path = registry.checkpoint_path(name, run_id, models_dir)
    else:
        path = registry.promoted_checkpoint(name, models_dir)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def episode_count(config: SpecialistConfig, episodes_per_state: int, clips: Optional[str] = None) -> int:
    """The episodes an evaluation of ``config`` plays (``episode_jobs``; 0 when it has no start state for the mode:
    the evaluation then fails on its own)."""
    try:
        return len(episode_jobs(config, episodes_per_state, 0, clips))
    except ValueError:
        return 0


def main(argv=None):
    """Command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        streams = replay.parse_streams(args.streams)
    except ValueError as error:
        parser.error(str(error))
    if streams and args.replays is None:
        parser.error("--streams needs --replays")

    registry.use_team(args.team, args.models_dir)
    config = load_specialist(args.specialist)
    name = config.name
    try:        # every seed state the task declares is played: a glob that matches nothing is an error (round 40)
        check_start_states(config)
    except MissingInput as error:
        print(f"triforce evaluate: error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    checkpoint = resolve_checkpoint(name, args.checkpoint, args.run_id, args.models_dir)
    run_id = checkpoint.parent.name
    stored = store.run_of_path(checkpoint) if paths.store_exists() else None
    episodes = episode_count(config, args.episodes_per_state, args.clips)
    announce('eval', work(eval_episodes=episodes), f'eval-{name}')
    act = registry.act_override(args.act)
    recipe = manifest.build('evaluate', arguments_=vars(args), seeds={'seed': args.seed},
                            task=manifest.task(config, args.specialist),
                            data={key: value for key, value in manifest.data(config).items()
                                  if key in ('states_dir', 'start_states')},
                            networks={name: manifest.network(checkpoint, act or registry.act_mode(checkpoint))},
                            models=manifest.models(args.models_dir))
    # --events into a folder with a plan: its driver (e.g. triforce eval-batch) owns the stream and the final 'end';
    # into a folder without one: this evaluation writes a plan there, so the training GUI lists it.
    stream = Path(args.events) if args.events else None
    log = nullcontext() if stream is not None and has_plan(stream) else logged_job(
        f'eval-{name}', 'eval', [{'specialist': name, 'run_id': run_id,
                                  'events': stream.name if stream else f'{name}.jsonl',
                                  'run_dir': str(checkpoint.parent), 'status': 'evaluating'}], args.logs_dir,
        directory=None if stream is None else stream.parent, log=not args.no_log, nice=os.nice(0),
        work=work(eval_episodes=episodes))
    with log as plan:
        events = (EventLog(stream, specialist=name, run_id=run_id) if stream is not None else
                  None if plan is None else EventLog(plan.directory / f'{name}.jsonl', specialist=name, run_id=run_id))
        try:
            result = evaluate_specialist(config, checkpoint, args.episodes_per_state, args.parallel, args.seed,
                                         registry.act_override(args.act), threads=args.threads, events=events,
                                         replays=args.replays, streams=streams, state=args.state,
                                         keyframe_frames=args.keyframe_frames, clips=args.clips)
        except Exception as error:
            if events is not None:
                message = f"evaluation failed: {type(error).__name__}: {error}"
                events.emit('error', message=message, traceback=traceback.format_exc())
                if plan is not None:
                    events.emit('end', status='eval-failed', message=message)
            raise
        default = default_output(checkpoint, name, args.act, args.episodes_per_state, args.seed, args.clips)
        if stored is not None and not args.output:     # a store run is sealed: its evaluation is the job's
            default = store.output_dir(f'evaluate/{stored.identity}') / default.name
        output = Path(args.output) if args.output else default
        write_result(result, output)
        write_json_atomic(Path(f'{output}.meta.json'), {'manifest': recipe})       # triforce.manifest
        if stored is not None:
            from .run_stats import stats_path  # pylint: disable=import-outside-toplevel
            team = registry.team_in_use(args.models_dir)
            stats = stats_path(output)
            summary_stats = json.loads(stats.read_text(encoding='utf-8')) if stats.is_file() else None
            store.file_output(output, 'evaluate', run=stored.identity, team=team and team['name'],
                              name=f'{stored.identity}/{default.name}', summary=summary_stats,
                              result={'n': result['episodes'],
                                      'successes': round(result['success_rate'] * result['episodes'])})
            store.file_output(Path(f'{output}.meta.json'), 'evaluate-meta', run=stored.identity,
                              team=team and team['name'], name=f'{stored.identity}/{default.name}.meta.json')
            if stats.is_file():
                store.file_output(stats, 'stats', run=stored.identity, team=team and team['name'],
                                  name=f'{stored.identity}/{stats.name}', summary=summary_stats)
        if events is not None:
            events.emit('eval', **eval_event(result), path=str(output))
        if plan is not None:
            summary = {'eval_success_rate': result['success_rate'], 'eval_episodes': result['episodes']}
            events.emit('end', status='ok', **summary)
            plan.update_run(0, status='ok', **summary)
    print(format_report(result))
    print(f"(written to {output})")
    return 0


if __name__ == '__main__':
    main()
