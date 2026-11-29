"""Recording runs as TFREPLAY files (``crates/replay``): what an evaluation, a chain run or a played game did,
exact enough to replay bit for bit on the emulator alone.

A replay is one binary file per run or episode: where it started (console power on, a state file by name, or an
embedded state), every controller input, every memory edit, the cheated items spent, the state it ended in, how it
ended, what the agent was steered to and could do (TARGETS: the objective and its role-labelled targets; MASKS:
the legal actions and the rule that blocked a kind; DECISIONS: every model decision with its whole action
distribution, the act mode's draw and the hit head's danger per action; all always recorded) and the optional
streams of ``STREAMS`` (every reward term, a state every ``keyframe_frames`` frames).  ``_native.Replay`` reads one, ``_native.ReplayPlayer``
plays one, ``_native.replay_verify`` checks one against the emulator, ``_native.replay_stitch`` and
``_native.replay_truncate`` join and cut them, and ``_native.replay_rewrite`` cuts one down: only some streams
(``watch=True``: what watching needs), only some stretches, each from the machine state there
(``_native.replay_cut_states``), several joined by savestate loads (LOAD events, version 4).

A pool records when it is built with ``record=record_options(meta(...), ...)`` and reports every finished run or
episode as a ``replay`` event (``{'type': 'replay', 'env', 'job', 'data'}``); ``ReplayDir`` keeps those as files.
Command lines share ``add_arguments`` / ``options_from`` (``--replays DIR``, ``--streams``, ``--keyframe-frames``,
``--state``).
"""

import json
import os
import re
from pathlib import Path
from typing import Collection, Iterable, Optional

from . import __version__, _native
from .provenance import OUTPUTS, code_commit, code_version, data_hash

STREAMS = ('rewards', 'keyframes')     # the optional streams of a recording (decisions, targets, masks: always)
DEFAULT_KEYFRAME_FRAMES = 600
ENDINGS = ('unknown', 'win', 'death', 'stuck', 'other', 'error')
SUFFIX = '.tfreplay'
# What META ``models`` keeps of a network that made no decision in the replay (crates/replay Recorder::finish,
# ``BRIEF_MODEL_KEYS``): who it is and what played, not how it is built.
BRIEF_MODEL_KEYS = ('index', 'name', 'family', 'run', 'checkpoint_sha1', 'hash', 'act', 'version')


def meta(kind: str, models: list, route: Optional[str] = None, stop_at: Optional[str] = None, **extra) -> dict:
    """The META base object of a recording: what played.  ``kind``: 'chain', 'eval' or 'train'; ``models``: per
    policy index the network that played it, described without any path (``provenance.replay_models``), with the
    outputs each network's decisions keep described once in ``outputs`` (``provenance.OUTPUTS``); the finished
    replay describes a network that made no decision in it by ``BRIEF_MODEL_KEYS`` alone; ``code`` and
    ``commit``: the checkout that played (``git describe``, ``git rev-parse HEAD``)."""
    return {'triforce': __version__, 'code': code_version(), 'commit': code_commit(), 'data': data_hash(),
            'kind': kind, 'route': route, 'stop_at': stop_at, 'models': models, 'outputs': OUTPUTS, **extra}


def record_options(meta: dict, streams: Iterable[str] = (), state: str = 'embed',
                   keyframe_frames: int = DEFAULT_KEYFRAME_FRAMES) -> dict:
    """``EnvPool(record=...)``: record every episode or run as a TFREPLAY file.  ``streams``: the optional ones
    to keep (``STREAMS``); ``state``: 'embed' (a replay that starts from a state file carries it) or 'path' (it
    names it); ``keyframe_frames``: with 'keyframes', a state every that many frames."""
    # pylint: disable=redefined-outer-name
    streams = set(streams)
    if streams - set(STREAMS):
        raise ValueError(f"unknown replay stream(s) {sorted(streams - set(STREAMS))}; streams: {STREAMS}")
    if state not in ('embed', 'path'):
        raise ValueError(f"state must be 'embed' or 'path', not {state!r}")
    if 'keyframes' in streams and int(keyframe_frames) < 1:
        raise ValueError(f"keyframe_frames must be at least 1, not {keyframe_frames}")
    return {'state': state, 'rewards': 'rewards' in streams,
            'keyframe_frames': int(keyframe_frames) if 'keyframes' in streams else 0, 'meta': json.dumps(meta)}


def parse_streams(text: Optional[str]) -> tuple:
    """``--streams``: a comma-separated subset of ``STREAMS`` ('' or None: none), in ``STREAMS`` order; ValueError
    naming an unknown one."""
    given = {name.strip() for name in (text or '').split(',') if name.strip()}
    if given - set(STREAMS):
        raise ValueError(f"unknown replay stream(s) {sorted(given - set(STREAMS))}; streams: {', '.join(STREAMS)}")
    return tuple(name for name in STREAMS if name in given)


def add_arguments(parser, default_state: str = 'embed', replays: bool = True) -> None:
    """``--replays DIR`` (unless ``replays`` is False: the caller has its own output folder), ``--streams``,
    ``--keyframe-frames`` and ``--state`` (``options_from`` reads them)."""
    if replays:
        parser.add_argument('--replays', default=None, metavar='DIR',
                            help=f"record every run as a replay file DIR/<seed>-<ending>{SUFFIX}: its inputs, memory "
                                 "edits and end state, replayable bit for bit on the emulator alone (tf replay "
                                 "info|verify)")
    parser.add_argument('--streams', default='', metavar='LIST',
                        help=f"optional replay streams to record, comma-separated: {', '.join(STREAMS)} (every reward "
                             "term per step; a state every --keyframe-frames frames, to seek to or continue from; "
                             "every decision, target and action mask is always recorded)")
    parser.add_argument('--keyframe-frames', type=int, default=DEFAULT_KEYFRAME_FRAMES, metavar='N',
                        help=f"with the keyframes stream: a state every N frames (default {DEFAULT_KEYFRAME_FRAMES})")
    parser.add_argument('--state', choices=('embed', 'path'), default=default_state,
                        help="a replay that starts from a state file carries the state (embed: self-contained) or "
                             f"only names it (path: smaller; replaying needs the same file); default {default_state}")


def options_from(args, meta: dict, force: bool = False) -> Optional[dict]:
    """The ``EnvPool(record=...)`` dict of parsed ``add_arguments`` flags; None without ``--replays`` unless
    ``force``.  ValueError for an unknown stream, or stream flags without ``--replays``."""
    # pylint: disable=redefined-outer-name
    streams = parse_streams(args.streams)
    if not force and getattr(args, 'replays', None) is None:
        if streams:
            raise ValueError("--streams needs --replays")
        return None
    return record_options(meta, streams, args.state, args.keyframe_frames)


class ReplayDir:
    """A folder of recordings: ``add(seed, data)`` writes ``<path>/<prefix><seed:08d>-<ending>.tfreplay``.
    ``only``: the endings to keep (``ENDINGS`` names; None: all); ``saved`` counts the files written, ``endings``
    every recording seen by ending."""

    def __init__(self, path, only: Optional[Collection[str]] = None, prefix: str = ''):
        if only is not None and set(only) - set(ENDINGS):
            raise ValueError(f"unknown ending(s) {sorted(set(only) - set(ENDINGS))}; endings: {ENDINGS}")
        self.path = Path(path)
        self.only = None if only is None else frozenset(only)
        self.prefix = prefix
        self.saved = 0
        self.endings: dict = {}
        self.paths: list = []
        self.path.mkdir(parents=True, exist_ok=True)

    def add(self, seed: int, data: bytes) -> Optional[Path]:
        """Writes one recording (atomically) if its ending is wanted; returns its path, or None when dropped."""
        ending = _native.Replay(data).ending
        self.endings[ending] = self.endings.get(ending, 0) + 1
        if self.only is not None and ending not in self.only:
            return None
        return self.write(f'{self.prefix}{int(seed):08d}-{ending}{SUFFIX}', data)

    def write(self, name: str, data: bytes) -> Path:
        """Writes ``data`` as ``<path>/<name>`` atomically and counts it."""
        path = self.path / name
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, path)
        self.saved += 1
        self.paths.append(path)
        return path


def chain_records(files: Iterable) -> tuple[list, dict]:
    """The chain records and provenance of a chain's runs from their replays alone (version 2; no route data, code or
    models outside them): (the runs sorted by seed, each as ``eval-chain`` writes it to its JSON lines:
    ``RunResult.to_dict`` of META ``run`` with the VISIT events as its rooms; the ``<output>.meta.json`` object:
    ``{'provenance': ..., 'batches': [{'first_seed', 'runs', 'finished'}]}``).  The provenance is META ``chain``
    with the models (each with its own family and run id; ``checkpoint`` is the run's own folder,
    ``<family>/<run>/ckpt.pt``, where a live provenance names the folder a pointer links: a numbered snapshot's own
    folder is not kept), the
    version, code and data; ``missing`` names the families without a network (their reasons named paths: None).
    ``files``: replay paths or bytes of one chain (the same META ``chain``, ``models``); ValueError otherwise."""
    from .runner import RunResult   # pylint: disable=import-outside-toplevel,cyclic-import
    records, header, models = [], None, None
    for item in files:
        recording = _native.Replay(item if isinstance(item, (bytes, bytearray)) else Path(item).read_bytes())
        meta = recording.meta
        if meta.get('kind') != 'chain' or 'run' not in meta or 'chain' not in meta:
            raise ValueError(f"{item if not isinstance(item, (bytes, bytearray)) else 'a replay'}: not a chain run "
                             "recorded with its META run and chain (version 2)")
        rooms = [event['record'] for event in recording.events() if event['type'] == 'visit']
        records.append(RunResult.from_dict({**meta['run'], 'rooms': rooms}).to_dict())
        mine = {key: meta.get(key) for key in ('chain', 'triforce', 'code', 'data')}
        mine['models'] = [{key: m.get(key) for key in BRIEF_MODEL_KEYS} for m in meta['models']]
        if header is not None and mine != header:
            raise ValueError("the replays are not one chain's: their META chain, models or versions differ")
        header = mine
        # A network that made no decision in a replay is described there by BRIEF_MODEL_KEYS alone.
        models = [max(pair, key=len) for pair in zip(models, meta['models'])] if models else meta['models']
    if header is None:
        raise ValueError("no replay")
    records.sort(key=lambda r: r['seed'])
    chain = {k: v for k, v in header['chain'].items() if k not in ('route_steps', 'triforces')}
    models = [{'name': m['name'], 'checkpoint': f"{m['family']}/{m['run']}/ckpt.pt" if m.get('run') else None,
               'hash': m['hash'], 'act': m['act'], 'version': m.get('version'),
               'family': m.get('family'), 'run': m.get('run'),
               'checkpoint_sha1': m.get('checkpoint_sha1'), 'config_sha256': m.get('config_sha256')}
              for m in models]
    provenance = {**chain, 'models': models, 'missing': {name: None for name in chain['missing']},
                  'version': header['triforce'], 'code': header['code'], 'data': header['data']}
    return records, {'provenance': provenance,
                     'batches': [{'first_seed': records[0]['seed'], 'runs': len(records), 'finished': True}]}


def chain_route(files: Iterable) -> dict:
    """The route facts a chain's report needs, from one of its replays: ``{'steps': the route's step count,
    'triforces': {step: dungeon level}}`` (META ``chain``)."""
    item = next(iter(files))
    chain = _native.Replay(item if isinstance(item, (bytes, bytearray)) else Path(item).read_bytes()).meta['chain']
    return {'steps': chain['route_steps'], 'triforces': {step: level for step, level in chain['triforces']}}


# ------------------------------------------------------------------------------------- names, cheats, board time

SINGLE_FILE_KINDS = ('golden', 'single-run')      # the kinds checked into the repository's ``replays/``


def archive_info(data: bytes, version: Optional[str] = None) -> dict:
    """What a replay is, from its META (and its frame count), as ``scripts/archive_replays.py`` and ``triforce
    land`` name it: version (``version`` when given: a landing names its version, never the META's), route, kind
    (``golden``: a race stitched from segment winners; ``single-run``: one unbroken run from power on or the start;
    else ``chain-<start state>``), networks (``single-network`` or ``<n>-networks``), frames, ending, code and
    stop."""
    replay = _native.Replay(data)
    found = replay.meta
    source = str(found.get('source', ''))
    golden = str(found.get('golden', '')) == 'True'
    # From power on, or from the route's own start state ('start'), to the end with no stop: one unbroken run.
    whole = (('power-on' in source or "'name': 'start'" in source)
             and str(found.get('stop_at', 'None')) in ('None', ''))
    if golden:
        kind = 'golden'
    elif whole:
        kind = 'single-run'
    else:
        start = None if 'power-on' in source else re.search(r"'name': '([^']+)'", source)
        kind = f"chain-{start.group(1) if start else 'power-on'}"
    hashes = {m.get('hash') for m in found.get('models') or [] if m.get('hash')}
    networks = 'single-network' if len(hashes) == 1 else f'{len(hashes)}-networks'
    return {'version': version or str(found.get('triforce') or 'unknown'),
            'route': str(found.get('route') or 'unknown'), 'kind': kind, 'networks': networks,
            'frames': int(replay.frames), 'ending': str(replay.ending or 'none'), 'code': str(found.get('code', '')),
            'stop_at': str(found.get('stop_at', ''))}


def archive_name(info: dict, label: Optional[str] = None) -> str:
    """A replay's name without its extension (``archive_info``):
    ``<version>_<route>_<kind>_<networks>_<frames>f[_<ending>][_<label>]``; a golden or single run that won has no
    ending."""
    tail = '' if info['kind'] in SINGLE_FILE_KINDS and info['ending'] == 'win' else f"_{info['ending']}"
    return (f"{info['version']}_{info['route']}_{info['kind']}_{info['networks']}_{info['frames']}f{tail}"
            + (f'_{label}' if label else ''))


def cheated(data: bytes) -> dict:
    """The cheated items a replay's rooms used (its VISIT events' records), per item (``_native.CHEAT_ITEMS``) and
    ``total``."""
    rooms = [event['record'] for event in _native.Replay(data).events() if event['type'] == 'visit']
    items = {item: sum(room.get(f'cheated_{item}') or 0 for room in rooms) for item in _native.CHEAT_ITEMS}
    return {**items, 'total': sum(items.values())}


# The speedrun board's timing (the owner, Nov 23; ``scripts/speedrun.py``): from the first frame Link can be controlled
# on the overworld in 0:0x77 to the frame Zelda holds him, at the NTSC NES's frame rate.
NES_FPS = 39375000 / 655171          # 60.0988...
BOARD_START_SCAN = 60_000            # frames searched for the start (power on to control takes about 5,000-35,000)
BOARD_END_SCAN = 4_000               # frames before a win's last frame searched for the touch of Zelda


def board_span(data: bytes, frames: int, finished: bool) -> tuple:
    """(start, end) frame counts, the board's rule: start = frames run when the game is first in play in 0:0x77
    (None when the replay never is: a segment), end = frames run when Zelda first holds Link (None when the run did
    not end the game).  Read from the game's RAM as the replay plays: the start is the first frame after which
    ``GameMode`` ($12) is 5 with ``CurLevel`` 0 and ``RoomId`` $77; the end the first frame after which Zelda
    (object slot 1) is in state 1 with Link halted (``ObjState`` $AC = $40) in 9:0x32."""
    player = _native.ReplayPlayer(data)
    start = end = None
    player.seek(0)
    while player.frame < min(frames, BOARD_START_SCAN) and player.step(1):
        ram = player.ram()
        if ram[0x12] == 5 and ram[0x10] == 0 and ram[0xEB] == 0x77:
            start = player.frame
            break
    if finished:
        player.seek(max(0, frames - BOARD_END_SCAN))
        while player.step(1):
            ram = player.ram()
            if ram[0x10] == 9 and ram[0xEB] == 0x32 and ram[0xAD] == 1 and ram[0xAC] == 0x40:
                end = player.frame
                break
    return start, end


def board_time(data: bytes) -> dict:
    """A replay's time by the board's rule: version, route, golden, ending (``end`` when it ended the game), frames,
    the board's start and end frames (``board_span``), the frames played between and their ``seconds``; a run that
    did not end the game is timed from its start to its last frame."""
    replay = _native.Replay(data)
    found = replay.meta
    finished = str(replay.ending) == 'win' and 'game ended' in str(found.get('ending', ''))
    start, end = board_span(data, replay.frames, finished)
    played = (end if end is not None else replay.frames) - (start or 0)
    return {'version': str(found.get('triforce', '')), 'route': str(found.get('route', '')),
            'golden': str(found.get('golden', '')) == 'True', 'ending': 'end' if finished else str(replay.ending),
            'frames': replay.frames, 'start_frame': start, 'end_frame': end, 'played_frames': played,
            'seconds': played / NES_FPS}


def clock(seconds: float) -> str:
    """``41:36.123`` or ``1:02:03.456``."""
    hours, rest = divmod(float(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f'{int(hours)}:{int(minutes):02d}:{secs:06.3f}' if hours else f'{int(minutes)}:{secs:06.3f}'
