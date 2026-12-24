"""Reward play's session, files and playback, without a window (``reward-play.py``; ``docs/reward-play.md``).

``PlaySession`` plays a game frame by frame through ``_native.RewardPlay`` (the training env scoring each step the
owner plays: the nearest action, its terms, the network's play of it) and keeps what the panels show: the steps
(``Step``), the totals by term for the session, each route step and each room visit (``Totals``), the marks
(``Mark``).  ``save()`` writes the replay (REWARDS, DECISIONS, TARGETS, MASKS, and META ``reward_play``: the
steps and the marks), its summary (``.summary.json``, ``.md``) and appends the marks to ``marks.md``.
``Recording`` opens a saved replay again for playback with the same panels.
"""

import bisect
import json
import re
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from . import _native, emu, replay

DEFAULT_ROUTE = 'd2first'                # the owner's route (Dec 19: "I'm going to be doing d2first")
REWARD_ROUTE = 'd3first'                 # whose tasks hold 2.0.6.0's reward settings (docs/reward-play.md §3)
PLAYED_DIR = emu.PLAYED_DIR
MARKS_FILE = 'marks.md'
NAME = re.compile(r'[A-Z0-9 ]{1,8}')
SIDECAR = '.json'                        # a savestate's route step and room entry facts, beside its .state
FLAGS = ('exact', 'masked', 'inside', 'mismatch')


def check_name(name: str, second_quest: bool = False) -> str:
    """The name registered from power on, upper case: 1 to 8 of A-Z, 0-9 and space; one starting with ZELDA (the
    second quest) only with ``second_quest``.  ValueError says why not."""
    upper = (name or '').upper()
    if not NAME.fullmatch(upper):
        raise ValueError(f"name {name!r}: 1 to 8 of A-Z, 0-9 and space")
    if upper.startswith('ZELDA') and not second_quest:
        raise ValueError(f"name {name!r} plays the second quest, which no route follows: --second-quest to play it")
    return upper


@dataclass
class Step:
    """One step as reward play read and scored it (``_native.RewardPlay.step``'s dict, the terms as a dict)."""
    index: int
    start: int
    end: int
    action: str
    frames: int
    notes: List[str]
    exact: bool
    masked: bool
    inside: bool
    mismatch: bool
    terms: Dict[str, float]
    total: float
    network: Optional[dict]
    ending: Optional[str]
    error: Optional[str]
    family: str
    episode: int
    route_step: Optional[int]
    room: str
    health: float
    max_health: float
    would_grant: List[str]

    @classmethod
    def of(cls, d: dict) -> 'Step':
        return cls(index=d['index'], start=d['start'], end=d['end'], action=d['action'], frames=d['frames'],
                   notes=list(d['notes']), exact=d['exact'], masked=d['masked'], inside=d['inside'],
                   mismatch=d['mismatch'], terms=dict(d['terms']), total=d['total'], network=d['network'],
                   ending=d['ending'], error=d['error'], family=d['family'], episode=d['episode'],
                   route_step=d['route_step'], room=d['room'], health=d['health'], max_health=d['max_health'],
                   would_grant=list(d['would_grant']))

    @property
    def flags(self) -> List[str]:
        """What the panel says of the reading beside the label: exact or near, masked, inside, the notes."""
        out = ['exact' if self.exact else 'near']
        out += [flag for flag in ('masked', 'inside', 'mismatch') if getattr(self, flag)]
        if self.network is not None and self.network.get('same_end'):
            out.append('same end')
        out += self.notes
        out += [f"training grants {item}" for item in self.would_grant]
        if self.error:
            out.append(f"error: {self.error}")
        return out

    def compact(self) -> list:
        """The step for META ``reward_play.steps`` (its terms are the replay's REWARDS at its end frame)."""
        net = None if self.network is None else [self.network['frames'], round(self.network['total'], 6),
                                                 dict(self.network['terms'])]
        return [self.index, self.start, self.end, self.action, self.frames, self.flags, net, self.room,
                self.route_step, self.family, self.episode, round(self.total, 6), self.ending]


@dataclass
class Mark:
    """A moment the owner marked ("weird reward here"): where, the step it fell after, and his text."""
    frame: int
    text: str
    room: Optional[str]
    route_step: Optional[int]
    family: Optional[str]
    step: Optional[int]
    action: Optional[str]
    terms: Dict[str, float]
    when: str


class Totals:
    """The paid terms added up for the session, per route step and per room visit (a visit: the steps from one room
    entry to the next room's, in order)."""

    def __init__(self):
        self.session: Counter = Counter()
        self.steps: 'OrderedDict[Optional[int], Counter]' = OrderedDict()
        self.visits: List[dict] = []
        self.terminal: Counter = Counter()     # the episodes' endings' terms (`terminal-*`, kept apart as well)

    def add(self, step: Step):
        self.session.update(step.terms)
        self.steps.setdefault(step.route_step, Counter()).update(step.terms)
        if not self.visits or self.visits[-1]['room'] != step.room:
            visit = sum(1 for v in self.visits if v['room'] == step.room) + 1
            self.visits.append({'room': step.room, 'visit': visit, 'start': step.start, 'family': step.family,
                                'terms': Counter()})
        self.visits[-1]['terms'].update(step.terms)
        if step.ending is not None:
            self.terminal.update({k: v for k, v in step.terms.items() if k.startswith('terminal')})

    @staticmethod
    def total(terms: Counter) -> float:
        return float(sum(terms.values()))

    def json(self) -> dict:
        return {'session': dict(self.session), 'session_total': self.total(self.session),
                'route_steps': [{'step': k, 'terms': dict(v), 'total': self.total(v)} for k, v in self.steps.items()],
                'visits': [{**{k: v for k, v in visit.items() if k != 'terms'}, 'terms': dict(visit['terms']),
                            'total': self.total(visit['terms'])} for visit in self.visits],
                'terminal': dict(self.terminal)}


class PlaySession:
    """A game played by hand and scored (module doc).  ``start_power_on`` or ``start_state``, then ``step(pad,
    pad2)`` once a frame; the panels read ``now()``, ``steps``, ``totals`` and ``marks``.  The game never waits on the
    scoring (``_native.RewardPlay``: a scorer's thread plays the same frames): a step comes back a few frames after it
    closed (``now()['behind']``); ``sync()`` waits for the scorer."""

    def __init__(self, route: str = DEFAULT_ROUTE, out: Path = PLAYED_DIR, network: bool = True,
                 states_dir: Optional[Path] = None):
        self.route, self.out = route, Path(out)
        self.game = _native.RewardPlay(route, states_dir=None if states_dir is None else str(states_dir),
                                       network=network)
        self.label = ''
        self.source: dict = {}
        self.steps: List[Step] = []
        self.totals = Totals()
        self.marks: List[Mark] = []
        self.marks_written = 0                  # the marks already appended to marks.md
        self.done: Optional[str] = None
        self.started = datetime.now()

    @property
    def hybrid(self) -> bool:
        """The route's tasks are the d2first families' own with the d3first rules and reward (docs §3)."""
        return self.route != REWARD_ROUTE

    @property
    def frames(self) -> int:
        return self.game.frames

    def start_power_on(self, name: str = emu.DEFAULT_NAME, second_quest: bool = False, delay: int = 0):
        """From console power on: ``name`` registered after ``delay`` idle frames on the file-select screen (0 for his
        game; a recorded run's own delay replays its game)."""
        name = check_name(name, second_quest)
        self.game.power_on(name, delay)
        self.label = f"{self.route}_{name.strip() or 'LINK'}"
        self.source = {'kind': 'power-on', 'name': name, 'delay': delay}

    def start_state(self, path: Path, step: Optional[int] = None, randomize: bool = False, seed: int = 0,
                    label: Optional[str] = None):
        """From a state file; its sidecar (``<state>.json``: route step and entry facts) when it has one."""
        path = Path(path)
        entry = None
        sidecar = path.with_suffix(SIDECAR)
        if sidecar.is_file():
            facts = json.loads(sidecar.read_text())
            if facts.get('route') == self.route and step is None:
                step = facts.get('route_step')
            entry = tuple(facts['entry']) if facts.get('entry') else None
        self.game.load(path.read_bytes(), step=step, entry=entry, randomize=randomize, seed=seed)
        self.label = label or f"{self.route}_{path.stem}"
        self.source = {'kind': 'state', 'path': str(path), 'step': step}

    def step(self, pad: int, pad2: int = 0) -> List[Step]:
        """One frame; the steps the scorer closed since the last call (added to the totals)."""
        reports = self.game.step(pad, pad2)
        if self.done is None and emu.ended(self.game.ram):
            self.done = emu.ENDED
        return [self._add(report) for report in reports]

    def _add(self, report: dict) -> Step:
        step = Step.of(report)
        self.steps.append(step)
        self.totals.add(step)
        return step

    def sync(self) -> List[Step]:
        """Waits for the scorer to score every frame played; the steps it closed meanwhile."""
        return [self._add(report) for report in self.game.sync()]

    def flush(self) -> List[Step]:
        """``sync``, then the open step closed (last)."""
        return [self._add(report) for report in self.game.flush()]

    def now(self) -> dict:
        return self.game.now()

    def mark(self, text: str) -> Mark:
        """A mark at this frame: the room and route step now, the last step closed (its label and terms)."""
        now = self.now()
        last = self.steps[-1] if self.steps else None
        mark = Mark(frame=self.frames, text=text.strip(), room=now['room'], route_step=now['route_step'],
                    family=now['family'], step=None if last is None else last.index,
                    action=None if last is None else last.action, terms={} if last is None else dict(last.terms),
                    when=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        self.marks.append(mark)
        return mark

    # ---- files
    def meta(self) -> dict:
        return replay.meta('human', [{'index': 0, 'name': 'human', 'family': 'reward-play'}], route=self.route,
                           human={'source': self.source, 'label': self.label},
                           reward_play={'route': self.route, 'hybrid': self.hybrid, 'reward_route': REWARD_ROUTE,
                                        'steps': [s.compact() for s in self.steps],
                                        'marks': [asdict(m) for m in self.marks],
                                        'fields': ['index', 'start', 'end', 'action', 'frames', 'flags', 'network',
                                                   'room', 'route_step', 'family', 'episode', 'total', 'ending']})

    def save(self, when: Optional[datetime] = None) -> Path:
        """The replay so far (the open step closed first), its summary and the marks: the replay's path."""
        self.flush()
        stamp = (when or datetime.now()).strftime('%y%m%d-%H%M%S')
        path = emu.unique_path(self.out, f"rp_{self.label}_{stamp}".replace(' ', '_'), replay.SUFFIX)
        ending = 'win' if self.done else 'unknown'
        path.write_bytes(self.game.replay(json.dumps(self.meta()), ending, 'game-completed' if self.done else ''))
        summary = self.summary(path)
        path.with_suffix('.summary.json').write_text(json.dumps(summary, indent=1))
        path.with_suffix('.md').write_text(summary_markdown(summary))
        if len(self.marks) > self.marks_written:
            with (self.out / MARKS_FILE).open('a') as marks:
                for mark in self.marks[self.marks_written:]:
                    marks.write(mark_line(mark, path.name) + '\n')
            self.marks_written = len(self.marks)
        return path

    def summary(self, path: Path) -> dict:
        return {'replay': path.name, 'route': self.route, 'hybrid': self.hybrid, 'source': self.source,
                'frames': self.frames, 'steps': len(self.steps), 'unscored_frames': self.now()['unscored'],
                'exact_steps': sum(s.exact for s in self.steps), 'masked_steps': sum(s.masked for s in self.steps),
                'totals': self.totals.json(), 'marks': [asdict(m) for m in self.marks]}

    def save_state(self, when: Optional[datetime] = None) -> Path:
        """The machine as a ``TFZSTATE`` file with its sidecar (route, route step, entry facts)."""
        data, step, entry = self.game.state_file()
        room = self.now()['room'] or 'title'
        stamp = (when or datetime.now()).strftime('%y%m%d-%H%M%S')
        path = emu.unique_path(self.out, f"rp_{room}_frame{self.frames}_{stamp}", emu.STATE_SUFFIX)
        path.write_bytes(data)
        path.with_suffix(SIDECAR).write_text(json.dumps({'route': self.route, 'route_step': step,
                                                         'entry': None if entry is None else list(entry)}))
        return path

    def load_state(self, path: Path):
        """A savestate of this tool loaded mid-session (recorded as a LOAD)."""
        path = Path(path)
        facts = json.loads(path.with_suffix(SIDECAR).read_text()) if path.with_suffix(SIDECAR).is_file() else {}
        step = facts.get('route_step') if facts.get('route') == self.route else None
        entry = tuple(facts['entry']) if facts.get('entry') else None
        self.flush()
        self.game.load_savestate(path.read_bytes(), step=step, entry=entry)

    def set_sound(self, on: bool, speed: float = 1.0) -> Optional[str]:
        return self.game.set_sound(on, speed)

    def set_mix(self, music: bool = True, effects: bool = True, heart_beep: bool = True):
        """What is heard: the songs, the sound effects, the low-hearts beep (an effect)."""
        self.game.set_mix(music=music, effects=effects, heart_beep=heart_beep)

    def screen(self):
        return self.game.screen()


def mark_line(mark: Mark, replay_name: str) -> str:
    """``- 2026-12-19 21:40:02 3x59 step 128 (darknut) frame 81234 after SWORD E: text [replay]``."""
    where = ' '.join(str(p) for p in (mark.room, f"step {mark.route_step}" if mark.route_step is not None else None,
                                      f"({mark.family})" if mark.family else None) if p)
    top = ', '.join(f"{k} {v:+.3f}" for k, v in sorted(mark.terms.items(), key=lambda kv: -abs(kv[1]))[:3])
    return (f"- {mark.when} {where} frame {mark.frame} after {mark.action or '-'}"
            f"{f' [{top}]' if top else ''}: {mark.text or '(no text)'} [{replay_name}]")


def summary_markdown(summary: dict) -> str:
    """The summary for people: the session's terms, the route steps and room visits by total, the marks."""
    totals = summary['totals']
    lines = [f"# Reward play {summary['replay']}", '',
             f"Route {summary['route']}{' (hybrid: d2first tasks, d3first reward)' if summary['hybrid'] else ''}; "
             f"{summary['frames']} frames, {summary['steps']} steps ({summary['exact_steps']} exact, "
             f"{summary['masked_steps']} masked), {summary['unscored_frames']} frames unscored.", '',
             f"## The session: {totals['session_total']:+.3f}", '', '| term | total |', '|---|---:|']
    lines += [f"| {k} | {v:+.3f} |" for k, v in sorted(totals['session'].items(), key=lambda kv: kv[1])]
    lines += ['', '## Route steps', '', '| step | total | largest terms |', '|---:|---:|---|']
    for row in totals['route_steps']:
        top = ', '.join(f"{k} {v:+.2f}" for k, v in sorted(row['terms'].items(), key=lambda kv: -abs(kv[1]))[:3])
        lines.append(f"| {row['step']} | {row['total']:+.3f} | {top} |")
    lines += ['', '## Room visits', '', '| room | visit | family | total |', '|---|---:|---|---:|']
    lines += [f"| {v['room']} | {v['visit']} | {v['family']} | {v['total']:+.3f} |" for v in totals['visits']]
    if summary['marks']:
        lines += ['', '## Marks', '']
        lines += [mark_line(Mark(**m), summary['replay']) for m in summary['marks']]
    return '\n'.join(lines) + '\n'


class Recording:
    """A saved reward-play replay opened again: the picture by ``_native.ReplayPlayer``, the steps and marks from
    META ``reward_play`` and the terms from REWARDS, by frame."""

    def __init__(self, path: Path):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.replay = _native.Replay(data)
        self.player = _native.ReplayPlayer(data)
        meta = self.replay.meta
        play = meta.get('reward_play')
        if not play:
            raise ValueError(f"{self.path.name} is no reward-play replay (no META reward_play)")
        self.route = play['route']
        self.hybrid = play.get('hybrid', False)
        by_end: Dict[int, Dict[str, float]] = {}
        for frame, term, value in self.replay.rewards():
            by_end.setdefault(frame, {})
            by_end[frame][term] = by_end[frame].get(term, 0.0) + float(value)
        fields = play['fields']
        self.steps: List[Step] = []
        for row in play['steps']:
            d = dict(zip(fields, row))
            net = d['network']
            flags = d['flags']
            self.steps.append(Step(index=d['index'], start=d['start'], end=d['end'], action=d['action'],
                                   frames=d['frames'], notes=[f for f in flags if f not in ('exact', 'near') + FLAGS],
                                   exact='exact' in flags, masked='masked' in flags, inside='inside' in flags,
                                   mismatch='mismatch' in flags, terms=by_end.get(d['end'], {}), total=d['total'],
                                   network=None if net is None else {'frames': net[0], 'total': net[1],
                                                                     'terms': list(net[2].items()),
                                                                     'same_end': 'same end' in flags},
                                   ending=d['ending'], error=None, family=d['family'], episode=d['episode'],
                                   route_step=d['route_step'], room=d['room'], health=0.0, max_health=0.0,
                                   would_grant=[]))
        self.marks = [Mark(**m) for m in play.get('marks', [])]
        self.totals = Totals()
        for step in self.steps:
            self.totals.add(step)
        self.ends = [step.end for step in self.steps]       # in order: steps close in turn

    @property
    def frames(self) -> int:
        return self.replay.frames

    def closed_by(self, frame: int) -> List[Step]:
        """The steps closed at or before input frame ``frame``."""
        return self.steps[:bisect.bisect_right(self.ends, frame)]
