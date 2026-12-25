"""``python -m triforce.lab.teacher VERB``: judging a generation's teachers (docs/lab.md "Judging a teacher").

    play CKPT --harvest SNAP --out DIR [--episodes N] [--seed S] [--doors 7_0d,..] [--skip-doors ..] [--families ..]
         [--replays] [--ref NAME=DIR|NAME=games:FILE ...]         a run or checkpoint from the arrivals (a job)
    games SNAP --out FILE                                         the games' own visits of the arrivals (a job)
    table DIR [--ref ...] [--only-flags]                          wins, deaths, p50, p90, hits by door, ± differences
    sweep RUN --harvest SNAP --out DIR [--last K | --its N,N] [--episodes N] [--seed S]     (a job)
    sweep --read DIR [--ref ...]                                  the checkpoints side by side and the pick
    confirm DIR --seed S [--episodes N] [--against LABEL,..]      the pick again on fresh seeds (a job; --read: no play)
    bombs [LABEL=]DIR ... [--scan]                                wall and weapon bombs, spoiled, charged swings
    bombs --games OUT.jsonl DIR|LIST ... --scan [--sample N] [--limit N] [--skip FILE ...]     whole games (a job)
    bombs --games SCAN.jsonl ... [--name LABEL] [--top N]         spoiled bombs a game and a win, by room
    drops [LABEL=]DIR ... [--rooms 7x1c]                          heart, fairy and bomb drops taken in winning visits
    waits DIR [--ref ...]                                         WAIT in frames by door
    slots NAME=DIR ... [--confirm NAME=DIR ...]                   several runs of one teacher: the team's slots
    launch PLAN.yaml [--run] [--only TEACHER]                     the lanes and every queue command; --run queues them
    ledger DIR --slot NAME [--ref ...] [--exit DIR ...]           a ledger row drafted in Markdown

CKPT and RUN: a store run ``FAMILY/RUN``, ``FAMILY/RUN@itN``, a sealed ``FAMILY/RUN-itNNNNNN``, a run dir or a
``ckpt.pt``.  DIR: a read's folder (several joined by commas, or a glob).  The verbs that play, scan or read replays
are queue jobs (``triforce job run --timeout ... -- .venv/bin/python -m triforce.lab.teacher ...``); the others read
what is on disk and finish in seconds.  Exit 2: a refusal, with why."""

import argparse
import json
import sys
from pathlib import Path

from . import launch as launching
from . import gamebombs, ledger, play, reads, records, slots, sweep, tables


def _list(text) -> list:
    return [part.strip() for part in (text or '').split(',') if part.strip()]


def _emit(args, text: str, data=None):
    print(text)
    if getattr(args, 'md', None):
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text + '\n', encoding='utf-8')
    if getattr(args, 'json', None) and data is not None:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(data, indent=1, default=str), encoding='utf-8')


def _narrow(read: records.Read, args) -> records.Read:
    return read.only(_list(getattr(args, 'doors', None)), _list(getattr(args, 'skip_doors', None)),
                     _list(getattr(args, 'families', None)))


def _columns(args, candidate: records.Read) -> tuple[list, list]:
    """(the reference columns, notes) of ``--ref``."""
    references, notes = [], []
    for text in args.ref or []:
        column, said = records.load_column(text, candidate)
        references.append(_narrow(column, args))
        notes += said
    return references, notes


def _table(args, source, name=None) -> tuple[records.Read, list, dict]:
    candidate = _narrow(records.load(source, name), args)
    if not candidate.rows:
        raise records.ReadError(f"{source}: no episode is left (--doors, --skip-doors, --families)")
    references, notes = _columns(args, candidate)
    return candidate, references, tables.table(candidate, references, notes=notes)


def _teacher(text: str) -> dict:
    from ..teacher_check import resolve_teacher  # pylint: disable=import-outside-toplevel
    return resolve_teacher(text)


def _log(text: str):
    print(text, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ the verbs

def cmd_play(args) -> int:
    from ...jobs import require_job  # pylint: disable=import-outside-toplevel
    require_job()
    play.play(_teacher(args.checkpoint), args.harvest, args.out, _list(args.families) or None,
              _list(args.doors) or None, _list(args.skip_doors) or None, args.episodes, args.seed, args.replays,
              args.parallel, args.act, args.route, _log, args.limit)
    args.doors = args.skip_doors = args.families = None     # the read is already narrowed
    _, _, found = _table(args, args.out)
    Path(args.out, 'table.md').write_text(tables.markdown(found) + '\n', encoding='utf-8')
    Path(args.out, 'table.json').write_text(json.dumps(found, indent=1, default=str), encoding='utf-8')
    print(tables.markdown(found).split('\n\n| step')[0])
    return 0


def cmd_games(args) -> int:
    from ...jobs import require_job  # pylint: disable=import-outside-toplevel
    require_job()
    play.games(args.harvest, args.out, args.procs, _log)
    return 0


def cmd_table(args) -> int:
    _, _, found = _table(args, args.read, args.name)
    _emit(args, tables.markdown(found, args.only_flags), found)
    return 0


def _sweep_read(args, folder: Path) -> tuple[dict, dict]:
    candidates = {name: _narrow(read, args) for name, read in sweep.load(folder, _list(args.only) or None).items()}
    first = next(iter(candidates.values()))
    references, notes = _columns(args, first)
    found = sweep.sweep(candidates, references)
    found['notes'] += notes
    return candidates, found


def cmd_sweep(args) -> int:
    if args.read:
        _, found = _sweep_read(args, Path(args.read))
        _emit(args, sweep.markdown(found), found)
        return 0
    if not args.run or not args.harvest or not args.out:
        raise SystemExit("sweep: name RUN, --harvest and --out (or --read DIR)")
    from ...jobs import require_job  # pylint: disable=import-outside-toplevel
    require_job()
    teacher = _teacher(args.run)
    iterations = [int(i) for i in _list(args.its)] or None
    for label, checkpoint in sweep.checkpoints(Path(teacher['run_dir']), iterations, None if args.all else args.last,
                                               not args.no_final):
        name = args.run if label == 'final' else f"{args.run.split('@')[0]}@it{int(label[2:])}"
        play.play({'name': name, 'checkpoint': str(checkpoint), 'run_dir': teacher['run_dir']}, args.harvest,
                  Path(args.out) / label, _list(args.families) or None, _list(args.doors) or None,
                  _list(args.skip_doors) or None, args.episodes, args.seed, False, args.parallel, args.act,
                  args.route, _log, args.limit)
    args.doors = args.skip_doors = args.families = None
    _, found = _sweep_read(args, Path(args.out))
    Path(args.out, 'sweep.md').write_text(sweep.markdown(found) + '\n', encoding='utf-8')
    Path(args.out, 'sweep.json').write_text(json.dumps(found, indent=1, default=str), encoding='utf-8')
    print(sweep.markdown(found))
    return 0


def _replay_facts(read: records.Read) -> dict:
    """How to play a candidate's read again: its checkpoint, run, harvest and what was asked of it."""
    fact = read.facts[0]
    checkpoint = fact.get('checkpoint')
    if not checkpoint or not Path(checkpoint).is_file():
        raise sweep.SweepError(f"{read.name}: its checkpoint is not on record or gone ({checkpoint})")
    from ..health import locate  # pylint: disable=import-outside-toplevel
    asked = fact.get('asked') or {}
    families = asked.get('families') or sorted({row['family'] for row in read.rows})
    doors = asked.get('doors') if 'asked' in fact else sorted({row['door'] for row in read.rows})
    return {'teacher': {'name': fact.get('teacher') or str(checkpoint), 'checkpoint': str(checkpoint),
                        'run_dir': str(fact.get('run_dir') or locate(checkpoint)[0])},
            'harvest': (fact.get('harvest') or {}).get('path'), 'families': families, 'doors': doors,
            'skip': asked.get('skip_doors'), 'act': fact.get('act'), 'limit': asked.get('limit')}


def cmd_confirm(args) -> int:
    folder = Path(args.sweep)
    candidates = sweep.load(folder)
    picked = args.pick or sweep.sweep(candidates)['pick']
    pick = picked['pick'] if isinstance(picked, dict) else picked
    if pick not in candidates:
        raise sweep.SweepError(f"--pick {pick}: no such candidate ({', '.join(candidates)})")
    fresh_dir = folder / sweep.CONFIRM
    if not args.read:
        if args.seed is None:
            raise SystemExit("confirm: --seed, a block of seeds the sweep did not play")
        others = _list(args.against) or (picked['level'] if isinstance(picked, dict) else [])
        if 'final' in candidates and 'final' not in others and pick != 'final':
            others.append('final')
        if not others:
            ranked = sorted((n for n in candidates if n != pick), key=lambda n: tables.points(candidates[n].rows))
            others = ranked[:1]
        used = set().union(*(read.seeds() for read in candidates.values()))
        families = {row['family'] for row in candidates[pick].rows}
        span = args.episodes * max(len({row['state'] for row in candidates[pick].rows if row['family'] == family})
                                   for family in families)
        if used and args.seed <= max(used) and args.seed + span > min(used):
            raise sweep.SweepError(f"--seed {args.seed} (about {span:,} seeds from it) overlaps the seeds the sweep "
                                   f"played ({min(used)}-{max(used)}): a pick is confirmed on seeds that played no "
                                   f"part in choosing it")
        from ...jobs import require_job  # pylint: disable=import-outside-toplevel
        require_job()
        for name in [pick] + [n for n in others if n != pick]:
            if name not in candidates:
                raise sweep.SweepError(f"--against {name}: no such candidate ({', '.join(candidates)})")
            again = _replay_facts(candidates[name])
            harvest = args.harvest or again['harvest']
            if not harvest:
                raise sweep.SweepError(f"{name}: its read does not name its harvest; give --harvest")
            play.play(again['teacher'], harvest, fresh_dir / name, again['families'], again['doors'], again['skip'],
                      args.episodes, args.seed, args.replays, args.parallel, again['act'], args.route, _log,
                      args.limit or again['limit'])
    fresh = sweep.load(fresh_dir)
    found = sweep.confirm(pick, fresh, candidates)
    text = sweep.confirm_markdown(found)
    (fresh_dir / 'confirm.md').write_text(text + '\n', encoding='utf-8')
    (fresh_dir / 'confirm.json').write_text(json.dumps(found, indent=1, default=str), encoding='utf-8')
    _emit(args, text, found)
    return 0


def _bomb_column(text: str) -> tuple[str, dict]:
    """``[LABEL=]DIR`` (a read with ``bombs.json``) or ``LABEL=BOMBS.json[:READDIR]`` (2.0.6.0's files); a LABEL
    ``RUN:READ`` groups a run's reads for the habit's spread (``reads.habit``)."""
    name, source = records.parse_named(text)
    bombs_file, _, read_dir = source.partition(':')
    by_replay = reads.load_scan(Path(bombs_file))['bombs']
    column = {'bombs': [bomb for bombs in by_replay.values() for bomb in bombs], 'by_replay': by_replay}
    if Path(bombs_file).is_dir():
        return name, {**column, 'rows': records.load(bombs_file, name).rows, 'folder': bombs_file}
    return name, {**column, 'rows': records.load(read_dir, name).rows if read_dir else None, 'folder': None}


def cmd_bombs(args) -> int:
    if args.scan:
        from ...jobs import require_job  # pylint: disable=import-outside-toplevel
        require_job()
    if args.games:
        if args.scan:
            if len(args.columns) < 2:
                raise SystemExit("bombs --games --scan: OUT.jsonl, then the folders or lists of the games' replays")
            return 1 if gamebombs.scan(Path(args.columns[0]), args.columns[1:], args.sample, args.sample_seed,
                                       args.skip, args.limit, args.procs, _log) else 0
        _emit(args, gamebombs.report(gamebombs.load_games(args.columns),
                                     args.name or ', '.join(Path(f).stem for f in args.columns), args.top))
        return 0
    if args.scan:
        for text in args.columns:
            folder = Path(records.parse_named(text)[1])
            reads.scan(folder / 'replays', folder / reads.BOMBS, args.procs, _log)
    columns = dict(_bomb_column(text) for text in args.columns)
    _emit(args, reads.bomb_tables(columns, 2 if args.seeds else 3))
    return 0


def cmd_drops(args) -> int:
    columns = {}
    for text in args.columns:
        name, source = records.parse_named(text)
        columns[name] = records.load(source, name).rows
    _emit(args, reads.drops_table(columns, _list(args.rooms) or None))
    return 0


def cmd_waits(args) -> int:
    candidate = _narrow(records.load(args.read, args.name), args)
    references, _ = _columns(args, candidate)
    found = reads.waits(candidate, references)
    _emit(args, reads.waits_table(found, args.only_flags), found)
    return 0


def cmd_slots(args) -> int:
    def named(texts) -> dict:
        found = {}
        for text in texts:
            name, source = records.parse_named(text)
            found[name] = _narrow(records.load(source, name), args)
        return found
    candidates = named(args.candidates)
    if len(candidates) < 2:
        raise records.ReadError("slots: at least two runs of the teacher (NAME=DIR NAME=DIR)")
    choice = slots.choose(candidates)
    confirmed = None
    if args.confirm:
        confirmed = slots.confirm(choice, named(args.confirm), candidates)
    printable = lambda found: {**found, 'rooms': {f"{f}[{r}]": v for (f, r), v in found['rooms'].items()}}  # noqa: E731
    data = {'choice': printable(choice)}
    if confirmed:
        data['confirmed'] = {**confirmed, 'choice': printable(confirmed['choice'])}
    _emit(args, slots.markdown(choice, candidates, confirmed, args.route), data)
    return 0


def cmd_launch(args) -> int:
    config = launching.load(args.plan)
    peaks = launching.read_peaks()
    if args.run:
        launching.run(config, peaks, args.only, print)
        print(f"queued: {Path(config['out']) / launching.QUEUED}")
        return 0
    lane_last = launching.last_trainings(launching.read_queued(Path(config['out']) / launching.QUEUED))
    print(launching.commands(config, launching.plan(config, peaks, args.only, lane_last)), end='')
    return 0


def cmd_ledger(args) -> int:
    candidate, references, found = _table(args, args.read, args.name)
    run = args.run or ', '.join(dict.fromkeys(str(f.get('teacher')) for f in candidate.facts))
    bombs = {}
    for folder in candidate.paths:
        if (Path(folder) / reads.BOMBS).is_file():
            bombs.setdefault(candidate.name, {'bombs': [], 'rows': candidate.rows})['bombs'] += reads.load_bombs(
                Path(folder))
    for text in args.bombs or []:
        name, column = _bomb_column(text)
        bombs[name] = column
    played = [ref for ref in references if ref.kind == 'read']
    drops = {side.name: side.rows for side in [candidate] + played}
    print(ledger.draft(ledger.row(args.slot, run, found, args.state, bombs or None, drops,
                                  reads.waits(candidate, played), args.exit or None)), end='')
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog='python -m triforce.lab.teacher', description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = top.add_subparsers(dest='verb', required=True)

    def narrowing(p):
        p.add_argument('--doors', help="only doors beginning with one of these (7_0d,1_45w)")
        p.add_argument('--skip-doors', help="without doors beginning with one of these (5_05)")
        p.add_argument('--families', help="only these families")

    def columns(p):
        p.add_argument('--ref', action='append', metavar='NAME=SOURCE',
                       help="a reference column: NAME=DIR (another read) or NAME=games:FILE (the games' own visits)")

    def playing(p):
        p.add_argument('--episodes', type=int, default=1, help="runs of each arrival")
        p.add_argument('--parallel', type=int, default=8)
        p.add_argument('--act', help="act mode (default the team's)")
        p.add_argument('--route', default='d3first')
        p.add_argument('--limit', type=int, metavar='N', help="only the first N arrivals of each door (a smoke)")

    def output(p):
        p.add_argument('--md', help="write the Markdown here too")
        p.add_argument('--json', help="write the numbers here")

    p = verbs.add_parser('play', help="play a run or checkpoint from a harvest snapshot's arrivals (a job)")
    p.add_argument('checkpoint')
    p.add_argument('--harvest', required=True, help="the harvest snapshot (its name in the store, or a folder)")
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seed', type=int, default=play.SEED)
    p.add_argument('--replays', action='store_true', help="record every episode (the bomb read needs them)")
    narrowing(p), columns(p), playing(p)
    p.set_defaults(func=cmd_play)

    p = verbs.add_parser('games', help="the games' own visits of a snapshot's arrivals (a job)")
    p.add_argument('harvest')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--procs', type=int, default=8)
    p.set_defaults(func=cmd_games)

    p = verbs.add_parser('table', help="a read by door against named references")
    p.add_argument('read')
    p.add_argument('--name', help="the candidate column's name (default its folder's)")
    p.add_argument('--only-flags', action='store_true')
    narrowing(p), columns(p), output(p)
    p.set_defaults(func=cmd_table)

    p = verbs.add_parser('sweep', help="a run's checkpoints from the arrivals (a job), or --read DIR")
    p.add_argument('run', nargs='?')
    p.add_argument('--read', help="read a sweep's folder (no play)")
    p.add_argument('--harvest')
    p.add_argument('--out', type=Path)
    p.add_argument('--last', type=int, default=4, help="the run's last K numbered checkpoints (default 4)")
    p.add_argument('--its', help="these iterations (1710,1824)")
    p.add_argument('--all', action='store_true', help="every numbered checkpoint")
    p.add_argument('--no-final', action='store_true', help="without the run's final ckpt.pt")
    p.add_argument('--only', help="with --read: only these candidates")
    p.add_argument('--seed', type=int, default=play.SEED)
    narrowing(p), columns(p), playing(p), output(p)
    p.set_defaults(func=cmd_sweep)

    p = verbs.add_parser('confirm', help="a sweep's pick again on fresh seeds (a job; --read: no play)")
    p.add_argument('sweep', help="the sweep's folder")
    p.add_argument('--seed', type=int, help="the first fresh seed (a block the sweep did not play)")
    p.add_argument('--pick', help="the candidate to confirm (default the sweep's pick)")
    p.add_argument('--against', help="the candidates it is weighed against (default: those level with it, the final)")
    p.add_argument('--harvest', help="the snapshot (default the sweep's reads')")
    p.add_argument('--replays', action='store_true')
    p.add_argument('--read', action='store_true', help="read DIR/confirm as it is")
    playing(p), output(p)
    p.set_defaults(func=cmd_confirm)

    p = verbs.add_parser('bombs', help="the bomb read of reads played with --replays")
    p.add_argument('columns', nargs='+', metavar='[RUN:READ=]DIR',
                   help="a read's folder; RUN:READ=DIR groups a run's reads (three late checkpoints on the same "
                        "seeds) so its checkpoint-to-checkpoint spread stands beside every comparison of runs")
    p.add_argument('--scan', action='store_true', help="judge the replays' bombs first (a job), into DIR/bombs.json")
    p.add_argument('--seeds', action='store_true',
                   help="a group's reads are runs of other training seeds, not checkpoints: two a group are enough")
    p.add_argument('--procs', type=int, default=12)
    p.add_argument('--games', action='store_true',
                   help="whole games (triforce.lab.teacher.gamebombs). With --scan: OUT.jsonl, then folders or lists "
                        "of their replays; a line a game is appended and a game already scanned is skipped. "
                        "Without: the tables of the scan files named")
    p.add_argument('--sample', type=int, default=None, help="--games --scan: a random N of the games")
    p.add_argument('--sample-seed', type=int, default=gamebombs.SEED)
    p.add_argument('--skip', nargs='*', default=None, help="--games --scan: games in these scans are not scanned again")
    p.add_argument('--limit', type=int, default=None, help="--games --scan: at most N games this call")
    p.add_argument('--name', default=None, help="--games: the tables' title")
    p.add_argument('--top', type=int, default=10, help="--games: the rooms shown")
    output(p)
    p.set_defaults(func=cmd_bombs)

    p = verbs.add_parser('drops', help="drops taken in winning visits, by room")
    p.add_argument('columns', nargs='+', metavar='[LABEL=]DIR')
    p.add_argument('--rooms', help="only these rooms (7x1c,5x24)")
    output(p)
    p.set_defaults(func=cmd_drops)

    p = verbs.add_parser('waits', help="WAIT in frames by door")
    p.add_argument('read')
    p.add_argument('--name')
    p.add_argument('--only-flags', action='store_true')
    narrowing(p), columns(p), output(p)
    p.set_defaults(func=cmd_waits)

    p = verbs.add_parser('slots', help="several runs of one teacher: its slots by family and by room")
    p.add_argument('candidates', nargs='+', metavar='NAME=DIR')
    p.add_argument('--confirm', nargs='+', metavar='NAME=DIR', help="the same runs on a second block of seeds")
    p.add_argument('--route', default='d3first')
    narrowing(p), output(p)
    p.set_defaults(func=cmd_slots)

    p = verbs.add_parser('launch', help="the launch plan: lanes by GPU memory, reads chained behind trainings")
    p.add_argument('plan')
    p.add_argument('--run', action='store_true', help="queue the jobs (default: print the commands)")
    p.add_argument('--only', metavar='TEACHER', help="one teacher of the plan (a fire job's call, or a relaunch)")
    p.set_defaults(func=cmd_launch)

    p = verbs.add_parser('ledger', help="a ledger row drafted in Markdown")
    p.add_argument('read')
    p.add_argument('--slot', required=True, help="the row's teacher (walkers, `+@darknut-5x05=`)")
    p.add_argument('--name')
    p.add_argument('--run', help="the checkpoint as the row names it (default the read's)")
    p.add_argument('--state', default='proposed')
    p.add_argument('--exit', nargs='*', metavar='DIR', help="exit-check folders (check.json)")
    p.add_argument('--bombs', action='append', metavar='LABEL=SOURCE', help="another column of the bomb read")
    narrowing(p), columns(p)
    p.set_defaults(func=cmd_ledger)
    return top


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (records.ReadError, sweep.SweepError, play.PlayError, launching.PlanError, FileNotFoundError) as error:
        print(f"teacher {args.verb}: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
