"""``triforce plan``: the run plan's command line (``docs/run-plan.md`` §5; the module is ``triforce.runplan``).

    triforce plan new VERSION --agent A [--template default|none] [--doc PATH] [--title TEXT]
    triforce plan list | rename OLD NEW | close VERSION --as landed|abandoned | reopen VERSION --reason TEXT
    triforce plan migrate --agent A | backup [--to DIR]
    triforce plan phase add|edit|move|gate|remove ...
    triforce plan add PHASE "title" --agent A [--key K] [--owner O] [--estimate 3h] [--after ITEM...] [--closing]
                                              [--manual]
    triforce plan edit|move|start|stop|done|cancel|reopen-item|block|unblock|depend|undepend ITEM ... --agent A
    triforce plan link|unlink|ack ITEM ... --agent A ; note (ITEM | --phase P | --on-plan) TEXT --agent A
    triforce plan check-link ITEM --agent A [--answers N] ; settle --agent A [--job ID]
    triforce plan show [--all] | ready | blockers ITEM|--phase P | path ITEM|--phase P | mine --agent A | who
    triforce plan item ITEM | history [--since 24h] [--item ITEM] [--agent A] | export [--check] [--repo] [--create]

Type an item as its number (57) or key (teacher-ganon), or VERSION:57; never #57 unquoted (the shell drops it).
Every write needs --agent and runs only from the code that made the database (main's).  Exit 2: refused, nothing
changed (the message says what to run instead); exit 3: your own identical change was already made; exit 4: plan.db
can't be used (none yet, another schema, locked).  Every command takes --json.  This module imports neither
``triforce._native`` nor torch."""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import jobqueue as q
from . import runplan as rp

GROUPS_FILE = rp.code_root() / 'triforce' / 'groups.yaml'
UNIT_WAIT_SECONDS = 30.0
QUEUE_PATIENCE = 10.0
POLE_WIDTH = 128            # `path`'s long pole line wraps before a step that would pass this many characters
PHASE_ICON = {'empty': '∅', 'dropped': '✕', 'done': '✓', 'done_rests': '✓', 'active': '▶', 'open': '●',
              'waiting': '○'}
WRITES = {'new', 'rename', 'close', 'reopen', 'migrate', 'phase', 'add', 'edit', 'move', 'start', 'stop', 'done',
          'cancel', 'reopen-item', 'block', 'unblock', 'depend', 'undepend', 'link', 'unlink', 'ack', 'note',
          'settle'}


def say(text: str):
    print(f"triforce plan: {text}", file=sys.stderr)


def group_names() -> list:
    """The teacher groups of ``triforce/groups.yaml`` (its ``teachers:`` keys), for the template."""
    import yaml  # pylint: disable=import-outside-toplevel
    with open(GROUPS_FILE, encoding='utf-8') as file:
        return list((yaml.safe_load(file) or {}).get('teachers') or {})


def resolve_unit(unit: str) -> int:
    """A detached unit's job id (``jobqueue.unit_job``), waiting up to ``UNIT_WAIT_SECONDS`` for it to join."""
    deadline = time.monotonic() + UNIT_WAIT_SECONDS
    while True:
        job = q.unit_job(unit)
        if job is not None:
            return job
        if time.monotonic() >= deadline:
            raise rp.PlanError(f"unit {unit} has not joined the queue; link it with `--job ID` once it has, or queue "
                               f"with `triforce job run --detach --item ITEM`")
        time.sleep(0.5)


# ------------------------------------------------------------------------------------------------ the parser

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='triforce plan', description=__doc__.split('\n\n', maxsplit=1)[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='verb', required=True)

    def command(name: str, help_: str, write: bool = False) -> argparse.ArgumentParser:
        one = sub.add_parser(name, help=help_)
        one.add_argument('--json', action='store_true', help="print the result as JSON")
        one.add_argument('--plan', default=None, metavar='VERSION', help="the plan (default: the one active plan)")
        if write:
            one.add_argument('--agent', required=True, help="your name (the actor in the history)")
        return one

    new = command('new', "a plan for VERSION from the template", write=True)
    new.add_argument('version')
    new.add_argument('--template', choices=('default', 'none'), default='default')
    new.add_argument('--doc', default=None, help="the document it exports into (default: the version line's)")
    new.add_argument('--title', default=None)
    command('list', "every plan, its status and counts")
    rename = command('rename', "rename a plan (its document follows the new line unless --doc)", write=True)
    rename.add_argument('old')
    rename.add_argument('new')
    rename.add_argument('--doc', default=None)
    close = command('close', "close a plan as landed or abandoned", write=True)
    close.add_argument('version')
    close.add_argument('--as', dest='as_', required=True, choices=('landed', 'abandoned'))
    reopen = command('reopen', "reopen a closed plan", write=True)
    reopen.add_argument('version')
    reopen.add_argument('--reason', required=True)
    command('migrate', "take plan.db to this code's schema (the lead, from main, after the merge)", write=True)
    backup = command('backup', "a full copy of plan.db to /backup/triforce/plan/")
    backup.add_argument('--to', default=None, metavar='DIR')

    phase = sub.add_parser('phase', help="the phases: add, edit, move, gate, remove")
    psub = phase.add_subparsers(dest='phase_verb', required=True)

    def pcommand(name: str, help_: str) -> argparse.ArgumentParser:
        one = psub.add_parser(name, help=help_)
        one.add_argument('key')
        one.add_argument('--json', action='store_true')
        one.add_argument('--plan', default=None, metavar='VERSION')
        one.add_argument('--agent', required=True)
        return one

    padd = pcommand('add', "a phase, its gate stated")
    padd.add_argument('--title', required=True)
    padd.add_argument('--desc', default='')
    padd.add_argument('--on-phase', nargs='+', default=[], metavar='P')
    padd.add_argument('--on-item', nargs='+', default=[], metavar='ITEM')
    padd.add_argument('--no-gate', action='store_true')
    padd.add_argument('--before', default=None, metavar='P')
    padd.add_argument('--after', default=None, metavar='P')
    pedit = pcommand('edit', "a phase's key, title or description")
    pedit.add_argument('--key', dest='new_key', default=None)
    pedit.add_argument('--title', default=None)
    pedit.add_argument('--desc', default=None)
    pmove = pcommand('move', "a phase before or after another")
    pmove.add_argument('--before', default=None, metavar='P')
    pmove.add_argument('--after', default=None, metavar='P')
    pgate = pcommand('gate', "a phase's gate: phases and items it waits for")
    pgate.add_argument('--add-phase', nargs='+', default=[], metavar='P')
    pgate.add_argument('--add-item', nargs='+', default=[], metavar='ITEM')
    pgate.add_argument('--remove-phase', nargs='+', default=[], metavar='P')
    pgate.add_argument('--remove-item', nargs='+', default=[], metavar='ITEM')
    premove = pcommand('remove', "hide a phase")
    premove.add_argument('--reason', required=True)
    premove.add_argument('--move-items-to', default=None, metavar='P')
    premove.add_argument('--regate', action='store_true')
    premove.add_argument('--regate-to-phase', default=None, metavar='P')

    add = command('add', "a work item", write=True)
    add.add_argument('phase')
    add.add_argument('title')
    add.add_argument('--key', default=None)
    add.add_argument('--owner', default=None)
    add.add_argument('--desc', default='')
    add.add_argument('--estimate', default=None, metavar='DURATION')
    add.add_argument('--after', nargs='+', default=[], metavar='ITEM')
    add.add_argument('--closing', action='store_true')
    add.add_argument('--manual', action='store_true', help="never checked off by its jobs (results in, then done)")
    add.add_argument('--anyway', default=None, metavar='REASON')
    edit = command('edit', "an item's fields", write=True)
    edit.add_argument('item')
    edit.add_argument('--title', default=None)
    edit.add_argument('--desc', default=None)
    edit.add_argument('--key', default=None)
    edit.add_argument('--owner', default=None)
    edit.add_argument('--no-owner', action='store_true')
    edit.add_argument('--estimate', default=None, metavar='DURATION')
    edit.add_argument('--no-estimate', action='store_true')
    edit.add_argument('--closing', action='store_true')
    edit.add_argument('--not-closing', action='store_true')
    move = command('move', "an item to a phase (or within one)", write=True)
    move.add_argument('item')
    move.add_argument('--phase', required=True)
    move.add_argument('--before', default=None, metavar='ITEM')
    move.add_argument('--after', nargs='+', default=[], metavar='ITEM')
    move.add_argument('--anyway', default=None, metavar='REASON')
    start = command('start', "todo -> in progress", write=True)
    start.add_argument('item')
    start.add_argument('--owner', default=None)
    start.add_argument('--for', dest='for_', default=None, metavar='OWNER')
    start.add_argument('--job', type=int, default=None)
    start.add_argument('--unit', default=None)
    start.add_argument('--anyway', default=None, metavar='REASON')
    stop = command('stop', "in progress -> todo", write=True)
    stop.add_argument('item')
    stop.add_argument('--reason', required=True)
    stop.add_argument('--for', dest='for_', default=None, metavar='OWNER')
    stop.add_argument('--anyway', default=None, metavar='REASON')
    done = command('done', "in progress -> done", write=True)
    done.add_argument('item')
    done.add_argument('--note', required=True)
    done.add_argument('--for', dest='for_', default=None, metavar='OWNER')
    done.add_argument('--unstarted', action='store_true')
    done.add_argument('--anyway', default=None, metavar='REASON')
    cancel = command('cancel', "-> cancelled", write=True)
    cancel.add_argument('item')
    cancel.add_argument('--reason', required=True)
    cancel.add_argument('--for', dest='for_', default=None, metavar='OWNER')
    cancel.add_argument('--release', action='store_true')
    cancel.add_argument('--replace-with', default=None, metavar='ITEM')
    cancel.add_argument('--anyway', default=None, metavar='REASON')
    reopen_item = command('reopen-item', "done or cancelled -> todo", write=True)
    reopen_item.add_argument('item')
    reopen_item.add_argument('--reason', required=True)
    block = command('block', "hold an item: it waits on something outside the plan", write=True)
    block.add_argument('item')
    block.add_argument('--reason', required=True)
    unblock = command('unblock', "clear a hold", write=True)
    unblock.add_argument('item')
    unblock.add_argument('--note', default=None)
    depend = command('depend', "ITEM waits for other items", write=True)
    depend.add_argument('item')
    depend.add_argument('--on', nargs='+', required=True, metavar='ITEM')
    undepend = command('undepend', "remove dependencies", write=True)
    undepend.add_argument('item')
    undepend.add_argument('--on', nargs='+', required=True, metavar='ITEM')
    undepend.add_argument('--reason', required=True)
    link = command('link', "link jobs, branches, commits, documents", write=True)
    link.add_argument('item')
    for flag in ('--job', '--unit', '--branch', '--commit', '--doc', '--answers'):
        link.add_argument(flag, nargs='+', default=[], type=int if flag in ('--job', '--answers') else str)
    link.add_argument('--manual', action='store_true')
    unlink = command('unlink', "remove links (kept as history)", write=True)
    unlink.add_argument('item')
    for flag in ('--job', '--branch', '--commit', '--doc'):
        unlink.add_argument(flag, nargs='+', default=[], type=int if flag == '--job' else str)
    unlink.add_argument('--reason', required=True)
    ack = command('ack', "answer a failed or vanished job", write=True)
    ack.add_argument('item')
    ack.add_argument('--job', type=int, required=True)
    ack.add_argument('--note', required=True)
    note = command('note', "a note on an item, a phase or the plan", write=True)
    note.add_argument('target', nargs='+', metavar='ITEM TEXT | TEXT')
    note.add_argument('--phase', default=None)
    note.add_argument('--on-plan', action='store_true')
    check = command('check-link', "may a job link to ITEM? (what `triforce job run --item` asks)")
    check.add_argument('item')
    check.add_argument('--agent', required=True)
    check.add_argument('--answers', nargs='+', type=int, default=[])
    settle = command('settle', "store the items their jobs checked off", write=True)
    settle.add_argument('--job', type=int, default=None)

    show = command('show', "the phases with counts, then what runs, is ready, blocked, results in")
    show.add_argument('--all', action='store_true', help="every item under its phase")
    command('ready', "what can start now, by phase")
    for name, help_ in (('blockers', "what blocks ITEM or a phase, as a tree, with the frontier"),
                        ('path', "the long pole to ITEM or a phase, its time, its head and the last leg")):
        one = command(name, help_)
        one.add_argument('item', nargs='?')
        one.add_argument('--phase', default=None)
    mine = command('mine', "my items")
    mine.add_argument('--agent', required=True)
    command('who', "every agent: what it is doing; unplanned running jobs")
    item = command('item', "one item in full")
    item.add_argument('item')
    history = command('history', "the history")
    history.add_argument('--since', default=None, metavar='DURATION')
    history.add_argument('--item', default=None)
    history.add_argument('--agent', default=None)
    export = command('export', "write the plan into its version's document")
    export.add_argument('--check', action='store_true', help="exit 1 when the block differs from what export writes")
    export.add_argument('--repo', default=None, metavar='PATH')
    export.add_argument('--create', action='store_true')
    return parser


# ------------------------------------------------------------------------------------------------ helpers

class Context:
    """One command's connection and what it read."""

    def __init__(self, args):
        self.args = args
        self.con = rp.connect(check=args.verb != 'migrate', create=args.verb == 'new')
        self.plan = rp.plan_id(self.con, args.plan) if getattr(args, 'plan', None) else None
        self._rows = None
        self._read = False

    def item_plan(self, item) -> int:
        """The plan of ``item`` (its own when it is a number), else --plan, else the one active plan."""
        if item is not None:
            iid = rp.item_id(self.con, item, self.plan)
            return self.con.execute('SELECT plan FROM items WHERE id = ?', (iid,)).fetchone()[0]
        return self.plan if self.plan is not None else rp.plan_id(self.con)

    def rows(self, ids=()) -> Optional[dict]:
        if not self._read:
            states = rp.load_shown(self.con, [rp._version(self.con, self.plan)] if self.plan else [])
            self._rows = rp.read_linked_jobs(states, QUEUE_PATIENCE, ids=ids)
            self._read = True
            if self._rows is None:
                say("warning: the queue can't be read (locked past 10 s): nothing is derived from it")
        return self._rows

    def view(self, plan: int):
        states = rp.load_shown(self.con, [rp._version(self.con, plan)])
        state = next(state for state in states if state.plan['id'] == plan)
        rows = self.rows()
        active = rp.linked_job_ids([other for other in states if other.plan['status'] == 'active'])
        return rp.derive(state, rows, time.time(), active)


def _job_ids(args) -> list:
    jobs = list(getattr(args, 'job', None) or []) if isinstance(getattr(args, 'job', None), list) else (
        [args.job] if getattr(args, 'job', None) is not None else [])
    units = getattr(args, 'unit', None)
    for unit in ([units] if isinstance(units, str) else units or []):
        jobs.append(resolve_unit(unit))
    return jobs


def _warn_names(ctx: Context, *names: Optional[str]):
    known = rp.known_agents(ctx.con, ctx._rows)
    for name in names:
        if name:
            near = rp.near_agent(name, known)
            if near:
                say(f"warning: {name} is a new name; did you mean {near}?")


def _output(args, result: dict) -> int:
    if args.json:
        print(json.dumps(result, sort_keys=True, default=str))
    else:
        print(result.get('message', ''))
    return 0


# ------------------------------------------------------------------------------------------------ writes

def run_write(ctx: Context) -> dict:
    args, con = ctx.args, ctx.con
    verb = args.verb
    if verb not in ('new', 'migrate'):
        rp.check_writer(con)
    agent = args.agent
    if verb == 'new':
        rp.check_writer(con)
        groups = group_names() if args.template == 'default' else []
        return rp.new_plan(con, args.version, agent, args.template, groups, args.doc, args.title,
                           writer_root=rp.code_root())
    if verb == 'migrate':
        rp.check_writer(con)
        return rp.migrate(con, agent)
    if verb == 'rename':
        return rp.rename_plan(con, args.old, args.new, agent, args.doc)
    if verb == 'close':
        return rp.close_plan(con, args.version, agent, args.as_)
    if verb == 'reopen':
        return rp.reopen_plan(con, args.version, agent, args.reason)
    if verb == 'phase':
        return run_phase(ctx)
    jobs = _job_ids(args) if verb in ('start', 'link') else []
    rows = ctx.rows(jobs) if verb in ('start', 'stop', 'done', 'cancel', 'reopen-item', 'link', 'unlink', 'ack',
                                      'settle') else None
    settled = None
    if rows is not None and verb != 'settle':
        settled = rp.settle(con, agent, rows)
        for line in settled['items']:
            say(f"#{line} done: its jobs completed (settled)")
    if verb == 'settle':
        return rp.settle(con, agent, rows, ctx.plan, args.job)
    item = getattr(args, 'item', None)
    plan = ctx.plan
    _warn_names(ctx, agent, getattr(args, 'owner', None), getattr(args, 'for_', None))
    if verb == 'add':
        return rp.add_item(con, plan, args.phase, args.title, agent, key=args.key, owner=args.owner,
                           description=args.desc, estimate=args.estimate, after=args.after, closing=args.closing,
                           manual=args.manual, anyway=args.anyway)
    if verb == 'edit':
        if args.closing and args.not_closing:
            raise rp.PlanError("--closing or --not-closing")
        return rp.edit_item(con, item, agent, plan, title=args.title, description=args.desc,
                            key=rp.UNSET if args.key is None else args.key,
                            owner=None if args.no_owner else (rp.UNSET if args.owner is None else args.owner),
                            estimate=None if args.no_estimate else (rp.UNSET if args.estimate is None
                                                                    else args.estimate),
                            closing=True if args.closing else (False if args.not_closing else None))
    if verb == 'move':
        return rp.move_item(con, item, agent, args.phase, plan, before=args.before, after=args.after,
                            anyway=args.anyway)
    if verb == 'start':
        if len(jobs) > 1:
            raise rp.PlanError("one --job or --unit with start; link more with `link`")
        return rp.start(con, item, agent, plan, owner=args.owner, for_=args.for_, job=jobs[0] if jobs else None,
                        jobs=rows, anyway=args.anyway)
    if verb == 'stop':
        return rp.stop(con, item, agent, args.reason, plan, for_=args.for_, anyway=args.anyway, jobs=rows)
    if verb == 'done':
        return rp.done(con, item, agent, args.note, plan, for_=args.for_, unstarted=args.unstarted,
                       anyway=args.anyway, jobs=rows)
    if verb == 'cancel':
        return rp.cancel(con, item, agent, args.reason, plan, for_=args.for_, release=args.release,
                         replace_with=args.replace_with, anyway=args.anyway, jobs=rows)
    if verb == 'reopen-item':
        return rp.reopen_item(con, item, agent, args.reason, plan, jobs=rows)
    if verb == 'block':
        return rp.block(con, item, agent, args.reason, plan)
    if verb == 'unblock':
        return rp.unblock(con, item, agent, args.note, plan)
    if verb == 'depend':
        return rp.depend(con, item, args.on, agent, plan)
    if verb == 'undepend':
        return rp.undepend(con, item, args.on, agent, args.reason, plan)
    if verb == 'link':
        return rp.link(con, item, agent, plan, jobs=rows, job=jobs, branch=args.branch, commit=args.commit,
                       doc=args.doc, answers=args.answers, manual=args.manual)
    if verb == 'unlink':
        return rp.unlink(con, item, agent, args.reason, plan, job=args.job, branch=args.branch, commit=args.commit,
                         doc=args.doc, jobs=rows)
    if verb == 'ack':
        return rp.ack(con, item, agent, args.job, args.note, plan, jobs=rows)
    if verb == 'note':
        targets = sum(bool(flag) for flag in (args.phase, args.on_plan, len(args.target) == 2))
        if len(args.target) > 2 or targets != 1:
            raise rp.PlanError('one target: `note ITEM TEXT`, `note --phase P TEXT` or `note --on-plan TEXT`')
        if len(args.target) == 2:
            return rp.note(con, agent, args.target[1], plan, item=args.target[0])
        return rp.note(con, agent, args.target[0], plan, phase=args.phase)
    raise rp.PlanError(f"unknown command {verb}")


def run_phase(ctx: Context) -> dict:
    args, con = ctx.args, ctx.con
    plan = ctx.plan
    verb = args.phase_verb
    if verb == 'add':
        return rp.add_phase(con, plan, args.key, args.agent, args.title, args.on_phase, args.on_item, args.no_gate,
                            args.before, args.after, args.desc)
    if verb == 'edit':
        return rp.edit_phase(con, plan, args.key, args.agent, args.new_key, args.title, args.desc)
    if verb == 'move':
        return rp.move_phase(con, plan, args.key, args.agent, args.before, args.after)
    if verb == 'gate':
        return rp.gate_phase(con, plan, args.key, args.agent, args.add_phase, args.add_item, args.remove_phase,
                             args.remove_item)
    return rp.remove_phase(con, plan, args.key, args.agent, args.reason, args.move_items_to, args.regate,
                           args.regate_to_phase)


# ------------------------------------------------------------------------------------------------ reads

def render_tree(view, tree: dict, frontier: list) -> list:
    """``blockers``' lines (docs/run-plan.md §5): the root, then each unfinished prerequisite once, indented under
    what waits for it; a phase's end merged into the start line that waits for it; then the frontier."""
    lines = [tree['text']]

    def walk(node: dict, depth: int):
        for child in node['children']:
            if child['repeat']:
                continue
            ref = child['ref']
            if ref.get('node') == 'end' and node['ref'].get('node') == 'start':
                walk(child, depth)
                continue
            icon = '' if 'phase' in ref else rp.ICON[view.item_look[ref['item']]] + ' '
            lines.append('  ' * depth + icon + child['text'])
            walk(child, depth + 1)
    walk(tree, 1)
    if frontier:
        lines.append('can be worked on now to unblock it: ' + ', '.join(_frontier_word(view, ref) for ref in frontier))
    return lines


def _frontier_word(view, ref: dict) -> str:
    if 'phase' in ref:
        return f"phase {ref['phase'] if isinstance(ref['phase'], str) else view.state.phase(ref['phase'])['key']} " \
               f"(no items yet)"
    iid = ref['item']
    look = view.item_look[iid]
    if look in ('in_progress', 'queued', 'no_job'):
        word = ('results in' if view.results_in(iid) else 'queued' if look == 'queued'
                else 'in progress' if look == 'no_job' or view.rows is None else 'running')
    elif look == 'blocked':
        word = 'blocked: needs a person'
    else:
        word = look
    return f"#{iid} ({word})"


def path_lines(view, pole: dict, target: str) -> list:
    if not pole['left']:
        return [f"before {target}: nothing left; it can start"]
    lines = [f"before {target}: {pole['left']} item{'s' if pole['left'] != 1 else ''} left, {pole['eta_text']}"]
    parts = pole['text'].split(' → ')
    line = 'the long pole: '
    out = []
    for index, part in enumerate(parts):
        piece = part if index == 0 else f" → {part}"
        if len(line) + len(piece) > POLE_WIDTH and index:
            out.append(line)
            line = f"  → {part}"
        else:
            line += piece
    out.append(line)
    lines += out
    lines.append(f"the head: {pole['head_text']}")
    if pole['last_leg']:
        lines.append(f"the last leg: {pole['last_leg']['text']}")
    return lines


def item_line(view, iid: int) -> str:
    item = view.state.items[iid]
    marks = [mark['text'] for mark in view.marks[iid]]
    return (f"{rp.ICON[view.item_look[iid]]} {rp.label(item)} ({item['owner'] or '—'}) {view.state_phrase(iid)}"
            + (f"  [{'; '.join(marks)}]" if marks else ''))


def show_lines(view, all_items: bool) -> list:
    state = view.state
    counts = view.look_counts(state.items)
    lines = [f"plan {state.plan['version']} ({state.plan['status']}) · {len(state.items)} items: "
             + ' · '.join(f"{count} {rp.STATE_WORDS[name]}" for name, count in counts.items() if count)]
    if view.inconsistent:
        lines.append(f"!! {view.inconsistent}")
    if view.rows is None:
        lines.append("!! queue unreadable: nothing is derived from it")
    width = max((len(phase['key']) for phase in state.phases), default=4)
    for phase in state.phases:
        ids = [item['id'] for item in state.phase_items(phase['id'])]
        live = [iid for iid in ids if state.items[iid]['state'] != 'cancelled']
        pstate = view.phase_state[phase['id']]
        done_count = sum(1 for iid in live if view.item_state[iid] == 'done')
        tally = ' '.join(f"{rp.ICON[name]}{count}" for name, count in view.look_counts(ids).items()
                         if count and name not in ('done', 'cancelled'))
        unmet = view.graph.unfinished(('s', phase['id'])) if not view.graph.problems else []
        waiting = ('  waiting on ' + ', '.join(
            f"phase {state.phase(node[1])['key']}" if node[0] == 'e' else rp.label(state.items[node[1]])
            for node in unmet)) if unmet else ''
        lines.append(f"{phase['position']:>3} {PHASE_ICON[pstate]} {phase['key']:<{width}}  {phase['title'][:40]:<40} "
                     f"{pstate.replace('_', ', '):<11} {done_count}/{len(live)} done  {tally}{waiting}")
        if all_items:
            for iid in ids:
                lines.append(f"        {item_line(view, iid)}")
    lines.append('NOW')
    groups = (('running', [iid for iid in state.items if view.item_look[iid] == 'in_progress']),
              ('in progress, no job running', [iid for iid in state.items if view.item_look[iid] == 'no_job']),
              ('queued', [iid for iid in state.items if view.item_look[iid] == 'queued']),
              ('ready', [iid for iid in state.items if view.item_state[iid] == 'ready']),
              ('blocked', [iid for iid in state.items if view.item_state[iid] == 'blocked']),
              ('results in', [iid for iid in state.items if view.results_in(iid)]))
    for name, ids in groups:
        if not ids:
            lines.append(f"  {name}: none")
            continue
        lines.append(f"  {name}:")
        for iid in ids:
            lines.append(f"    {item_line(view, iid)}")
    for row in view.unplanned:
        ran = q.short(view.now - (row.get('admitted_ts') or view.now))
        lines.append(f"not in the plan: job #{row['id']} {row.get('name')} ({row.get('agent')}, running {ran})")
    return lines


def run_read(ctx: Context) -> int:
    args, con = ctx.args, ctx.con
    verb = args.verb
    if verb == 'list':
        plans = rp.list_plans(con)
        if args.json:
            print(json.dumps(plans, default=str))
            return 0
        for plan in plans:
            count = con.execute('SELECT state, count(*) FROM items WHERE plan = ? GROUP BY state',
                                (plan['id'],)).fetchall()
            print(f"{plan['version']:<10} {plan['status']:<9} "
                  + ', '.join(f"{row[1]} {row[0]}" for row in count) + f"  {plan['doc']}")
        if not plans:
            print("no plans yet: `triforce plan new VERSION --agent NAME`")
        return 0
    if verb == 'backup':
        path = rp.backup(con, Path(args.to) if args.to else None)
        return _output(args, {'ok': True, 'path': str(path), 'message': f"plan.db copied to {path}"})
    if verb == 'check-link':
        plan = ctx.item_plan(args.item)
        rows = ctx.rows() if args.answers else None
        return _output(args, rp.check_link(con, args.item, args.agent, ctx.plan, args.answers, rows))
    if verb == 'export':
        return run_export(ctx)
    item = getattr(args, 'item', None)
    if verb == 'history':
        plan = ctx.item_plan(args.item) if args.item else ctx.item_plan(None)
        since = None
        if args.since:
            seconds = q.seconds(args.since)
            if seconds is None:
                raise rp.PlanError(f"--since {args.since}: a duration, as 24h")
            since = time.time() - seconds
        events = rp.events(con, plan, since, rp.item_id(con, args.item, ctx.plan) if args.item else None, args.agent)
        if args.json:
            print(json.dumps(events, default=str))
            return 0
        for event in events:
            print(f"{rp._when(event['ts'])}  {rp.event_text(event)}")
        if not events and args.agent:
            near = rp.near_agent(args.agent, rp.known_agents(con))
            if near:
                print(f"no events by {args.agent}; did you mean {near}?")
        return 0
    plan = ctx.item_plan(item if verb in ('item', 'blockers', 'path') else None)
    view = ctx.view(plan)
    if verb == 'show':
        if args.json:
            print(json.dumps(rp.snapshot(view, rp.recent_events(con, plan)), default=str))
            return 0
        print('\n'.join(show_lines(view, args.all)))
        return 0
    if verb == 'ready':
        ready = view.ready()
        if args.json:
            print(json.dumps([{'phase': key, 'items': ids} for key, ids in ready]))
            return 0
        for key, ids in ready:
            print(f"{key}:")
            for iid in ids:
                print(f"  {item_line(view, iid)}")
        if not ready:
            print("nothing is ready")
        return 0
    if verb in ('blockers', 'path'):
        if (item is None) == (args.phase is None):
            raise rp.PlanError(f"{verb} ITEM or {verb} --phase P")
        iid = rp.item_id(con, item, plan) if item is not None else None
        target = f"phase {args.phase}" if args.phase else rp.label(view.state.items[iid])
        if verb == 'blockers':
            found = view.blockers(iid, args.phase)
            if args.json:
                print(json.dumps(rp.keyed(view, found), default=str))
                return 0
            print('\n'.join(render_tree(view, found['tree'], found['frontier'])))
            return 0
        pole = view.long_pole(iid, args.phase)
        if args.json:
            print(json.dumps(rp.keyed(view, pole), default=str))
            return 0
        print('\n'.join(path_lines(view, pole, target)))
        return 0
    if verb == 'mine':
        return run_mine(ctx, view)
    if verb == 'who':
        who = view.who()
        if args.json:
            print(json.dumps(who))
            return 0
        for entry in who:
            print(f"{entry['agent']}:")
            for iid in entry['items']:
                print(f"  {item_line(view, iid)}")
            for number in entry['unplanned']:
                row = view.rows[number]
                print(f"  job #{number} {row.get('name')} running {q.short(view.now - (row.get('admitted_ts') or view.now))}"
                      f" (not in the plan)")
        if not who:
            print("nobody has an item in progress or blocked")
        return 0
    if verb == 'item':
        return run_item(ctx, view, rp.item_id(con, item, plan))
    raise rp.PlanError(f"unknown command {verb}")


def run_mine(ctx: Context, view) -> int:
    args = ctx.args
    state = view.state
    mine = [iid for iid, item in state.items.items() if item['owner'] == args.agent]
    groups = {'in progress': [iid for iid in mine if view.item_state[iid] == 'in_progress' and not view.results_in(iid)],
              'blocked': [iid for iid in mine if view.item_state[iid] == 'blocked'],
              'results in: read and check off': [iid for iid in mine if view.results_in(iid)],
              'out of order': [iid for iid in mine if any(mark['mark'] == 'out_of_order' for mark in view.marks[iid])],
              'ready': [iid for iid in mine if view.item_state[iid] == 'ready']}
    if args.json:
        print(json.dumps(groups))
        return 0
    if not any(groups.values()):
        near = rp.near_agent(args.agent, rp.known_agents(ctx.con, view.rows))
        print(f"no items for {args.agent}" + (f"; did you mean {near}?" if near else ''))
        return 0
    for name, ids in groups.items():
        if ids:
            print(f"{name}:")
            for iid in ids:
                print(f"  {item_line(view, iid)}")
    return 0


def run_item(ctx: Context, view, iid: int) -> int:
    con = ctx.con
    snap = rp.snapshot(view, rp.recent_events(con, view.state.plan['id'], per_item=1000))
    data = next(entry for entry in snap['items'] if entry['id'] == iid)
    if ctx.args.json:
        print(json.dumps(data, default=str))
        return 0
    item = view.state.items[iid]
    print(f"{rp.label(item)}" + (f" ({item['key']})" if item['key'] else ''))
    print(f"  {rp.STATE_WORDS[data['state']]} · stored {item['state']} · phase {data['phase']} · owner "
          f"{item['owner'] or '—'}" + (f" · estimate {rp.dur(item['estimate'])}" if item['estimate'] else '')
          + (' · closing' if item['closing'] else '') + (' · manual' if item['manual'] else ''))
    if item['description']:
        print(f"  {item['description']}")
    for mark in data['marks']:
        print(f"  mark: {mark['text']}")
    if data['blocked_text']:
        print(f"  blocked: {data['blocked_text']}")
    if item['done_note']:
        print(f"  done note: {item['done_note']}")
    if item['cancel_reason']:
        print(f"  cancelled: {item['cancel_reason']}")
    for job in data['jobs']:
        print(f"  job #{job['job']} {job['name']}: {job['tags'] or job['status']}"
              + (' (an earlier round)' if not job['current'] else '') + (' answered' if job['answered'] else '')
              + (' removed' if job['removed'] else '') + (f" · {job['failure']}" if job['failure'] else ''))
    for entry in data['links']:
        print(f"  {entry['kind']} {entry['value']}" + (' (removed)' if entry['removed'] else ''))
    found = view.blockers(iid)
    print('  blockers:')
    for line in render_tree(view, found['tree'], found['frontier'])[1:] or ['nothing']:
        print(f"    {line}")
    needed = [f"#{entry['ref']['item']}" if 'item' in entry['ref'] else
              f"phase {view.state.phase(entry['ref']['phase'])['key']} {'start' if entry['ref']['node'] == 'start' else 'end'}"
              for entry in view.needed_by(iid)]
    print(f"  needed by: {', '.join(needed) or 'nothing'}")
    print('  history:')
    for event in data['events']:
        print(f"    {rp._when(event['ts'])}  {event['text']}")
    return 0


def run_export(ctx: Context) -> int:
    args, con = ctx.args, ctx.con
    plan = ctx.item_plan(None)
    if not args.check and rp.writer(con) is not None:
        try:
            rp.check_writer(con)
            rows = ctx.rows()
            if rows is not None:
                rp.settle(con, 'export', rows, plan)
        except rp.PlanError:
            pass
    state = rp.load(con, plan)
    block = rp.export_block(state, rp.events(con, plan))
    repo = Path(args.repo) if args.repo else _git_root(Path.cwd())
    path = repo / state.plan['doc']
    if not path.exists():
        if args.check:
            print(f"{path} does not exist")
            return 1
        if not args.create:
            raise rp.PlanError(f"create {state.plan['doc']} first, or pass --create")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {state.plan['version']}\n\n", encoding='utf-8')
    text = path.read_text(encoding='utf-8')
    new, how = rp.place_block(text, block, [state.plan['version'], *reversed(state.former)])
    if args.check:
        same = new == text
        _output(args, {'ok': same, 'message': f"{path}: {'up to date' if same else 'differs from what export writes'}"})
        return 0 if same else 1
    path.write_text(new, encoding='utf-8')
    return _output(args, {'ok': True, 'path': str(path),
                          'message': f"plan {state.plan['version']} exported into {path} ({how})"})


def _git_root(cwd: Path) -> Path:
    out = subprocess.run(['git', '-C', str(cwd), 'rev-parse', '--show-toplevel'], capture_output=True, text=True,
                         check=False)
    if out.returncode != 0:
        raise rp.PlanError(f"{cwd} is not in a git checkout: --repo PATH")
    return Path(out.stdout.strip())


# ------------------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        ctx = Context(args)
        try:
            if args.verb in WRITES:
                return _output(args, run_write(ctx))
            return run_read(ctx)
        finally:
            ctx.con.close()
    except rp.Unavailable as error:
        print(f"triforce plan: unavailable: {error}", file=sys.stderr)
        return 4
    except sqlite3.OperationalError as error:
        if not q.locked(error):
            raise
        print(f"triforce plan: unavailable: plan.db is locked ({error}); try again", file=sys.stderr)
        return 4
    except rp.AlreadySo as error:
        if getattr(args, 'json', False):
            print(json.dumps({'ok': False, 'already': True, 'message': str(error)}))
        else:
            print(f"triforce plan: already so: {error}")
        return 3
    except rp.PlanError as error:
        if getattr(args, 'json', False):
            print(json.dumps({'ok': False, 'error': str(error)}))
        print(f"triforce plan: error: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
