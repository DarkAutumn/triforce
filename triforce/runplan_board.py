"""The Run plan tab's phase board, laid out without a screen (``docs/run-plan.md`` §6), and the one table of how
every state and mark is told apart (its icon and its colour), which the training GUI's window and its web view both
draw from.

``board_layout(plan, width)`` takes one plan of ``triforce.runplan``'s snapshot document (its ``PLAN`` dict) and
returns rectangles and connector paths: a column a phase in the plan's order (a done or dropped phase folded to its
head), the item cards in each, a "N cancelled" fold line, and the connectors drawn: the gates between column heads,
the long pole to the target phase (thick, its cards framed twice and starred), the selected card's prerequisites and
dependents, and the chain from the selection to a blocked item (dashed, in the bad colour).  The window paints it
(``RunPlanBoard``); the tests check it.  Standard library only.

Colour: the owner is colourblind.  There is no green anywhere: good is blue (``ok``), bad is red (``bad``), in
between is purple (``warn``), what moves is gold (``accent``), and each state also has its own icon, so none is told
by colour alone.  The colours are named by the window's palette (``training-gui.py``'s ``C``, the web view's CSS
variables of the same names).
"""

# An item's look (``runplan.LOOKS``: its state, an item in progress split by its jobs) -> (icon, palette colour,
# style).  style: how its swatch is filled: 'solid', 'moving' (the running fill's moving hatch), 'outline', 'plain'
# (a quiet outline), 'hatched'.  Only 'in_progress' (a job runs) turns; 'queued' (its jobs all wait in the queue) is
# a still clock, 'no_job' (in progress, no job queued or running) a still hollow triangle.
STATES = {
    'done': ('✓', 'ok', 'solid'),
    'in_progress': ('▶', 'accent', 'moving'),
    'queued': ('◷', 'accent', 'outline'),
    'no_job': ('▷', 'accent', 'solid'),
    'ready': ('●', 'warn', 'outline'),
    'planned': ('○', 'idle', 'plain'),
    'blocked': ('■', 'bad', 'solid'),
    'cancelled': ('✕', 'faint', 'hatched'),
}
STATE_ORDER = ('done', 'in_progress', 'no_job', 'queued', 'blocked', 'ready', 'planned', 'cancelled')   # a bar's order
STATE_WORDS = {'done': 'done', 'in_progress': 'in progress', 'queued': 'in progress, queued',
               'no_job': 'in progress, no job running', 'ready': 'ready', 'planned': 'planned',
               'blocked': 'blocked', 'cancelled': 'cancelled'}

# mark -> (icon, palette colour, style: 'badge' filled, 'outline')
MARKS = {
    'results_in': ('✓?', 'warn', 'badge'),
    'out_of_order': ('↯', 'warn', 'outline'),
    'rests_on': ('↯', 'muted', 'outline'),
    'anyway': ('!', 'text', 'outline'),
}
MARK_WORDS = {'results_in': 'results in', 'out_of_order': 'out of order', 'rests_on': 'rests on',
              'anyway': 'anyway'}

# a phase's state -> (icon, palette colour, style)
PHASES = {
    'empty': ('∅', 'warn', 'outline'),          # not finished: it blocks what is gated on it
    'dropped': ('✕', 'faint', 'hatched'),
    'done': ('✓', 'ok', 'solid'),
    'done_rests': ('↯', 'warn', 'outline'),
    'active': ('▶', 'accent', 'moving'),
    'open': ('●', 'warn', 'outline'),
    'waiting': ('○', 'idle', 'plain'),
}
PHASE_WORDS = {'empty': 'no items yet', 'dropped': 'dropped', 'done': 'done', 'done_rests': 'done, rests on',
               'active': 'active', 'open': 'open', 'waiting': 'waiting'}
FOLDED_STATES = ('done', 'dropped')             # folded to their head until clicked

# The board's geometry, in pixels.
MARGIN = 12.0
COL_W, COL_MAX = 214.0, 290.0       # an open column's width: at least, and at most when the columns fit the width
FOLDED_W = 58.0                     # a folded (done or dropped) phase's column
COL_GAP = 34.0                      # between columns: the connectors' room
HEAD_H = 96.0                       # a column's head: number, title, icon; its bar; its counts; what it waits on
CARD_H, CARD_GAP = 70.0, 10.0
FOLD_H = 24.0                       # the "2 cancelled" line
BEND = 36.0                         # how far a connector bows out of a card in its own column, or going back
KIND_ORDER = ('gate', 'selected', 'blocked', 'pole')    # drawn in this order (the pole on top)

Rect = tuple[float, float, float, float]


def ref_key(ref: dict) -> tuple:
    """A graph node's ref (``{"item": 57}``, ``{"phase": "ppo", "node": "start"}``) as a hashable key."""
    return ('item', ref['item']) if 'item' in ref else ('phase', ref.get('phase'), ref.get('node'))


def segments(counts: dict) -> list[tuple[str, int]]:
    """A segmented bar's stretches: (state, count) in ``STATE_ORDER``, the empty ones left out."""
    return [(state, counts.get(state) or 0) for state in STATE_ORDER if counts.get(state)]


def column_order(plan: dict) -> list[dict]:
    """The plan's phases in their order (by position)."""
    return sorted(plan.get('phases') or [], key=lambda phase: phase.get('position') or 0)


def target_phase(plan: dict, target: str | None) -> dict | None:
    """The phase "Before [...]" names: ``target`` when the plan has it, else the plan's default, else None."""
    phases = {phase['key']: phase for phase in plan.get('phases') or []}
    return phases.get(target) or phases.get(plan.get('default_target'))


def _anchor(a: Rect, b: Rect) -> tuple[list[tuple[float, float]], bool]:
    """A connector from ``a`` (what is waited for) to ``b`` (what waits): a cubic's four points, and whether it
    goes back (``b`` left of ``a``).  Left to right: ``a``'s right edge into ``b``'s left; in one column: out of
    ``a``'s right edge and back into ``b``'s; backwards: out of ``a``'s left edge into ``b``'s right."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    start_y, end_y = ay + ah / 2, by + bh / 2
    if bx >= ax + aw:
        start, end = (ax + aw, start_y), (bx, end_y)
        bow = max(BEND, (end[0] - start[0]) / 2)
        return [start, (start[0] + bow, start_y), (end[0] - bow, end_y), end], False
    if bx + bw <= ax:
        start, end = (ax, start_y), (bx + bw, end_y)
        return [start, (start[0] - BEND, start_y + BEND), (end[0] + BEND, end_y + BEND), end], True
    right = max(ax + aw, bx + bw)
    return [(ax + aw, start_y), (right + BEND, start_y), (right + BEND, end_y), (bx + bw, end_y)], False


def _tree_edges(tree: dict, blocked: list, path: tuple = ()) -> bool:
    """Collects into ``blocked`` the (prerequisite, dependent) edges of the paths from ``tree``'s root to a blocked
    item; True when one is under ``tree``."""
    ref = tree.get('ref') or {}
    here = path + (ref,)
    found = tree.get('state') == 'blocked' and 'item' in ref and len(here) > 1
    for child in tree.get('children') or []:
        if isinstance(child, dict) and _tree_edges(child, blocked, here):
            found = True
            blocked.append((child.get('ref') or {}, ref))
    return found


def phase_words(phase: dict) -> str:
    """What a column's head says under its counts: what it waits on, else its state in words ("done, rests on #44");
    an empty phase says so first (it blocks what is gated on it)."""
    if phase.get('state') == 'done_rests' and phase.get('rests_on'):
        return f"done, rests on #{phase['rests_on']}"
    words = PHASE_WORDS.get(phase.get('state'), phase.get('state') or '')
    if phase.get('state') == 'empty':
        return ' · '.join(part for part in (words, phase.get('gate_text')) if part)
    return phase.get('gate_text') or words


def pole_refs(phase: dict) -> list[dict]:
    """The long pole to a phase's start: its refs, first (the head) to last."""
    return list(((phase.get('target') or {}).get('long_pole') or {}).get('refs') or [])


def connections(plan: dict, target: str | None = None, selected: int | None = None) -> list[tuple]:
    """The connectors the board draws, as (kind, from REF, to REF, finished), from what is waited for to what waits:
    every phase's gate ('gate', between the column heads, or from a gating item); the selected item's prerequisites
    and dependents but its own phase's start and end ('selected'); the chain from it to each blocked item among its
    blockers ('blocked'); the long pole to ``target``'s start, the phase's key ('pole').  Not every dependency at
    once: sixty items' lines are noise (docs/run-plan.md §6)."""
    result = []
    phases = {phase['key']: phase for phase in plan.get('phases') or []}
    for phase in column_order(plan):
        for gate in phase.get('gate') or []:
            result.append(('gate', gate['ref'], {'phase': phase['key'], 'node': 'start'}, bool(gate.get('finished'))))
    item = next((item for item in plan.get('items') or [] if item['id'] == selected), None)
    if item is not None:
        for wait in item.get('waits_for') or []:
            if wait.get('why') != 'phase':
                result.append(('selected', wait['ref'], {'item': item['id']}, bool(wait.get('finished'))))
        for need in item.get('needed_by') or []:
            if need.get('why') != 'phase':
                result.append(('selected', {'item': item['id']}, need['ref'], False))
        chain: list = []
        _tree_edges(item.get('blockers') or {}, chain)
        # a phase's start into one of its own items is what its column already says: not drawn
        phase_of = {other['id']: other['phase'] for other in plan.get('items') or []}
        result += [('blocked', source, sink, False) for source, sink in chain
                   if not ('item' in sink and source.get('node') == 'start'
                           and source.get('phase') == phase_of.get(sink['item']))]
    goal = phases.get(target)
    if goal is not None:
        refs = pole_refs(goal)
        result += [('pole', source, sink, False)
                   for source, sink in zip(refs, refs[1:] + [{'phase': goal['key'], 'node': 'start'}])]
    return result


def board_layout(plan: dict, width: float, *, target: str | None = None, selected: int | None = None,
                 unfolded=frozenset()) -> dict:
    """The phase board of one plan (a ``PLAN`` of the snapshot document) for a viewport ``width`` pixels wide.

    ``target``: the phase whose long pole is drawn (default: the plan's ``default_target``); ``selected``: the
    selected card's item id; ``unfolded``: the phase keys whose column shows everything (a done or dropped phase
    unfolded, its cancelled items listed).  Returns {'width', 'height' (the board's whole size: it scrolls both ways),
    'scroll_to' (the left of the first phase that is not done), 'target' (its key or None), 'columns': [{'key',
    'state', 'rect', 'head', 'folded', 'target', 'cancelled': {'rect', 'count'} | None}], 'cards': [{'item', 'phase',
    'rect', 'pole' (on the long pole: framed twice, starred), 'head' (the pole's head), 'selected', 'related'}],
    'connectors': [{'kind': 'gate' | 'selected' | 'blocked' | 'pole', 'from': REF, 'to': REF, 'points': four (x, y)
    of a cubic, from what is waited for to what waits, 'backwards', 'finished'}]} with rects (x, y, w, h)."""
    phases = column_order(plan)
    items = {item['id']: item for item in plan.get('items') or []}
    folded = {phase['key']: phase.get('state') in FOLDED_STATES and phase['key'] not in unfolded
              for phase in phases}
    opened = sum(1 for phase in phases if not folded[phase['key']])
    fixed = 2 * MARGIN + FOLDED_W * (len(phases) - opened) + COL_GAP * max(0, len(phases) - 1)
    col_w = COL_W if not opened else max(COL_W, min(COL_MAX, (width - fixed) / opened))
    goal = target_phase(plan, target)

    columns, cards, rects = [], [], {}
    heads: dict[str, Rect] = {}
    x, bottom, scroll_to = MARGIN, MARGIN + HEAD_H, None
    for phase in phases:
        key = phase['key']
        w = FOLDED_W if folded[key] else col_w
        head = (x, MARGIN, w, HEAD_H)
        heads[key] = head
        y = MARGIN + HEAD_H + CARD_GAP
        cancelled = None
        if not folded[key]:
            hidden = 0
            for item_id in phase.get('items') or []:
                item = items.get(item_id)
                if item is None:
                    continue
                if item.get('state') == 'cancelled' and key not in unfolded:
                    hidden += 1
                    continue
                rect = (x, y, w, CARD_H)
                rects[item_id] = rect
                cards.append({'item': item_id, 'phase': key, 'rect': rect, 'pole': False, 'head': False,
                              'selected': item_id == selected, 'related': False})
                y += CARD_H + CARD_GAP
            if hidden:
                cancelled = {'rect': (x, y, w, FOLD_H), 'count': hidden}
                y += FOLD_H + CARD_GAP
        if scroll_to is None and phase.get('state') not in FOLDED_STATES:
            scroll_to = max(0.0, x - MARGIN)
        columns.append({'key': key, 'state': phase.get('state'), 'rect': (x, MARGIN, w, y - MARGIN), 'head': head,
                        'folded': folded[key], 'target': goal is not None and key == goal['key'],
                        'cancelled': cancelled})
        bottom = max(bottom, y)
        x += w + COL_GAP

    def rect_of(ref: dict) -> Rect | None:
        """Where a node is drawn: an item's card, else (folded away) its phase's head; a phase's head."""
        if 'item' in ref:
            if ref['item'] in rects:
                return rects[ref['item']]
            item = items.get(ref['item'])
            return heads.get(item['phase']) if item else None
        return heads.get(ref.get('phase'))

    connectors, seen = [], set()
    for kind, source, sink, finished in connections(plan, goal['key'] if goal else None, selected):
        a, b = rect_of(source), rect_of(sink)
        if a is None or b is None or a == b or (kind, a, b) in seen:
            continue
        seen.add((kind, a, b))
        points, backwards = _anchor(a, b)
        connectors.append({'kind': kind, 'from': source, 'to': sink, 'points': points, 'backwards': backwards,
                           'finished': finished})

    item = items.get(selected) if selected is not None else None
    if item is not None:
        related = {wait['ref'].get('item') for wait in item.get('waits_for') or []}
        related |= {need['ref'].get('item') for need in item.get('needed_by') or []}
        for card in cards:
            card['related'] = card['item'] in related
    if goal is not None:
        pole = {ref['item'] for ref in pole_refs(goal) if 'item' in ref}
        head = (goal.get('target') or {}).get('head') or {}
        for card in cards:
            card['pole'] = card['item'] in pole
            card['head'] = card['item'] == head.get('item')

    connectors.sort(key=lambda connector: KIND_ORDER.index(connector['kind']))
    return {'width': x - COL_GAP + MARGIN if phases else 2 * MARGIN, 'height': bottom + MARGIN,
            'scroll_to': scroll_to or 0.0, 'target': goal['key'] if goal else None, 'columns': columns,
            'cards': cards, 'connectors': connectors}
