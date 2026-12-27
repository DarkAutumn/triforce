"""The fresh generation's teachers as data (``triforce/groups.yaml``; docs/lab.md "Groups of families").

``load()`` reads every teacher: its members (policy keys ``family@route``, each a task of the lab trainer, or a room
slot's key ``family@route[ROOM]``: that one room of the family, trained on its own, ``lab.collect.room_task``, and
played as the team's room slot), their optional env shares and task files (``tasks:``, member -> yaml: a file other
than the member's own, ``lab.collect.task_yaml``), and the network the generation trains (the file's ``network:``
block, a teacher's own ``network:`` keys over it); ``get(name)`` one of them.  ``python -m triforce.lab.train --group
NAME`` trains it: its members are the run's ``--families``, the file's route its ``--state-route``, its network the
run's ``--arch``, ``--arch-config``, ``--aux`` and ``--try-others`` unless the command line gives them.  A room member
beside its whole family in another teacher (2.0.6.0: ``darknut@d3first[5x05]``, the Olive Garden, beside
``darknut@d3first``) takes that room from it: the family's teacher trains the family without the room
(``Group.rooms_elsewhere``).  A malformed file is a ``ValueError`` naming what to change: a member on another route
or without one, a family in two teachers (the whole family twice, or one room twice), two members of one family in a
teacher, a room the family does not play on the route, a share or task of no member (a share not above 0, a task file
missing), a name a team spec cannot hold (``+``), a network key the lab has no option for."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import yaml

from .. import registry, store
from ..paths import PACKAGE_DIR, ROOT

GROUPS_FILE = PACKAGE_DIR / 'groups.yaml'
# What a ``network:`` block may pin (the lab's ``--arch``, ``--arch-config``, ``--aux``, ``--try-others``).
NETWORK_KEYS = ('arch', 'arch_config', 'aux', 'try_others')


def member_room(key: str) -> Optional[str]:
    """The room a room member names, in the owner's notation (``wallmaster@d3first[7:0x0d]`` -> ``7x0d``); None for a
    family member."""
    room = store.split_room(key)[1]
    return None if room is None else store.parse_room(room)


@dataclass(frozen=True)
class Group:
    """One teacher of the generation: ``members`` its policy keys in the file's order, ``shares`` member -> env
    share (absent: 1), ``tasks`` member -> task file (absent: the member's own), ``route`` the states every member
    plays."""
    name: str
    route: str
    members: tuple
    shares: dict = field(default_factory=dict)
    # The network it trains (``NETWORK_KEYS``: the file's ``network:`` block, the teacher's own keys over it; an
    # ``arch_config`` merged by key); empty: the file pins none.
    network: dict = field(default_factory=dict)
    tasks: dict = field(default_factory=dict)
    # The room members of its family members' families that other teachers train (``darknut-5x05``'s
    # ``darknut@d3first[5x05]`` for ``darknut``): its run trains those families without those rooms (``lab.train``
    # hands them to ``collect.parse_families`` as keys beside its own, ``collect.room_task``).
    rooms_elsewhere: tuple = ()

    @property
    def families(self) -> list[str]:
        return [registry.split_policy(key)[0] for key in self.members]

    def slots(self) -> list[str]:
        """The team slots its run plays (``store.group_slots``): a family member's ``family@route`` and
        ``family@route:late`` (every step of the family on the route, before the route's ``own_models_until`` and
        after it), a room member's room slot ``family@route[ROOM]`` alone (that room on every step of the route, over
        the family's other slots)."""
        return [slot for key in self.members for slot in
                ([key] if member_room(key) else [store.slot_key(registry.split_policy(key)[0], self.route, late)
                                                 for late in (False, True)])]

    def record(self) -> dict:
        """What a run's manifest names (``task.group``): the name, the route, the members, the shares and, when the
        file names them, the task files, the network and the rooms other teachers train."""
        out = {'name': self.name, 'route': self.route, 'members': list(self.members), 'shares': dict(self.shares)}
        if self.tasks:
            out['tasks'] = dict(self.tasks)
        if self.network:
            out['network'] = dict(self.network)
        if self.rooms_elsewhere:
            out['rooms_elsewhere'] = list(self.rooms_elsewhere)
        return out


def load(path: Optional[Path] = None) -> dict[str, Group]:
    """Every teacher of ``path`` (default ``GROUPS_FILE``), by name, checked (the module docstring)."""
    path = Path(path or GROUPS_FILE)
    data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    route = data.get('route')
    if not isinstance(route, str) or not route:
        raise ValueError(f"{path}: name the teachers' route (route: d3first)")
    generation = _network(data.get('network'), f"{path}: network")
    groups: dict[str, Group] = {}
    owner: dict[tuple, str] = {}      # (family, room or None) -> teacher
    for name, entry in (data.get('teachers') or {}).items():
        name = str(name)
        if '+' in name or '/' in name or not name:
            raise ValueError(f"{path}: teacher {name!r}: a name without '+' or '/' (a team spec splits on them)")
        entry = entry or {}
        members = [str(m) for m in entry.get('members') or ()]
        if not members:
            raise ValueError(f"{path}: teacher {name} has no members")
        for key in members:
            family, member_route = registry.split_policy(key)
            if member_route != route:
                raise ValueError(f"{path}: teacher {name}: member {key} is not on route {route} "
                                 f"(write it {family}@{route})")
            room = member_room(key)
            if room is not None:
                registry.check_room(family, route, room)
            taken = [other for (f, r), other in owner.items() if f == family and r == room]
            if taken:
                raise ValueError(f"{path}: {key if room else family} is in two teachers, {taken[0]} and {name}: one "
                                 f"teacher a family (or a room of it)")
            owner[(family, room)] = name
        if len(set(registry.split_policy(key)[0] for key in members)) < len(members):
            raise ValueError(f"{path}: teacher {name}: two members of one family ({', '.join(members)}): the lab "
                             f"trains one task a family")
        members = [registry.canonical_policy(key) for key in members]
        shares = {str(k): float(v) for k, v in (entry.get('shares') or {}).items()}
        bad = sorted(k for k, v in shares.items() if k not in members or not v > 0)
        if bad:
            raise ValueError(f"{path}: teacher {name}: shares {bad} name no member or are not above 0")
        tasks = {registry.canonical_policy(str(k)): str(v) for k, v in (entry.get('tasks') or {}).items()}
        bad = sorted(k for k, v in tasks.items() if k not in members or not (ROOT / v).is_file())
        if bad:
            raise ValueError(f"{path}: teacher {name}: tasks {bad} name no member or no file (a path from the "
                             f"checkout's root)")
        unknown = sorted(set(entry) - {'members', 'shares', 'tasks', 'network'})
        if unknown:
            raise ValueError(f"{path}: teacher {name}: unknown keys {unknown} (members, shares, tasks, network)")
        own = _network(entry.get('network'), f"{path}: teacher {name}")
        merged = {**generation, **own}
        if own.get('arch', generation.get('arch')) != generation.get('arch'):
            merged['arch_config'] = dict(own.get('arch_config') or {})     # another architecture: none of the file's
        else:
            merged['arch_config'] = {**(generation.get('arch_config') or {}), **(own.get('arch_config') or {})}
        if not merged['arch_config'] and 'arch_config' not in generation and 'arch_config' not in own:
            del merged['arch_config']
        groups[name] = Group(name, route, tuple(members), shares, merged, tasks)
    # A room member takes its room from its family's teacher, wherever that is (2.0.6.0).
    for name, group in list(groups.items()):
        whole = {family for key, family in zip(group.members, group.families) if member_room(key) is None}
        elsewhere = tuple(key for other in groups.values() if other.name != name for key in other.members
                          if member_room(key) is not None and registry.split_policy(key)[0] in whole)
        if elsewhere:
            groups[name] = replace(group, rooms_elsewhere=elsewhere)
    return groups


def _network(block, where: str) -> dict:
    """A ``network:`` block checked (``NETWORK_KEYS``; ``arch_config`` a mapping, ``aux`` a list, ``try_others`` K:P)."""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError(f"{where}: network is a mapping of {', '.join(NETWORK_KEYS)}")
    unknown = sorted(set(block) - set(NETWORK_KEYS))
    if unknown:
        raise ValueError(f"{where}: network: unknown keys {unknown} ({', '.join(NETWORK_KEYS)})")
    out = dict(block)
    if 'arch' in out and not isinstance(out['arch'], str):
        raise ValueError(f"{where}: network.arch is an architecture's name (hitnet)")
    if 'arch_config' in out and not isinstance(out['arch_config'], dict):
        raise ValueError(f"{where}: network.arch_config is a mapping (hidden_dim: 768)")
    if 'aux' in out:
        if not isinstance(out['aux'], list) or not all(isinstance(a, str) for a in out['aux']):
            raise ValueError(f"{where}: network.aux is a list of OUTPUT=TARGET:COEFF ([hit=hit:0.5])")
    if 'try_others' in out and out['try_others'] is not None:
        out['try_others'] = str(out['try_others'])
    return out


def get(name: str, path: Optional[Path] = None) -> Group:
    """The teacher ``name`` (SystemExit listing the file's teachers when there is none), of ``path`` or, without one, of
    ``GROUPS_FILE`` or another route's file beside it (``groups.hundred.yaml``), whose teachers' names start with the
    route's."""
    if path is None:
        path = next((other for route in [name.partition('-')[0]]
                     if (other := GROUPS_FILE.with_name(f'{GROUPS_FILE.stem}.{route}.yaml')).is_file()), None)
    groups = load(path)
    if name not in groups:
        raise SystemExit(f"--group {name}: no such teacher in {path or GROUPS_FILE} (teachers: "
                         f"{', '.join(groups)})")
    return groups[name]
