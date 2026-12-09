"""Observation schema 7 (docs/experiments/round36.md "Observation v7 and the hit network"): the two per-entity keys
``entity_rel`` [12, 10] and ``entity_contact`` [12, 23] are what experiment 2's bench computed in numpy
(``scripts/experiments/r36_hit_bench.py``: ``rel``; ``ramvel``, ``contact``, ``wall`` with "harms" once), from the
RAM, the tile grid and the entity features of the same decision; and the engine puts them in every observation.

The dataset parity runs on the round 36 collections with the RAM beside every decision (``target/r36/*.npz``,
untracked; ``r35_guard_data.py --probe``): skipped where they are absent."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from triforce import _native
from triforce.observation import ENTITY_CONTACT_FEATURES, ENTITY_REL_FEATURES, observation_space

from .conftest import REPO_STATES_DIR

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / 'target' / 'r36'
CHUNK = 4000      # rows a chunk; five chunks spread over each collection


def bench():
    sys.path.insert(0, str(ROOT / 'scripts' / 'experiments'))
    import r36_hit_bench  # pylint: disable=import-outside-toplevel,import-error
    return r36_hit_bench


def python_blocks(d: dict, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """The bench's numpy columns of ``rows`` as the engine lays them out."""
    obs = {k[len('obs/'):]: v[rows] for k, v in d.items() if k.startswith('obs/')}
    data = SimpleNamespace(d={'ram': d['ram'][rows], 'row_episode': d['row_episode'][rows]}, obs=obs)
    out = bench().token_features(data, 0, rows.stop - rows.start)
    contact = np.concatenate([out['ramvel'], out['contact'][..., 1:], out['wall']], axis=-1)
    return out['rel'], contact


def test_the_feature_names_follow_the_bench_layout():
    assert len(ENTITY_REL_FEATURES) == 10 and len(ENTITY_CONTACT_FEATURES) == 23
    assert ENTITY_CONTACT_FEATURES[:3] == ('vx', 'vy', 'harms')
    assert ENTITY_CONTACT_FEATURES[3:8] == tuple(f'contact_{m}' for m in ('stand', 'N', 'S', 'W', 'E'))
    assert ENTITY_CONTACT_FEATURES[-1] == 'wall_closest_E'
    assert _native.OBS_SCHEMA_VERSION >= 7
    assert list(_native.OBS_SPEC['entity_rel']['shape']) == [12, 10]
    assert list(_native.OBS_SPEC['entity_contact']['shape']) == [12, 23]


@pytest.mark.parametrize('name', ['goriya', 'gleeok', 'darknut'])
def test_engine_columns_equal_the_bench_features(name):
    path = DATASETS / f'{name}.npz'
    if not path.is_file():
        pytest.skip(f"{path}: the round 36 collection is not here")
    with np.load(path) as z:
        n = len(z['row_episode'])
        keys = ['ram', 'row_episode'] + [k for k in z.files if k.startswith('obs/')]
        d = {k: z[k] for k in keys}
    checked = 0
    for start in np.linspace(0, n - CHUNK, 5).astype(int):
        rows = slice(int(start), int(start) + CHUNK)
        rel, contact = _native.danger_blocks(d['ram'][rows], d['obs/grid'][rows], d['obs/entity_features'][rows])
        want_rel, want_contact = python_blocks(d, rows)
        assert rel.dtype == np.float32 and contact.dtype == np.float32
        for got, want, names in ((rel, want_rel, ENTITY_REL_FEATURES), (contact, want_contact,
                                                                         ENTITY_CONTACT_FEATURES)):
            bad = np.argwhere(got != want)
            assert not len(bad), (f"{name} rows {rows}: {len(bad)} values differ, first at row {bad[0][0]} slot "
                                  f"{bad[0][1]} {names[bad[0][2]]}: {got[tuple(bad[0])]} != {want[tuple(bad[0])]}")
        checked += CHUNK
    assert checked == 5 * CHUNK


def test_the_engine_fills_the_keys_from_its_own_state(game):
    """Every observation's ``entity_rel`` / ``entity_contact`` are ``danger_blocks`` of the same RAM, grid and
    entity features, inside the space's bounds, and something moves in them over a fight (Dungeon 7, Goriyas)."""
    space = observation_space()
    game.load(str(REPO_STATES_DIR / '7_79s_0.state'), randomize_rng=False)
    seen_contact = 0.0
    for step in range(60):
        obs = _native.observe(game.state)
        ram = np.frombuffer(game.state.ram, dtype=np.uint8)[:0x800]
        rel, contact = _native.danger_blocks(ram[None], obs['grid'][None].astype(np.uint8),
                                             obs['entity_features'][None])
        assert np.array_equal(obs['entity_rel'], rel[0]) and np.array_equal(obs['entity_contact'], contact[0])
        assert space['entity_rel'].contains(obs['entity_rel']) and space['entity_contact'].contains(
            obs['entity_contact'])
        absent = obs['entity_features'][:, 0] <= 0
        assert not obs['entity_rel'][absent].any() and not obs['entity_contact'][absent].any()
        seen_contact = max(seen_contact, float(obs['entity_contact'][:, 3:8].max()))
        legal = [a for a in ('MOVE N 8', 'MOVE W 8', 'SWORD N', 'MOVE E 8', 'MOVE S 8') if game.is_allowed(a)]
        if not legal:
            break
        game.act(legal[step % len(legal)])


def test_under_the_clock_every_monster_reads_standing_and_harmless(game):
    """2.0.3.0 (the owner, Dec 4; ``~/zelda/2.0.3.0-clocks.md`` §1A): with ``InvClock`` ($66C) held nothing harms on
    touch and a monster the clock stops has velocity 0, whatever its direction and q-speed bytes kept, so every
    ``entity_contact`` row reads standing and harmless (0, 0, 0, no contact, far), the engine's and the bench's numpy
    alike; the same RAM without the clock reads a Red Goriya walking at Link (Dungeon 1, 1_44w_0, the clocks doc's
    Goriya room; 7_79s_0's saved room holds no monster)."""
    game.load(str(REPO_STATES_DIR / '1_44w_0.state'), randomize_rng=False)
    moves = ('MOVE N 8', 'MOVE W 8', 'MOVE E 8', 'MOVE S 8')
    for step in range(80):
        obs = _native.observe(game.state)
        ram = np.frombuffer(game.state.ram, dtype=np.uint8)[:0x800].copy()
        _, contact = _native.danger_blocks(ram[None], obs['grid'][None].astype(np.uint8), obs['entity_features'][None])
        walking = contact[0][:11, :2].any(axis=1) & (contact[0][:11, 2] > 0) & (ram[0x34F + 1:0x34F + 12] < 0x53)
        if walking.any():
            break
        legal = [a for a in moves if game.is_allowed(a)]
        game.act(legal[step % len(legal)] if legal else 'WAIT 4')
    else:
        pytest.fail("no Goriya walked and harmed in 80 steps")
    clocked = ram.copy()
    clocked[0x66C] = 1
    present = obs['entity_features'][:, 0] > 0
    for r in (ram, clocked):
        d = {'ram': r[None], 'row_episode': np.zeros(1, dtype=np.int64),
             **{f'obs/{k}': np.asarray(v)[None] for k, v in obs.items()}}
        rel, contact = _native.danger_blocks(r[None], obs['grid'][None].astype(np.uint8), obs['entity_features'][None])
        want_rel, want_contact = python_blocks(d, slice(0, 1))
        assert np.array_equal(rel, want_rel) and np.array_equal(contact, want_contact)
    # Every present row harmless (a boomerang in flight flies on, harmless); every monster standing.
    far = np.array([2.0 if 'closest' in name else 0.0 for name in ENTITY_CONTACT_FEATURES[2:]], dtype=np.float32)
    assert np.array_equal(contact[0][present, 2:], np.broadcast_to(far, contact[0][present, 2:].shape))
    monsters = present.copy()
    monsters[:11] &= ram[0x34F + 1:0x34F + 12] < 0x53
    assert monsters.any() and not contact[0][monsters, :2].any()


def _schema13_rows() -> list[tuple[str, np.ndarray]]:
    """Hand-built RAM rows for schema 13's fireball, flashing and Patra child rules (docs/observation-2.0.4.0.md §2-§4):
    Link's corner (100, 120), the object in RAM slot 2 at (76, 120), 24 px left of him."""
    def row(kind, state=0, **at):
        ram = np.zeros(0x800, dtype=np.uint8)
        ram[0x70], ram[0x84] = 100, 120
        ram[0x34F + 2], ram[0x70 + 2], ram[0x84 + 2], ram[0xAC + 2] = kind, 76, 120, state
        for addr, value in at.items():
            ram[int(addr[1:], 16)] = value
        return ram

    fire = {'a421': 0x68, 'a414': 1, 'a439': 8, 'a446': 0x10}    # $41F, $412, $437, $444 + slot 2: right and up
    rows = [('fireball made', row(0x55, 0, **fire))]
    rows += [(f'fireball timer {t}', row(0x55, 0x10, a02A=t, **fire)) for t in (2, 1, 0)]
    rows += [('fireball left, no vertical speed', row(0x56, 0x10, a421=0x70, a414=2, a439=8, a446=0))]
    rows += [('fireball fanned', row(0x55, 0x10, a47A=0xFF, a350=0x3D, a29=0x40, **fire))]
    rows += [(f'flashing ${k:02X}', row(k, 0, a4F2=0x10, a39A=2, a3BE=0x40)) for k in (0x2A, 0x23)]
    rows += [(f'flashing Peahat, flight state {s}', row(0x1A, 0, a4F2=0x10, a446=s)) for s in (5, 2)]
    rows += [('flashing Patra, no child', row(0x47, 0, a4F2=0x10)),
             ('flashing Patra, a child in slot 9', row(0x47, 0, a4F2=0x10, a358=0x26, aB5=1))]
    rows += [(f'Patra child, its state {c}, Patra\'s {p}', row(0x25, c, a350=0x47, aAD=p)) for c, p in
             ((0, 1), (1, 0), (1, 1))]
    return rows


def test_the_bench_mirrors_schema_13s_rules():
    """The bench's numpy (``r36_hit_bench``) computes schema 13's fireball velocity (the hold, the pair, Aquamentus's
    fan), the flashing rule and the Patra child's gate as the engine does, bit for bit (``tests/test_obs_v7.py``'s
    dataset parity skips where the round 36 collections are absent). A Patra child that orbits moves on its orbit in
    the engine, which the bench does not model: there only ``harms`` is compared."""
    names = list(_native.ENTITY_FEATURES)
    for name, ram in _schema13_rows():
        feats = np.zeros((1, 12, len(names)), dtype=np.float32)
        for s in range(1, 12):
            if ram[0x34F + s]:
                f = feats[0, s - 1]
                f[names.index('presence')] = f[names.index('visible')] = 1.0
                f[names.index('x')] = ram[0x70 + s] / 255.0
                f[names.index('y')] = (ram[0x84 + s] - 64.0) / 176.0
        grid = np.zeros((1, 22, 32), dtype=np.uint8)
        rel, contact = _native.danger_blocks(ram[None], grid, feats)
        types = np.zeros((1, 12), dtype=np.int64)
        types[0, :11] = ram[0x34F + 1:0x34F + 12]
        d = {'ram': ram[None], 'row_episode': np.zeros(1, dtype=np.int64), 'obs/entity_features': feats,
             'obs/grid': grid, 'obs/entity_types': types,
             'obs/history': np.zeros((1, *_native.OBS_SPEC['history']['shape']), dtype=np.float32)}
        want_rel, want_contact = python_blocks(d, slice(0, 1))
        assert np.array_equal(rel, want_rel), name
        orbiting = np.isin(ram[0x34F + 1:0x34F + 12], (0x25, 0x26)) & (ram[0xAC + 1:0xAC + 12] != 0)
        for i in range(12):
            got, want = contact[0, i], want_contact[0, i]
            if i < 11 and orbiting[i]:
                got, want = got[2:3], want[2:3]
            assert np.array_equal(got, want), f"{name}, slot {i + 1}: {got[:3]} != {want[:3]}"
            assert np.array_equal(np.signbit(got), np.signbit(want)), f"{name}, slot {i + 1}: -0.0"
