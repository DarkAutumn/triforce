"""The lab's networks (``triforce.nets``): the head-logits interface, serving torch networks to the pool, other
architectures side by side with ``ZeldaPolicy`` (docs/lab.md)."""

import numpy as np
import pytest
import torch

from triforce import _native, nets, replay
from triforce.evaluate import evaluate_specialist
from triforce.nets.base import Heads, LabNet, factored_evaluate, factored_joint
from triforce.nets import serve as serve_module
from triforce.nets.serve import Server
from triforce.registry import load_model, save_checkpoint

from .conftest import REPO_STATES_DIR, require_state
from .networks import native_spec, random_network

ACT = 'temperature:0.5+relax:16'


class Queue:
    """Stands in for a server's native queue: the pools' packed layout, and the answers kept."""
    _native = _native.ExternalQueue()
    logits_size, row_bytes, packed = _native.logits_size, _native.row_bytes, _native.packed

    def __init__(self):
        self.answered = []

    def answer(self, batch, answers):
        self.answered.append(answers[:len(batch)].copy())

    def policy(self, index, _weights, wand=None):       # pylint: disable=unused-argument
        return index


class Batch:
    """Stands in for ``_native.ExternalBatch``: ``count`` rows for one network, a slot and an episode each."""

    def __init__(self, count, model=0, job=None, step=None, bootstrap=None, slot=None):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.count, self.model, self.slot = count, model, list(range(count)) if slot is None else slot
        self.job = self.slot if job is None else job
        self.step = [0] * count if step is None else step
        self.bootstrap = [False] * count if bootstrap is None else bootstrap

    def __len__(self):
        return self.count


def pack(flight, obs, count):
    """The first ``count`` rows of ``obs`` into ``flight``, as ``ExternalQueue.take`` puts them there."""
    for name, _, _, at in Queue.packed:
        if name in obs:
            rows = np.ascontiguousarray(obs[name][:count]).reshape(count, -1).view(np.uint8)
            flight.taking[:count, at:at + rows.shape[1]] = rows


def ask(server, obs, count, **batch):
    """``server``'s answer to the first ``count`` rows of ``obs``, as its thread answers them: (logits, values, hit
    logits or None)."""
    flight = server._flights()[-1]
    pack(flight, obs, count)
    server.land(server.launch(Batch(count, **batch), flight))
    out, size = server.queue.answered.pop(), Queue.logits_size
    return out[:, :size], out[:, size], out[:, size + 1:] if server.hits else None


@pytest.fixture(scope='module')
def observations():
    """Real observations of a few rooms, played by a random Rust policy."""
    network = random_network(3)
    native = network.to_native()
    rows = []
    for state, family in (('0_0as_0', 'ow-lynel'), ('3_5bs_0', 'darknut'), ('2_0es_0', 'boss-dodongo')):
        require_state(state)
        config = _native.SpecialistConfig.load(family).replace(state_routes=['d2first'])
        env = _native.Env(config, states_dir=str(REPO_STATES_DIR), seed=3)
        obs, _ = env.reset(seed=3, options={'start_state': state})
        for step in range(20):
            rows.append(obs)
            batch = {k: np.asarray(v)[None] for k, v in obs.items()}
            action = native.evaluate(batch, noise=_native.keyed_noise([7], [step], native.noise_size))['actions'][0]
            obs, _, done, truncated, _ = env.step([int(a) for a in action])
            if done or truncated:
                break
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


def test_heads_reproduce_zelda_policy_evaluate_and_joint(observations):
    network = random_network(1)
    heads, state = network.heads(observations)
    assert state is None
    mask = torch.as_tensor(observations['action_mask'])
    with torch.no_grad():
        for deterministic in (True, False):
            noise = torch.as_tensor(_native.keyed_noise(list(range(mask.shape[0])), [0] * mask.shape[0], 11 + 8 + 4))
            want = network.evaluate(observations, deterministic=deterministic, noise=noise)
            got = factored_evaluate(heads, mask, deterministic=deterministic, noise=noise)
            assert torch.equal(got.actions, want.actions)
            assert torch.allclose(got.log_prob, want.log_prob, atol=1e-6)
            assert torch.allclose(got.entropy, want.entropy, atol=1e-6)
        assert torch.allclose(factored_joint(heads, mask), network.joint_log_probs(observations), atol=1e-6)


def test_rust_logits_match_torch_heads(observations):
    network = random_network(2)
    logits, values = network.to_native().logits(observations)
    heads, _ = network.heads(observations)
    assert np.allclose(logits, heads.flat().detach().numpy(), atol=2e-5)
    assert np.allclose(values, heads.value.detach().numpy(), atol=2e-5)


@pytest.mark.parametrize('settings', [{'hidden_dim': 512, 'entity_layers': 2},
                                      {'hidden_dim': 1024, 'tower_depth': 6, 'entity_layers': 2},
                                      {'tower_depth': 4, 'entity_d_model': 128, 'entity_ff_dim': 256,
                                       'grid_channels': [32, 64, 64, 64], 'grid_out_dim': 256}])
def test_the_rust_actor_plays_the_capacity_shapes(observations, settings):
    """Wider and deeper ``ZeldaPolicy``s (a capacity test's sizes) run on the Rust path: same logits and values as
    torch. A depth of 3 isn't written into ``model_config`` (older code reads the checkpoint as before)."""
    torch.manual_seed(5)
    network = nets.create('zelda', native_spec(), **settings)
    assert ('tower_depth' in network.config.to_dict()) == ('tower_depth' in settings)
    logits, values = network.to_native().logits(observations)
    heads, _ = network.heads(observations)
    assert np.allclose(logits, heads.flat().detach().numpy(), atol=5e-5)
    assert np.allclose(values, heads.value.detach().numpy(), atol=5e-5)


class RustLogits(torch.nn.Module):
    """Serves a Rust ``Policy``'s own logits: acting from them is the Rust actor bit for bit
    (``policy::logits``), so a served play must match the Rust play run for run."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = nets.base.NetConfig({'arch': 'rust-logits', 'obs_spec': {}})

    def heads(self, obs, state=None):
        logits, values = self.native.logits({k: v.cpu().numpy() for k, v in obs.items()})
        logits = torch.from_numpy(logits)
        k, d, u = 11, 8, 4
        return Heads(logits[:, :k], logits[:, k:k + k * d].view(-1, k, d), logits[:, k + k * d:].view(-1, k, u),
                     torch.from_numpy(values)), state


def _play(pool_task, policy, act, parallel=3):
    pool = _native.EnvPool(pool_task, num_envs=parallel, threads=parallel, seed=1)
    try:
        pool.play([policy], act=act)
        records = []
        while True:
            idle = pool.wait_idle(timeout=0.1)
            records += [e['record'] for e in pool.poll_events() if e['type'] == 'eval']
            if idle:
                return sorted(records, key=lambda r: r['seed'])
    finally:
        pool.close()


@pytest.mark.parametrize('act', ['sample', ACT, 'argmax'])
def test_a_served_network_plays_run_for_run_like_the_rust_actor(states_dir, act):
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=40)
    task = _native.EvalTask(config, [('start', seed) for seed in range(6)], states_dir=str(states_dir))
    native = random_network(4).to_native()
    server = Server(device='cpu')
    try:
        served = _play(task, server.policy(RustLogits(native)), act)
    finally:
        server.close()
    rust = _play(task, native, act)
    assert len(rust) == 6
    for a, b in zip(rust, served):
        a, b = dict(a), dict(b)
        assert a == b


class HitLogits(RustLogits):
    """``RustLogits`` with a hit head: joint action ``j``'s hit logit is ``j / 88 - 2``."""

    def heads(self, obs, state=None):
        heads, state = super().heads(obs, state)
        heads.aux = {'hit': (torch.arange(352, dtype=torch.float32) / 88 - 2).expand(heads.kind.shape[0], -1)}
        return heads, state


@pytest.mark.parametrize('head', [RustLogits, HitLogits])
def test_a_served_hit_head_is_recorded_as_each_decisions_danger(states_dir, head):
    """The server answers the hit head's logits beside the others; the replay's DECISIONS keep P(hit) per legal joint
    action (a byte: within 1/255) for a network with one, and no danger for one without."""
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=12)
    task = _native.EvalTask(config, [('start', 0)], states_dir=str(states_dir))
    server = Server(device='cpu')
    pool = _native.EnvPool(task, num_envs=1, threads=1, seed=1, record=replay.record_options(replay.meta('eval', [])))
    try:
        pool.play([server.policy(head(random_network(4).to_native()))], act='sample')
        data = []
        while True:
            idle = pool.wait_idle(timeout=0.1)
            data += [e['data'] for e in pool.poll_events() if e['type'] == 'replay']
            if idle:
                break
    finally:
        pool.close()
        server.close()
    decisions = _native.Replay(data[0]).decisions()
    assert len(decisions['frame']) > 0
    if head is RustLogits:
        assert all(row is None for row in decisions['danger'])
        return
    for row in decisions['danger']:
        assert row
        for joint, p in row.items():
            assert abs(p - 1 / (1 + np.exp(2 - joint / 88))) <= 1 / 255 + 1e-6


class Counter(LabNet):
    """A recurrent toy: its state counts the decisions of the episode; the kind logits prefer kind ``count % 2``."""
    arch = 'test-counter'
    defaults = {}

    def __init__(self, config):
        super().__init__(config)
        self.scale = torch.nn.Parameter(torch.ones(1))

    def initial_state(self, batch):
        return torch.zeros(batch, 1)

    def heads(self, obs, state=None):
        batch, count = obs['action_mask'].shape[0], state[:, 0]
        kind = torch.zeros(batch, 11, device=count.device)
        kind[torch.arange(batch), (count % 2).long()] = 10.0
        return (Heads(kind * self.scale, kind.new_zeros(batch, 11, 8), kind.new_zeros(batch, 11, 4), count.clone()),
                state + 1)


def test_the_server_keeps_a_recurrent_state_per_env_and_restarts_it_per_episode():
    server = Server(device='cpu')
    server.models[0] = Counter({'obs_spec': native_spec()})
    server.queue = Queue()
    obs = {'action_mask': np.ones((2, 11 * 13), dtype=bool)}

    def values(steps, jobs, bootstrap=(False, False)):
        return list(ask(server, obs, 2, job=jobs, step=steps, bootstrap=bootstrap)[1])

    assert values([0, 0], [1, 2]) == [0, 0]
    assert values([1, 1], [1, 2]) == [1, 1]
    assert values([-1, 2], [-1, 2], bootstrap=(True, False)) == [2, 2]  # a bootstrap reads, doesn't advance
    assert values([2, 0], [1, 3]) == [2, 0]                             # slot 1: a new episode starts over
    assert values([3, 1], [1, 3]) == [3, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="two batches under way need the GPU")
def test_a_recurrent_networks_states_hold_with_two_batches_under_way():
    """Envs 0 and 1 in one batch, 2 and 3 in the next, launched before the first is answered: each env's count goes on
    from its own, decision after decision."""
    server = Server(device='cuda')
    server.models[0], server.queue = Counter({'obs_spec': native_spec()}).to('cuda'), Queue()
    free = server._flights()
    for step in range(4):
        under_way = [server.launch(Batch(2, slot=slots, job=slots, step=[step] * 2), free.pop())
                     for slots in ([0, 1], [2, 3])]
        assert not free
        for flight in under_way:
            free.append(server.land(flight))
        values = [list(answer[:, Queue.logits_size]) for answer in server.queue.answered[-2:]]
        assert values == [[step, step]] * 2


@pytest.mark.parametrize('half', [False, True])
def test_a_served_batch_comes_back_in_one_copy_and_half_precision_only_on_the_gpu(observations, half):
    """The server's answer (logits and value, one copy back) is the network's; ``half`` runs it in float16 on the GPU
    (within the half's precision) and is ignored on the CPU."""
    device = 'cuda' if half and torch.cuda.is_available() else 'cpu'
    server = Server(device=device, half=half)
    assert server.half == (device == 'cuda')
    torch.manual_seed(3)
    network = nets.create('wide', native_spec(), hidden_dim=64, depth=2)
    server.models[0] = network.to(server.device)
    server.queue = Queue()
    n = observations['action_mask'].shape[0]
    logits, values, hit = ask(server, observations, n)
    heads, _ = network.cpu().heads({k: torch.as_tensor(v) for k, v in observations.items()})
    tolerance = 5e-2 if server.half else 1e-5
    assert np.allclose(logits, heads.flat().detach().numpy(), atol=tolerance)
    assert np.allclose(values, heads.value.detach().numpy(), atol=tolerance)
    assert hit.shape == (n, 352) and np.isnan(hit).all(), "no hit head: a row of NaN"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_cuda_graphs_answer_as_the_eager_forward_and_fall_back_when_they_disagree(observations, monkeypatch, capsys):
    """A graphed answer is the eager forward's for every batch size (rows padded to the bucket), a replaced network
    drops its graphs, and a graph that disagrees with the eager forward turns the network eager for good."""
    # A chain's server: no learner in this process (a lab training test before this one in the worker marks it one).
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    torch.manual_seed(5)
    networks = [nets.create('wide', native_spec(), hidden_dim=64, depth=2) for _ in range(2)]
    graphed, eager = Server(device='cuda', graphs=True), Server(device='cuda', graphs=False)
    for server in (graphed, eager):
        server.queue = Queue()
        server.models[0] = networks[0].to('cuda').eval()
    total = observations['action_mask'].shape[0]
    for n in sorted({1, 3, min(5, total), total}):
        for _ in range(5):          # past the checked replays
            (a, va, _), (b, vb, _) = ask(graphed, observations, n), ask(eager, observations, n)
            assert np.allclose(a, b, atol=1e-5) and np.allclose(va, vb, atol=1e-5)
    assert graphed._graphs and not graphed._eager
    # A replaced network: ``policy`` drops the key's graphs; this one's replays disagree with its eager forward.
    graphed.models[0] = eager.models[0] = networks[1].to('cuda').eval()
    graphed._graphs.clear()
    monkeypatch.setattr(serve_module._Graph, 'run', lambda self: self.output + 1.0)
    (a, *_), (b, *_) = ask(graphed, observations, 3), ask(eager, observations, 3)
    assert np.allclose(a, b, atol=1e-5) and 0 in graphed._eager       # answered eagerly, and eager from now on
    assert 'runs without CUDA graphs' in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_learner_process_serves_eagerly_beside_its_own_gpu_work(observations, monkeypatch):
    """A training's main thread recomputes values on the GPU while the server answers the rollouts (Nov 23: a graph
    capture on the server thread and the learner's forwards failed each other, in every capture mode): a learner
    process (``serve.learner_process``) serves eagerly, and both threads finish."""
    import threading
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    assert Server(device='cuda').graphs
    serve_module.learner_process()
    torch.manual_seed(7)
    network = nets.create('wide', native_spec(), hidden_dim=64, depth=2).to('cuda').eval()
    other = nets.create('wide', native_spec(), hidden_dim=64, depth=2).to('cuda').eval()
    batch = {k: torch.as_tensor(v).to('cuda') for k, v in observations.items()}
    stop, errors = threading.Event(), []

    def learner():
        try:
            with torch.no_grad():
                while not stop.is_set():
                    other.heads(batch)
                    torch.cuda.synchronize()
        except Exception as error:     # pylint: disable=broad-exception-caught
            errors.append(error)
    thread = threading.Thread(target=learner)
    thread.start()
    try:
        server = Server(device='cuda')
        server.models[0] = network
        server.queue = Queue()
        for n in (1, 2, 3, 5, 8):
            ask(server, observations, n)
    finally:
        stop.set()
        thread.join()
    assert not server.graphs and not errors and not server._graphs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
@pytest.mark.parametrize('arch', ['wide', 'hitnet'])
def test_a_lab_trainer_captures_every_bucket_at_its_first_batch_then_replays_beside_its_learner(observations,
                                                                                                monkeypatch, arch):
    """The lab trainer (``learner_process(graphs=True)``, round40.md "Where a teacher's time goes"): the network's
    every batch bucket is captured at its first batch, while nothing else uses the GPU; later batches replay beside
    the learner's own GPU work on another thread and answer as the eager forward does; a later rollout's
    ``serve_copy`` copies the new weights into the same served copy (its graphs kept and reading them), and never
    captures again.  ``TRIFORCE_SERVE_GRAPHS=0`` still serves eagerly.  ``hitnet``: as the lean update's level 2
    trains it (``link_only``), the served copy too."""
    import threading
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    serve_module.learner_process(graphs=True)
    torch.manual_seed(11)
    learner_net = nets.create(arch, native_spec(), hidden_dim=64, depth=2).to('cuda')
    learner_net.link_only = True        # read by hitnet alone

    def logits(server, n):
        return ask(server, observations, n)[0]

    server = Server(device='cuda')
    assert server.graphs and server.capture_all
    server.queue = Queue()
    server._start = lambda: None
    server.serve_copy(learner_net, key='student')
    served = server.models[0]
    first = logits(server, 3)                     # the first rollout: every bucket captured now
    assert {size for _, size in server._graphs} == set(serve_module.GRAPH_BUCKETS)
    eager = Server(device='cuda', graphs=False)
    eager.queue = Queue()
    eager.models[0] = served
    assert np.allclose(first, logits(eager, 3), atol=1e-5)
    batch = {k: torch.as_tensor(v).to('cuda') for k, v in observations.items()}
    stop, errors = threading.Event(), []

    def learner():
        try:
            optimizer = torch.optim.Adam(learner_net.parameters(), lr=1e-2)
            while not stop.is_set():
                heads = learner_net.heads(batch)[0]
                loss = heads.flat().pow(2).mean() + heads.value.pow(2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
        except Exception as error:     # pylint: disable=broad-exception-caught
            errors.append(error)
    thread = threading.Thread(target=learner)
    thread.start()
    try:
        graphs = dict(server._graphs)
        for n in (1, 2, 5, 8, 3):                # replays beside the learner: no capture, no failure
            assert np.allclose(logits(server, n), logits(eager, n), atol=1e-5)
    finally:
        stop.set()
        thread.join()
    assert not errors and not server._eager and server._graphs == graphs
    # The next rollout: the learner's new weights copied into the same served copy, its graphs kept and current.
    with torch.no_grad():
        for parameter in learner_net.parameters():
            parameter.add_(0.05)
    server.serve_copy(learner_net, key='student')
    assert server.models[0] is served and server._graphs == graphs
    assert all(torch.equal(a, b) for a, b in zip(served.state_dict().values(), learner_net.state_dict().values()))
    assert not np.allclose(logits(server, 3), first, atol=1e-5)
    assert np.allclose(logits(server, 3), logits(eager, 3), atol=1e-5)
    monkeypatch.setenv('TRIFORCE_SERVE_GRAPHS', '0')
    assert not Server(device='cuda').graphs and serve_module.serve_mode()['forward'] == 'eager'


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_lab_trainers_server_answers_no_hit_logits(observations, monkeypatch):
    """The lab trainer's server (round40.md "Where a teacher's time goes", the second step) answers no hit logits (a
    training never reads them); the logits and values are the eager forward's for every batch size. A chain's server
    (no learner) answers them; ``TRIFORCE_SERVE_HITS=1`` keeps them in a training."""
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    eager = Server(device='cuda', graphs=False)
    serve_module.learner_process(graphs=True)
    torch.manual_seed(13)
    network = nets.create('wide', native_spec(), hidden_dim=64, depth=2).to('cuda').eval()
    plain = Server(device='cuda')
    monkeypatch.setenv('TRIFORCE_SERVE_HITS', '1')
    hits = Server(device='cuda')
    assert not plain.hits and hits.hits and eager.hits
    for server in (plain, hits, eager):
        server.queue, server.models[0] = Queue(), network
    total = observations['action_mask'].shape[0]
    for n in sorted({1, 3, min(5, total), total}):
        for _ in range(4):          # past the checked replays
            want = ask(eager, observations, n)
            for server in (plain, hits):
                got = ask(server, observations, n)
                assert np.allclose(got[0], want[0], atol=1e-5) and np.allclose(got[1], want[1], atol=1e-5)
                assert got[2] is None if server is plain else got[2].shape == want[2].shape == (n, serve_module.JOINT)
    assert all(server._graphs and not server._eager for server in (plain, hits))


class Digest(LabNet):
    """A toy whose outputs are fingerprints of each observation array, exact on every device (64-bit integer sums): a
    row, an element or an array in another's place changes them."""
    arch = 'test-digest'
    defaults = {'seed': 0}

    def __init__(self, config):
        super().__init__(config)
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        generator = torch.Generator().manual_seed(self.config['seed'])
        for key, space in sorted(self.config.obs_spec.items()):
            weights = torch.randint(-2**62, 2**62, (int(np.prod(space['shape'])),), generator=generator) * 2 + 1
            self.register_buffer(f'w_{key}', weights)

    def heads(self, obs, state=None):
        rows, parts = obs['action_mask'].shape[0], []
        for key in sorted(self.config.obs_spec):
            value = obs[key].reshape(rows, -1)
            bits = value.contiguous().view(torch.int32) if value.dtype == torch.float32 else value
            digest = (bits.long() * getattr(self, f'w_{key}')).sum(dim=1)
            parts += [(digest >> shift) & 0xFFFF for shift in (0, 16, 32, 48)]
        parts = torch.stack(parts, dim=1).float()
        assert parts.shape[1] <= 143, "an array's fingerprint would be cut off"
        kind, direction, duration = torch.nn.functional.pad(parts, (0, 143 - parts.shape[1])).split([11, 88, 44], dim=1)
        hit = torch.nn.functional.pad(parts + 1.0, (352 - parts.shape[1], 0))
        return Heads(kind, direction.reshape(rows, 11, 8), duration.reshape(rows, 11, 4), parts[:, 0] + 2.0,
                     {'hit': hit}), state


def _random_rows(rng, n: int) -> dict:
    """``n`` rows of random values in every observation array, of the layout's shapes and dtypes: no two rows alike."""
    rows = {}
    for key, space in native_spec().items():
        shape = (n, *space['shape'])
        rows[key] = (rng.random(shape) < 0.5 if key == 'action_mask'
                     else rng.standard_normal(shape, dtype=np.float32) if space['vocab'] is None
                     else rng.integers(0, space['vocab'], shape))
    return rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_batches_under_way_together_each_get_their_own_rows_answers(monkeypatch):
    """A chain's server (no learner): batches of two networks by turns, every size up to the largest bucket, fresh
    random arrays each time, two under way at once. Each row's answer is its network's fingerprint of that row's own
    arrays, computed on the CPU, exactly (a graph's own checks compare it with the rows it was given, so they can't see
    a row or an array put in another's place, or a batch's rows replaced before the card has read them)."""
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    server = Server(device='cuda')
    assert server.graphs and server.hits and serve_module.serve_mode()['hits']
    server.queue = Queue()
    networks = [Digest({'obs_spec': native_spec(), 'seed': seed}) for seed in (1, 2)]
    server.models = {i: Digest(network.config).to('cuda').eval() for i, network in enumerate(networks)}
    rng, size = np.random.default_rng(3), Queue.logits_size
    free, under_way = server._flights(), []
    assert len(free) == serve_module.IN_FLIGHT == 2

    def land():
        flight, network, obs = under_way.pop(0)
        free.append(server.land(flight))
        heads, _ = network.heads({key: torch.from_numpy(value) for key, value in obs.items()})
        answer = server.queue.answered.pop()
        assert np.array_equal(answer[:, :size], heads.flat().numpy())
        assert np.array_equal(answer[:, size], heads.value.numpy())
        assert np.array_equal(answer[:, size + 1:], heads.aux['hit'].numpy())
    for turn in range(serve_module.GRAPH_CHECKS + 3):
        for n in (1, 2, 3, 7, 33, serve_module.GRAPH_BUCKETS[-1]):
            for model, network in enumerate(networks):
                obs, flight = _random_rows(rng, n + turn if n < 64 else n), free.pop()
                rows = len(obs['action_mask'])
                pack(flight, obs, rows)
                under_way.append((server.launch(Batch(rows, model=model), flight), network, obs))
                if not free:
                    land()
    while under_way:
        land()
    assert server._graphs and not server._eager


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_rows_answer_moves_in_its_last_digits_alone_with_the_batchs_size(observations, monkeypatch):
    """The same rows through every graph, the generation's network: a logit moves by rounding. A size at which cuDNN
    computes a convolution by another method (from 128 rows on in full precision, below in TF32) moves it a hundred
    times as far, and whole games take another turn."""
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    torch.manual_seed(23)
    server = Server(device='cuda')
    server.queue, server.models[0] = Queue(), nets.create('hitnet', native_spec(), hidden_dim=64).to('cuda').eval()
    most, total = serve_module.GRAPH_BUCKETS[-1], observations['action_mask'].shape[0]
    rows = {key: value[np.arange(most) % total] for key, value in observations.items()}

    def answers(size):
        parts = [ask(server, {key: value[i:] for key, value in rows.items()}, size)[:2] for i in range(0, most, size)]
        return [np.concatenate(part) for part in zip(*parts)]
    alone = answers(1)
    for bucket in serve_module.GRAPH_BUCKETS:
        for got, want in zip(answers(bucket), alone):       # 5e-7 of the largest measured, 2e-4 with 128 rows
            assert np.abs(got - want).max() < 1e-5 * np.abs(want).max(), bucket


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_pool_plays_the_same_with_two_batches_under_way_and_with_more_envs_than_a_batch_holds(states_dir,
                                                                                               monkeypatch):
    """The server's own thread and queue: the same episodes with one batch under way and with two, on 6 envs and on
    more than the largest batch has rows (the first batch held back until every env asks). The network's answers are
    exact, so a row that got another's answer would play another episode."""
    import time
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    monkeypatch.setattr(serve_module, 'GRAPH_BUCKETS', (1, 2, 4, 8))
    envs = 20           # the first batch takes 8 at most, so 12 or more wait for the second
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=20)
    task = _native.EvalTask(config, [('start', seed) for seed in range(envs)], states_dir=str(states_dir))
    plays = []
    for flights, parallel in ((1, 6), (2, 6), (2, envs)):
        monkeypatch.setattr(serve_module, 'IN_FLIGHT', flights)
        server, sizes, under_way = Server(device='cuda'), [], [0, 0]
        launch, land = server.launch, server.land

        def launching(batch, flight, launch=launch, sizes=sizes, under_way=under_way):
            if not sizes:
                time.sleep(1.0)
            sizes.append(len(batch))
            under_way[0] += 1
            under_way[1] = max(under_way)
            return launch(batch, flight)

        def landing(flight, land=land, under_way=under_way):
            under_way[0] -= 1
            return land(flight)
        monkeypatch.setattr(server, 'launch', launching)
        monkeypatch.setattr(server, 'land', landing)
        try:
            plays.append(_play(task, server.policy(Digest({'obs_spec': native_spec(), 'seed': 1})), 'argmax', parallel))
        finally:
            server.close()
        assert server.error is None and under_way == [0, flights]
        assert max(sizes) == 8 if parallel == envs else max(sizes) <= parallel
    assert len(plays[0]) == envs and plays[0] == plays[1] == plays[2]


def test_a_queue_closed_with_rows_taken_fails_every_env_with_the_reason(states_dir):
    """The server is closed while a batch it took waits to be answered: the envs in it, those in line and those still
    playing all fail with the reason, none waits on."""
    import threading
    server = Server(device='cpu')
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=20)
    task = _native.EvalTask(config, [('start', seed) for seed in range(4)], states_dir=str(states_dir))
    pool = _native.EnvPool(task, num_envs=4, threads=4, seed=1)
    taken, gate, launch = threading.Event(), threading.Event(), server.launch
    server.launch = lambda batch, flight: (taken.set(), gate.wait(), launch(batch, flight))[2]
    try:
        pool.play([server.policy(nets.create('wide', native_spec(), hidden_dim=32, depth=1))], act='argmax')
        assert taken.wait(timeout=60)
        server.queue.close('closed by the test')
        with pytest.raises(Exception, match='closed by the test'):
            while not pool.wait_idle(timeout=0.1):
                pool.poll_events()
            pool.poll_events()
        gate.set()
        server._thread.join(timeout=60)
        assert not server._thread.is_alive()
    finally:
        gate.set()
        pool.close()
        server.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_packed_rows_give_the_bits_of_arrays_of_their_own(observations, monkeypatch):
    """The network of the generation (a ``hitnet`` with its hit head) reads its arrays in place out of the packed rows:
    the logits, the values and the hit logits are the floats it gives for the same rows as arrays of their own, bit for
    bit."""
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    torch.manual_seed(19)
    network = nets.create('hitnet', native_spec(), hidden_dim=64).to('cuda').eval()
    server = Server(device='cuda')
    server.queue, server.models[0] = Queue(), network
    total, kept = observations['action_mask'].shape[0], None
    for n, bucket in ((32, 32), (5, 8), (8, 8), (1, 1), (3, 4)):    # a graph computes whole buckets, and so must `want`
        obs = {key: value[(np.arange(n) + n) % total] for key, value in observations.items()}
        # A bucket's rows past the batch are what an earlier batch left there.
        kept = obs if kept is None else {key: np.concatenate([obs[key], kept[key][n:]]) for key in obs}
        with torch.no_grad():
            heads, _ = network.heads({key: torch.from_numpy(value[:bucket]).to('cuda') for key, value in kept.items()})
            want = serve_module._flat(heads).cpu().numpy()[:n]
        for _ in range(serve_module.GRAPH_CHECKS + 1):
            assert np.concatenate([part.reshape(n, -1) for part in ask(server, obs, n)], axis=1).tobytes() \
                == want.tobytes(), n
    assert server._graphs and not server._eager


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_capture_that_runs_out_of_gpu_memory_serves_eagerly_and_the_run_goes_on(observations, monkeypatch,
                                                                                   capsys):
    """A training whose first capture cannot get its GPU memory (the restart's three trainings beside a suite, the
    lead's question of Nov 25): the network is served eagerly from then on with one warning line, the answers are the
    eager forward's, and the GPU stays usable (the capture ended)."""
    monkeypatch.setattr(serve_module, '_LEARNER', {'on': False, 'graphs': False})
    eager = Server(device='cuda', graphs=False)
    serve_module.learner_process(graphs=True)
    torch.manual_seed(17)
    network = nets.create('wide', native_spec(), hidden_dim=64, depth=2).to('cuda').eval()
    heads, calls = network.heads, []

    def short_of_memory(obs, state=None):
        calls.append(torch.cuda.is_current_stream_capturing())
        if calls[-1]:
            raise torch.OutOfMemoryError("CUDA out of memory (the test's)")
        return heads(obs, state)
    monkeypatch.setattr(network, 'heads', short_of_memory)
    server = Server(device='cuda')
    for each in (server, eager):
        each.queue, each.models[0] = Queue(), network
    for n in (3, 5, 1):
        assert np.allclose(ask(server, observations, n)[0], ask(eager, observations, n)[0], atol=1e-5)
    assert any(calls) and 0 in server._eager and not server._graphs
    assert not torch.cuda.is_current_stream_capturing()
    assert (torch.ones(4, device='cuda') * 2).sum().item() == 8.0
    warnings = [line for line in capsys.readouterr().out.splitlines() if 'runs without CUDA graphs' in line]
    assert len(warnings) == 1 and 'OutOfMemoryError' in warnings[0] and 'the run goes on' in warnings[0]


def test_networks_served_from_temporaries_never_share_an_index():
    """``load_model(path)[0].to_native()`` in a loop (``runner.Policies``): each temporary dies at once, and a later
    network may reuse its id; each must keep its own index and weights (Nov 22: chains with several served
    networks played one family's rooms with another's network in about two processes of three)."""
    import gc
    server = Server(device='cpu')
    policies, sums = [], []
    for seed in range(6):
        torch.manual_seed(seed)
        network = nets.create('wide', native_spec(), hidden_dim=32, depth=1)
        sums.append(sum(float(p.detach().abs().sum()) for p in network.parameters()))
        policies.append(server.serve_copy(network))
        del network
        gc.collect()
    try:
        assert len(server.models) == 6 and not server._keys      # every temporary gone, its key forgotten
        served = [sum(float(p.detach().abs().sum()) for p in server.models[i].parameters()) for i in range(6)]
        assert served == sums
        learner = nets.create('wide', native_spec(), hidden_dim=32, depth=1)
        server.serve_copy(learner)
        server.serve_copy(learner)                                  # a live network's rollouts reuse one index
        assert len(server.models) == 7 and server._keys == {id(learner): 6}
        policies.clear()                                            # the chain ends: its networks are freed
        gc.collect()
        server._collect()
        assert list(server.models) == [6] and sorted(server._free) == list(range(6))
    finally:
        server.close()


def test_a_bench_loop_of_served_networks_stays_flat(states_dir, observations):
    """``evaluate_specialist`` loads its checkpoint per bench entry and serves a copy (``to_native``): every copy
    and its CUDA graphs were kept, and Stage52's job #2579 (a 768-wide hitnet) grew to 12 GB and died of CUDA OOM
    after 5320 episodes. Once a network and its policies are gone its index is freed and reused: the served set
    and the GPU memory stay flat, every load answers a recorded batch bit for bit as the first and plays the same
    actions (a play's float sums move in the last digit with how the envs' rows fall into batches)."""
    import gc
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=30)
    task = _native.EvalTask(config, [('start', seed) for seed in range(2)], states_dir=str(states_dir))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    server = Server(device=device, graphs=device == 'cuda')
    torch.manual_seed(7)
    saved = nets.create('wide', native_spec(), hidden_dim=64, depth=2).state_dict()
    n = observations['action_mask'].shape[0]
    packed = torch.zeros((n, Queue.row_bytes), dtype=torch.uint8)
    for name, view in server._views(packed, n).items():
        view.copy_(torch.from_numpy(observations[name]))
    answers, plays, memory = [], [], []

    @torch.no_grad()
    def answer():
        """The served network's answer to the recorded batch, as the server computes it (its graph when it has one;
        no request is in flight: the server thread waits for one)."""
        network = server.models[0]
        if not server.graphs:
            return serve_module._flat(network.heads(server._views(packed, n))[0], server.hits).numpy()
        server._flights()
        server._device_rows[:n].copy_(packed)
        return server._graphed(0, network, n)[:n].cpu().numpy()

    try:
        for _ in range(8):
            network = nets.create('wide', native_spec(), hidden_dim=64, depth=2)
            network.load_state_dict(saved)
            policy = server.serve_copy(network)
            assert policy.model == 0 and server.queue.leases(0) == 1
            answers.append(answer())
            records = _play(task, policy, 'argmax', parallel=2)
            plays.append([(r['outcome'], [v['decisions']['actions'] for v in r['visits']]) for r in records])
            del network, policy
            gc.collect()
            server._collect()
            assert not server.models and not server._graphs and not server._states and not server._keys
            assert server.queue.leases(0) == 0 and server._free == [0]
            if device == 'cuda':
                memory.append(torch.cuda.memory_allocated())
        assert all(np.array_equal(a, answers[0], equal_nan=True) for a in answers)    # no hit head: NaN hit rows
        assert len(plays[0]) == 2 and all(play == plays[0] for play in plays)
        assert len(set(memory)) <= 1, memory
    finally:
        server.close()


def test_a_collection_inside_a_collection_frees_each_index_once():
    """Dropping a freed network may run a finalizer that collects again on the same thread (a dead network's
    ``_forget``): each index is freed once, never twice into ``_free``, and two live networks never share one."""
    import weakref
    server = Server(device='cpu')
    try:
        for index in range(3):
            dropped = torch.nn.Linear(1, 1)
            weakref.finalize(dropped, server._collect)          # runs inside the collection that drops it
            server.models[index] = dropped
            del dropped
        server._orphans, server._next = {0, 1, 2}, 3
        server._collect()
        assert sorted(server._free) == [0, 1, 2] and not server._orphans and not server.models
        live = [nets.create('wide', native_spec(), hidden_dim=32, depth=1) for _ in range(4)]
        indices = [server.serve_copy(network).model for network in live]
        assert sorted(indices) == [0, 1, 2, 3] and not server._free
    finally:
        server.close()


def test_a_freed_index_waits_for_every_policy_and_pool_that_holds_it(states_dir):
    """A network whose key died stays served while an ``ExternalPolicy`` of it lives, and while a pool plays with
    it after that policy is gone (the actor holds its own lease); a new network meanwhile gets another index."""
    import gc
    import threading
    server = Server(device='cpu')
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=20)
    task = _native.EvalTask(config, [('start', seed) for seed in range(2)], states_dir=str(states_dir))
    pool = _native.EnvPool(task, num_envs=2, threads=2, seed=1)
    gate = threading.Event()
    launch = server.launch
    server.launch = lambda batch, flight: (gate.wait(), launch(batch, flight))[1]
    try:
        network = nets.create('wide', native_spec(), hidden_dim=32, depth=1)
        kept = server.serve_copy(network)
        del network
        gc.collect()
        server._collect()
        assert server._orphans == {0} and 0 in server.models          # the policy still holds it
        assert server.serve_copy(other := nets.create('wide', native_spec(), hidden_dim=32, depth=1)).model == 1
        pool.play([kept], act='argmax')                                # its first request waits at the gate
        del kept
        gc.collect()
        server._collect()
        assert server.queue.leases(0) == 1 and 0 in server.models     # the pool's actor holds it
        gate.set()
        records = []
        while not pool.wait_idle(timeout=0.1):
            records += [e['record'] for e in pool.poll_events() if e['type'] == 'eval']
        records += [e['record'] for e in pool.poll_events() if e['type'] == 'eval']
        assert len(records) == 2 and server.error is None
        # The worker drops each finished job (its actor's lease) before it marks the env idle: back from
        # ``wait_idle`` nothing holds the index, before ``close`` (FableServing).
        assert server.queue.leases(0) == 0
        pool.close()
        gc.collect()
        server._collect()
        assert server._free == [0] and 0 not in server.models and server.queue.leases(0) == 0
        assert server.serve_copy(nets.create('wide', native_spec(), hidden_dim=32, depth=1)).model == 0
        assert server._keys[id(other)] == 1
    finally:
        gate.set()
        pool.close()
        server.close()


class _LeaseStub:
    """A queue whose ``leases`` runs ``hook`` once (a finalizer firing inside ``_collect``'s snapshot)."""

    closed = False

    def __init__(self, hook):
        self.hook = hook

    def leases(self, _index):
        hook, self.hook = self.hook, None
        if hook is not None:
            hook()
        return 0

    def close(self, _reason):
        self.closed = True


def test_a_finalizer_orphaning_an_index_while_the_orphans_are_listed_frees_each_once():
    """A cyclic collection inside ``_collect``'s walk over ``_orphans`` may run a dead network's ``_forget`` there,
    which orphans another index and collects again: the walk survives (it walks a copy) and each index is freed once
    (FableServing)."""
    server = Server(device='cpu')
    real = server.queue
    try:
        server._keys = {'dead': 0, 'dying': 1}
        server.models = {0: torch.nn.Linear(1, 1), 1: torch.nn.Linear(1, 1)}
        server._next = 2
        server._forget('dead')                     # index 0 orphaned (the real queue: no lease) and freed
        assert server._free == [0]
        server._free, server._orphans, server.models[0] = [], {0}, torch.nn.Linear(1, 1)
        server.queue = _LeaseStub(lambda: server._forget('dying'))
        server._collect()
        assert sorted(server._free) == [0, 1] and not server._orphans and not server.models and not server._keys
    finally:
        server.queue = real
        server.close()


@pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')     # the thread re-raises it
def test_a_failure_of_the_idle_collection_closes_the_queue():
    """The server thread's idle ``_collect`` runs under the failure handler that answers do: it fails, the queue
    closes with the reason and ``error`` is set, so an env asking afterwards fails instead of waiting forever."""
    import time
    server = Server(device='cpu')

    def broken():
        raise RuntimeError('collect failed')
    server._collect = broken
    server._orphans = {7}
    server._active = time.monotonic() + 60       # an env "active": the thread waits 0.1 s, not an hour
    server._start()
    server._thread.join(timeout=10)
    assert not server._thread.is_alive()
    assert server.queue.closed and isinstance(server.error, RuntimeError)
    server.close()


@pytest.mark.parametrize('where', ['to', 'weights_hash'])
def test_a_failure_inside_policy_frees_its_index_once_the_network_dies(monkeypatch, where):
    """``policy`` raising after its key took an index (the network's ``to``, ``weights_hash``): no lease exists, the
    index is freed once the network dies, and the next network gets exactly one index, that one."""
    import gc
    server = Server(device='cpu')
    try:
        network = nets.create('wide', native_spec(), hidden_dim=32, depth=1)
        if where == 'to':
            original = type(network).to
            calls = []

            def to(self, *args, **kwargs):
                if not calls:
                    calls.append(1)
                    raise RuntimeError('to failed')
                return original(self, *args, **kwargs)
            monkeypatch.setattr(type(network), 'to', to)
        else:
            monkeypatch.setattr(serve_module, 'weights_hash', lambda _network: (_ for _ in ()).throw(
                RuntimeError('hash failed')))
        with pytest.raises(RuntimeError, match='failed'):
            server.serve_copy(network)
        monkeypatch.undo()
        assert list(server._keys.values()) == [0] and server.queue.leases(0) == 0
        del network
        gc.collect()
        assert server._free == [0] and not server._keys and not server.models
        other = nets.create('wide', native_spec(), hidden_dim=32, depth=1)
        assert server.serve_copy(other).model == 0
        assert list(server._keys.values()) == [0] and not server._free and server._next == 1
    finally:
        server.close()


EXIT_WHILE_PLAYING = """
import sys, time
import torch
from triforce import _native, nets
from tests.networks import native_spec
torch.set_num_threads(2)
config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=400)
task = _native.EvalTask(config, [('start', seed) for seed in range(64)], states_dir=sys.argv[1])
pool = _native.EnvPool(task, num_envs=8, threads=8, seed=1)
networks = [nets.create('wide', native_spec(), hidden_dim=1024, depth=4) for _ in range(3)]
policies = [network.to_native() for network in networks]
pool.play([policies[0]], act='argmax')
time.sleep(1.0)
print('exiting', flush=True)
"""


def test_a_process_ends_cleanly_while_its_served_networks_are_still_playing(states_dir):
    """A chain's process ends with its pool and the server's thread busy (several served networks, eight envs on
    a network slow enough on the CPU that the thread is nearly always inside torch): the exit code is 0. Before
    ``serve._close_servers`` the interpreter ended the daemon thread inside torch's C++ and the process died with
    "terminate called without an active exception" (gen18's chain job #2626, after its 100 runs; 7 exits of 10
    here, and one hung), so a job that had done its work was marked failed."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
    for _ in range(3):
        done = subprocess.run([sys.executable, '-c', EXIT_WHILE_PLAYING, str(states_dir)],
                              cwd=Path(__file__).parents[1], env=env, capture_output=True, text=True, timeout=120,
                              check=False)
        assert done.returncode == 0 and 'exiting' in done.stdout, (done.returncode, done.stderr[-2000:])
        assert 'terminate called' not in done.stderr


EXIT_WHILE_LEARNING = """
import sys, tempfile, time
import torch
from triforce import _native, nets
from triforce.nets.serve import learner_process
from triforce.ppo import Collector
from tests.networks import native_spec
torch.set_num_threads(2)
learner_process(graphs=True)
config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=400)
task = _native.TrainTask(config, tempfile.mkdtemp(), states_dir=sys.argv[1])
pool = _native.EnvPool(task, num_envs=8, threads=8, seed=1)
network = nets.create('wide', native_spec(), hidden_dim=1024, depth=4)
collector = Collector(pool, 4096, 0.99, 0.95)
collector.start(network)            # a daemon thread inside pool.rollout([served]), as a training's
time.sleep(1.0)
print('exiting', flush=True)
"""


def test_a_learner_process_ends_cleanly_while_its_rollout_thread_plays(states_dir):
    """A training's shape (``ppo.Collector``, ``lab.collect``): the process ends while a daemon thread sits inside
    ``pool.rollout([served copy])`` and the server's thread answers it: exit code 0, no hang."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
    for _ in range(3):
        done = subprocess.run([sys.executable, '-c', EXIT_WHILE_LEARNING, str(states_dir)],
                              cwd=Path(__file__).parents[1], env=env, capture_output=True, text=True, timeout=120,
                              check=False)
        assert done.returncode == 0 and 'exiting' in done.stdout, (done.returncode, done.stderr[-2000:])
        assert 'terminate called' not in done.stderr


def test_every_server_is_closed_and_its_thread_joined_at_exit(monkeypatch):
    """``_close_servers`` (atexit): each live server's queue closed and its thread ended before the interpreter
    finalizes."""
    import weakref
    monkeypatch.setattr(serve_module, '_SERVERS', weakref.WeakSet())   # this test's servers only
    servers = [Server(device='cpu') for _ in range(2)]
    for server in servers:
        server.policy(nets.create('wide', native_spec(), hidden_dim=32, depth=1))
    assert all(server._thread.is_alive() for server in servers)
    serve_module._close_servers()
    assert all(server.queue.closed and not server._thread.is_alive() for server in servers)


def test_architectures_side_by_side_save_load_and_play(states_dir, tmp_path):
    assert nets.names()[0] == 'zelda' and {'wide', 'gru', 'hithead'} <= set(nets.names())
    wide = nets.create('wide', native_spec(), hidden_dim=64, depth=2)
    zelda = nets.create('zelda', native_spec())
    assert nets.arch_of(wide.config.to_dict()) == 'wide' and 'arch' not in zelda.config.to_dict()
    for name, network in (('wide', wide), ('zelda', zelda)):
        path = save_checkpoint('ow-start', name, network, root=tmp_path)
        loaded, checkpoint = load_model(path)
        assert type(loaded) is type(network)
        assert checkpoint['model_config'] == network.config.to_dict()
        for key, value in network.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], value)
    with pytest.raises(ValueError):
        nets.create('wide', native_spec(), width=3)
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=20)
    for name in ('wide', 'zelda'):
        result = evaluate_specialist(config, tmp_path / 'ow-start' / name, episodes_per_state=3, parallel=3, seed=2,
                                     states_dir=states_dir, act=ACT, clips='on')
        assert result['episodes'] == 3 and all(0 < r['steps'] <= 20 for r in result['records'])
