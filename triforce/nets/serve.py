"""Serving torch networks to the pool's workers (docs/lab.md "How an experimental network acts").

A ``Server`` owns one ``_native.ExternalQueue`` and a thread that loops: take the rows waiting for one network
(``ExternalQueue.take``: packed observations, straight into page-locked memory), copy them to the device, run the
network on them (``LabNet.heads``; any module with that method, ``ZeldaPolicy`` too) and answer the logits, the values
and the hit head's logits per joint action (``aux['hit']``; NaN for a network without one: the replay's DECISIONS
record the danger of those that have one). On the GPU up to ``IN_FLIGHT`` batches are under way at once: while the card
computes one the thread takes and launches the next, and it sleeps while the card works. The workers pick the actions
in Rust from the logits, by the act mode, with the keyed noise (``policy::logits``). ``Server.policy(network)`` is the
network as a policy for ``EnvPool.play`` / ``EnvPool.rollout`` (beside Rust ``_native.Policy`` objects in the same
call).

Recurrent networks: the state of each env (the queue's ``slot``) is kept here and starts over at a job's step 0 or a
new job; a bootstrap request (a truncation's value) reads the state without advancing it.

The thread runs while the process lives (a daemon); a failure in a network closes the queue, so every waiting env
fails with the error instead of hanging.  At exit every server is closed and its thread joined before the
interpreter finalizes (``_close_servers``): a daemon thread still inside a torch op then was ended by the
interpreter mid-op (Python 3.12 ends it as it takes the GIL back, inside torch's C++), and the process died with
"terminate called without an active exception" after its work was done (Nov 27, gen18's chain job #2626).
"""
import atexit
import copy
import ctypes
import hashlib
import json
import os
import threading
import time
import weakref
from collections import deque
from typing import Optional

import numpy as np
import torch

from .. import _native
from ..actions import NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS
from ..model import WAND_KEY

POLL_SECONDS = 0.1          # the thread looks up this often while requests keep coming (a freed network, ``_collect``)
ACTIVE_SECONDS = 1.0        # ... for this long after the last batch
IDLE_SECONDS = 3600.0       # after that it blocks this long for a request (``close`` wakes it)
CPU_THREADS = 4             # torch threads when serving on the CPU
# Batch sizes a CUDA graph is captured for; the last is the largest batch, so that one method computes every row: with
# PyTorch's default (``torch.backends.cudnn.allow_tf32``) cuDNN takes TF32 for the tile grid's convolutions at each size
# to 64 (error 1e-3), and full precision for one of them at 128. A logit then moves by up to 2e-3 with the size of its
# batch, where the sizes to 64 agree within 1e-5: 36 of 500 whole games took another turn (docs/performance.md "One
# process").
GRAPH_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
IN_FLIGHT = 2               # batches under way at once on the GPU
GRAPH_CHECKS = 3            # a new graph's first replays are compared with the eager forward on the same rows
GRAPH_TOLERANCE = 1e-4      # ... and must agree within this (a graph replays the captured kernels; 0 measured)
JOINT = NUM_KINDS * NUM_DIRECTIONS * NUM_DURATIONS     # hit logits per row (``kind * 32 + direction * 4 + duration``)


def serve_device() -> torch.device:
    """``$TRIFORCE_SERVE_DEVICE`` (cpu | cuda), else cuda when available."""
    name = os.environ.get('TRIFORCE_SERVE_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def serve_half() -> bool:
    """``$TRIFORCE_SERVE_HALF=1``: run served networks in half precision on the GPU (autocast float16; measured in
    docs/lab.md "Acting speed"; the logits differ from float32 within the half's precision)."""
    return os.environ.get('TRIFORCE_SERVE_HALF', '') not in ('', '0')


def flag(name: str, default: bool) -> bool:
    """An on/off environment switch: unset is ``default``; '', '0' are off; anything else on (every ``TRIFORCE_*``
    on/off switch of serving and training reads it)."""
    value = os.environ.get(name)
    return default if value is None else value not in ('', '0')


def name_os_thread(name: str):
    """Names the calling thread for the OS (``/proc/<pid>/task/<tid>/comm``, top, perf; 15 bytes at most), so a
    sampler tells the server thread from the process's other Python threads (Perf56: its own time is measured)."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_NAME, ctypes.c_char_p(name.encode()[:15]), 0, 0, 0)
    except (OSError, AttributeError):       # no prctl (not Linux): the name is only for observers
        pass


PR_SET_NAME = 15        # prctl(2): name the calling thread


_LEARNER = {'on': False, 'graphs': False}


def learner_process(graphs: bool = False):
    """Marks this process as one whose own threads use the GPU while the server serves (a training, a recording).
    A CUDA graph capture on the server thread cannot coexist with another thread's GPU work in the same process
    (Nov 23: a training's value recompute and the capture failed each other with cudaErrorStreamCaptureUnsupported,
    in every capture mode, f8def785), so a learner's server captures only where nothing else uses the GPU:
    ``graphs`` (the lab trainer, round40.md "Where a teacher's time goes"): each network's every batch-size bucket
    at its first batch (a training's first rollout, while the learner waits for it), never later, and the training's
    later rollouts copy the new weights into the same served copy (``Server.serve_copy``), so its graphs stay valid;
    without (a recording, ``triforce train``): eager, as before."""
    _LEARNER.update(on=True, graphs=graphs)


def serve_graphs() -> bool:
    """CUDA graphs for served networks: on by default on the GPU, in a learner process only as
    ``learner_process(graphs=True)`` sets, and off with ``$TRIFORCE_SERVE_GRAPHS=0``."""
    if _LEARNER['on'] and not _LEARNER['graphs']:
        return False
    return os.environ.get('TRIFORCE_SERVE_GRAPHS', '1') not in ('', '0')


def serve_mode() -> dict:
    """How this process serves its networks, for a run's manifest (``training.serve``): ``graphs`` (CUDA graphs
    replayed) or ``eager``, the device, the precision and whether the answers carry the hit logits (``hits``; a
    learner's with graphs don't)."""
    device = serve_device()
    graphs = serve_graphs() and device.type == 'cuda'
    capture_all = graphs and _LEARNER['on']
    return {'forward': 'graphs' if graphs else 'eager', 'device': device.type,
            'half': serve_half() and device.type == 'cuda',
            'hits': not capture_all or flag('TRIFORCE_SERVE_HITS', False)}


def _bucket(rows: int) -> int:
    return next(b for b in GRAPH_BUCKETS if b >= rows)


class _Graph:
    """One network's forward at one batch size, captured as a CUDA graph: it reads the server's rows on the device in
    place (``inputs``: ``Server._views`` of the batch size) and leaves the logits, value (and with ``hits`` the hit
    logits) side by side in ``output``. A replay launches the captured kernels in one call, so it costs a fraction of a
    millisecond where the eager forward's Python and launches cost 4-5 (docs/lab.md "Acting speed")."""

    def __init__(self, network, inputs: dict, half: bool, hits: bool = True):
        self.network, self.inputs, self.half, self.hits = network, inputs, half, hits
        torch.cuda.synchronize()        # nothing of an earlier batch under way beside the capture
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):      # warm-up off the default stream (lazy initialisation, cuBLAS workspaces)
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.forward()
        self.checks = GRAPH_CHECKS

    def forward(self) -> torch.Tensor:
        """The eager forward on the same rows."""
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
            heads, _ = self.network.heads(self.inputs)
        return _flat(heads, self.hits)

    def run(self) -> torch.Tensor:
        self.graph.replay()
        return self.output


class _Flight:
    """One batch under way: its packed rows and its answers in host memory (page-locked for the GPU, whose copies then
    run by themselves), and when the card is done with it."""

    def __init__(self, row_bytes: int, answer: int, cuda: bool):
        self.rows = torch.empty((GRAPH_BUCKETS[-1], row_bytes), dtype=torch.uint8, pin_memory=cuda)
        self.answers = torch.empty((GRAPH_BUCKETS[-1], answer), dtype=torch.float32, pin_memory=cuda)
        self.taking, self.answering = self.rows.numpy(), self.answers.numpy()
        # Blocking: the waiting thread sleeps. By default CUDA spins, half of this thread's time until Dec 26, on a
        # processor a game could use (docs/performance.md "One process").
        self.done = torch.cuda.Event(blocking=True) if cuda else None
        self.batch = None


def _flat(heads, hits: bool = True) -> torch.Tensor:
    """The logits, the value and (``hits``) the hit head's logits per joint action (NaN without one) side by side
    (one copy back)."""
    flat = heads.flat().float()
    parts = [flat, heads.value.float().unsqueeze(-1)]
    if hits:
        hit = heads.aux.get('hit')
        parts.append(torch.full((flat.shape[0], JOINT), float('nan'), device=flat.device) if hit is None
                     else hit.float())
    return torch.cat(parts, dim=-1)


def weights_hash(network: torch.nn.Module) -> int:
    """64 bits identifying the architecture and the weights (records' model hash for a served network)."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(json.dumps(network.config.to_dict(), sort_keys=True, default=str).encode())
    for name, value in sorted(network.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().to('cpu', torch.float32).contiguous().numpy().tobytes())
    return int.from_bytes(digest.digest(), 'little')


class Server:
    """Serves networks to pools through one queue (the module docstring)."""

    def __init__(self, device=None, threads: int = CPU_THREADS, half: Optional[bool] = None,
                 graphs: Optional[bool] = None, wand: bool = False):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.device = torch.device(device) if device is not None else serve_device()
        self.half = (serve_half() if half is None else half) and self.device.type == 'cuda'
        # CUDA graphs (``_Graph``) for networks without recurrent state, per batch size bucket; a network whose
        # capture fails or whose replay disagrees with its eager forward is served eagerly from then on.
        self.graphs = (serve_graphs() if graphs is None else graphs) and self.device.type == 'cuda'
        self._graphs: dict[tuple[int, int], _Graph] = {}
        self._eager: set[int] = set()
        # In a learner process with graphs (``learner_process``): each network's buckets are captured all at once at
        # its first batch (``_captured``) and never later; ``serve_copy`` keeps one copy a key, the weights copied in.
        self.capture_all = self.graphs and _LEARNER['on']
        self._captured: set[int] = set()
        self._copies: dict = {}
        # The lab trainer's server (``capture_all``) answers no hit logits: a training never reads them (a play's
        # records do, `Decided.danger`); ``$TRIFORCE_SERVE_HITS=1`` keeps them.
        self.hits = not self.capture_all or flag('TRIFORCE_SERVE_HITS', False)
        # A measurement (``$TRIFORCE_SERVE_ALTERNATE=1``, round40.md "Where a teacher's time goes"): a learner's
        # rollouts alternate between the graphs and the eager forward, the first with graphs,
        # so both are timed under the same load; ``replaying`` says which the current rollout serves with.
        self.alternate = self.capture_all and os.environ.get('TRIFORCE_SERVE_ALTERNATE', '') not in ('', '0')
        self.replaying = self.graphs
        # ``$TRIFORCE_SERVE_AUDIT=1``: every graphed answer checked against the eager forward (``_audit``).
        self.audit: Optional[dict] = ({'rows': 0, 'max_diff': 0.0, 'flips': 0} if os.environ.get(
            'TRIFORCE_SERVE_AUDIT', '') not in ('', '0') else None)
        if self.device.type == 'cpu':
            # torch's default (every core) contends with the pool's workers: measured 4 decisions/s on 10 envs.
            torch.set_num_threads(threads)
        self.queue = _native.ExternalQueue(wand)
        self._active = 0.0                      # when the last batch came
        self._free_flights: Optional[list[_Flight]] = None      # ``_flights``
        self._device_rows: Optional[torch.Tensor] = None        # the batch being computed, packed (``_views``)
        self.models: dict[int, torch.nn.Module] = {}
        self._keys: dict = {}
        self._states: dict[tuple[int, int], tuple[int, torch.Tensor]] = {}
        # A served network whose key died (``serve_copy``'s default key: its network) waits in ``_orphans`` until
        # no policy or pool holds its index (``queue.leases``); then its copy, graphs and states are dropped and
        # the index goes to ``_free`` for the next new key (a bench loading a checkpoint per entry stays flat).
        self._orphans: set[int] = set()
        self._free: list[int] = []
        self._next = 0
        # Reentrant: a finalizer (``_forget``) may run in this thread while it holds the lock (a collection).
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self.native_id: Optional[int] = None    # the answering thread's OS id, once it runs (its /proc schedstat)
        self.error: Optional[BaseException] = None
        _SERVERS.add(self)
        self.batches = 0
        self.rows = 0
        self.busy = 0.0                         # seconds with a batch under way: the server thread's load
        self.graph_bytes = 0                    # GPU memory the learner's captures took (``capture_all``)
        self._graph_bytes: dict[int, int] = {}  # ... per index (given back when the index is freed)

    def policy(self, network: torch.nn.Module, key=None):
        """``network`` (moved to the server's device, eval mode) as an ``_native.ExternalPolicy``.  The same
        ``key`` (default: the network object) reuses its model index and replaces the network there; a new key
        gets an index no live policy or pool holds (a freed one, ``_collect``, or a new one).  The same object
        served again at its index keeps its CUDA graphs.  Served here the network itself is held at its index for
        the server's life (its id, the default key, names no other object meanwhile) and never freed: a loop that
        serves network after network uses ``serve_copy`` (freed once the network and its policies are gone)."""
        key = id(network) if key is None else key
        with self._lock:
            self._collect()
            index = self._keys.get(key)
            if index is None:
                if self._free:
                    index = self._free.pop()
                else:
                    index, self._next = self._next, self._next + 1
                self._keys[key] = index
            same = self.models.get(index) is network
            self.models[index] = network.to(self.device).eval()
            self._states = {k: v for k, v in self._states.items() if k[0] != index}
            if not same:
                self._graphs = {k: v for k, v in self._graphs.items() if k[0] != index}
                self._eager.discard(index)
                self._captured.discard(index)
                self.graph_bytes -= self._graph_bytes.pop(index, 0)
        self._start()
        spec = getattr(getattr(network, 'config', None), 'obs_spec', None)      # a script says nothing of its inputs
        return self.queue.policy(index, weights_hash(network), wand=None if spec is None else WAND_KEY in spec)

    def serve_copy(self, network: torch.nn.Module, key=None):
        """``policy`` of a frozen copy of ``network`` (``key`` default: the network object, so a training run's
        rollouts reuse one index and the copy before is dropped).  The default key lives as long as ``network``:
        once it is gone its id may name another network (``load_model(path)[0].to_native()`` in a loop), which
        must get its own index, never replace the one served for the network that died.  With ``capture_all`` the
        key's copy is kept and the weights are copied into it (its graphs read them in place; call it only while
        none of its rows is being served: a training starts its rollout after the last one ended)."""
        if key is None:
            key = id(network)
            if key not in self._keys:
                weakref.finalize(network, self._forget, key)
        kept = self._copies.get(key) if self.capture_all else None
        if (kept is not None and type(kept) is type(network)
                and kept.state_dict().keys() == network.state_dict().keys()):
            kept.load_state_dict(network.state_dict())
            if self.alternate:
                self.replaying = not self.replaying
            return self.policy(kept, key)
        served = copy.deepcopy(network)
        if self.capture_all:
            self._copies[key] = served
        return self.policy(served, key)

    def _forget(self, key):
        """``key``'s network died: its index can no longer be served to a new policy; it is freed once nothing
        holds it (``_collect``)."""
        with self._lock:
            self._copies.pop(key, None)
            index = self._keys.pop(key, None)
            if index is not None:
                self._orphans.add(index)
            self._collect()

    def _collect(self):
        """Frees every orphaned index no policy or pool actor holds any more: its network, CUDA graphs, recurrent
        states; the index is reused.  Nothing can ask for it (an asking env's actor holds its lease till answered),
        so the answering thread never meets a freed index.  Reentrant: dropping a network or its graphs (or a cyclic
        collection while the list is built) may run a finalizer (``_forget``) that orphans and collects again on this
        thread; the loop walks a copy of ``_orphans``, and each index is checked again (still orphaned, no lease) and
        taken out of ``_orphans`` before anything is dropped, so it is freed once."""
        with self._lock:
            for index in list(self._orphans):
                # Membership last: anything before it (the lease query too) may run a finalizer that frees it.
                if self.queue.leases(index) != 0 or index not in self._orphans:
                    continue
                self._orphans.discard(index)
                self.models.pop(index, None)
                for key in [k for k in list(self._graphs) if k[0] == index]:
                    self._graphs.pop(key, None)
                for key in [k for k in list(self._states) if k[0] == index]:
                    self._states.pop(key, None)
                self._eager.discard(index)
                self._captured.discard(index)
                self.graph_bytes -= self._graph_bytes.pop(index, 0)
                self._free.append(index)

    def _start(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name='net-server', daemon=True)
            self._thread.start()

    def _loop(self):
        # Any failure here (an answer, an idle collection) closes the queue: an env asking afterwards fails with the
        # reason rather than waiting for a thread that is gone.
        name_os_thread('net-server')
        self.native_id = threading.get_native_id()
        try:
            under_way: deque[_Flight] = deque()
            free = self._flights()
            while not self.queue.closed:
                # Whatever waits goes along at once; with nothing waiting the oldest batch is seen to. A batch gathers
                # its rows by itself, while the card works on the ones before it. With no env active the thread blocks
                # until a request comes (Nov 23: an idle server woke ten times a second, per served network).
                timeout = (0.0 if under_way else POLL_SECONDS if time.monotonic() - self._active < ACTIVE_SECONDS
                           else IDLE_SECONDS)
                batch = self.queue.take(free[-1].taking, timeout)
                began = time.monotonic()
                if batch is not None:
                    self._active = began
                    under_way.append(self.launch(batch, free.pop()))
                elif not under_way:
                    if self._orphans:
                        self._collect()
                    continue
                if batch is None or not free:
                    free.append(self.land(under_way.popleft()))
                self.busy += time.monotonic() - began
        except BaseException as error:  # pylint: disable=broad-exception-caught
            self.error = error
            self.queue.close(f"the network server failed: {type(error).__name__}: {error}")
            raise

    def _flights(self) -> list:
        """The batches not under way, made at the first call: host memory for ``IN_FLIGHT`` batches, and one set of rows
        on the device, whose graphs read them there (the card computes one batch after the other)."""
        with self._lock:
            if self._free_flights is None:
                cuda = self.device.type == 'cuda'
                width = self.queue.logits_size + 1 + (JOINT if self.hits else 0)
                if cuda:
                    self._device_rows = torch.zeros((GRAPH_BUCKETS[-1], self.queue.row_bytes), dtype=torch.uint8,
                                                    device=self.device)
                self._free_flights = [_Flight(self.queue.row_bytes, width, cuda)
                                      for _ in range(IN_FLIGHT if cuda else 1)]
            return self._free_flights

    def _views(self, rows: torch.Tensor, count: int) -> dict:
        """The first ``count`` packed rows as the observation's arrays, in place."""
        return {name: rows[:count, at:at + int(np.prod(shape)) * getattr(torch, dtype).itemsize]
                .view(getattr(torch, dtype)).view(count, *shape) for name, shape, dtype, at in self.queue.packed}

    @torch.no_grad()
    def launch(self, batch, flight: _Flight) -> _Flight:
        """Starts ``batch`` (an ``ExternalQueue.take`` into ``flight``) on the device; ``land`` answers it."""
        count, model = len(batch), batch.model
        network, rows = self.models[model], flight.rows
        if self._device_rows is not None:
            rows = self._device_rows
            rows[:count].copy_(flight.rows[:count], non_blocking=True)
        state = self._state_rows(network, batch)
        out = self._graphed(model, network, count) if state is None and self.graphs and self.replaying else None
        if out is None:
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
                heads, state = network.heads(self._views(rows, count), state)
            out = _flat(heads, self.hits)
            if state is not None:
                self._keep_states(batch, state)
        flight.answers[:count].copy_(out[:count], non_blocking=True)
        if flight.done is not None:
            flight.done.record()
        flight.batch = batch
        return flight

    def land(self, flight: _Flight) -> _Flight:
        """Waits for the card and answers ``flight``'s rows; it is free then."""
        if flight.done is not None:
            flight.done.synchronize()
        batch, flight.batch = flight.batch, None
        self.batches += 1
        self.rows += len(batch)
        self.queue.answer(batch, flight.answering)
        return flight

    def _graphed(self, model: int, network, count: int) -> Optional[torch.Tensor]:
        """The first ``count`` rows on the device through ``network``'s CUDA graph for their bucket (the rows after
        them, an earlier batch's, are computed too and not read; rows are independent); None when it is served eagerly
        (a network marked eager).  A capture that fails, or one of a graph's first replays that disagrees with the
        eager forward on the same rows, marks the network eager with a warning."""
        if model in self._eager:
            return None
        bucket = _bucket(count)
        graph = self._graphs.get((model, bucket))
        try:
            if graph is None:
                if model in self._captured:
                    return None
                graph = self._capture(model, network, bucket)
            out = graph.run()
            if self.audit is not None:
                self._audit(network, count, out[:count])
            if graph.checks:
                graph.checks -= 1
                eager = graph.forward()[:count]
                if not torch.allclose(out[:count], eager, atol=GRAPH_TOLERANCE, rtol=GRAPH_TOLERANCE, equal_nan=True):
                    raise RuntimeError(
                        f"graph and eager forward differ by {float((out[:count] - eager).abs().max()):.3g}")
            return out
        except Exception as error:     # pylint: disable=broad-exception-caught
            self._eager.add(model)
            self._graphs = {k: v for k, v in self._graphs.items() if k[0] != model}
            self.graph_bytes -= self._graph_bytes.pop(model, 0)
            print(f"triforce: warning: served network {model} runs without CUDA graphs from now on (served eagerly, "
                  f"the run goes on): {type(error).__name__}: {error}", flush=True)
            return None

    def _capture(self, model: int, network, bucket: int) -> _Graph:
        """The graph of ``network`` for ``bucket`` rows.  A learner process (``capture_all``) captures nothing beside
        its learner's GPU work: every bucket now, at the network's first batch, none later."""
        def capture(size: int):
            self._graphs[(model, size)] = _Graph(network, self._views(self._device_rows, size), self.half, self.hits)
        if not self.capture_all:
            capture(bucket)
            return self._graphs[(model, bucket)]
        self._captured.add(model)
        reserved = torch.cuda.memory_reserved(self.device)
        for size in GRAPH_BUCKETS:
            capture(size)
        grown = torch.cuda.memory_reserved(self.device) - reserved
        self.graph_bytes += grown
        self._graph_bytes[model] = grown
        print(f"triforce: served network {model}: {len(GRAPH_BUCKETS)} CUDA graphs captured (batches of "
              f"{', '.join(map(str, GRAPH_BUCKETS))} rows; never more), {grown / 2 ** 20:.0f} MB of GPU memory",
              flush=True)
        return self._graphs[(model, bucket)]

    def _audit(self, network, count: int, graphed: torch.Tensor):
        """``$TRIFORCE_SERVE_AUDIT=1`` (round40.md "Where a teacher's time goes"): every graphed answer against the
        eager forward the server would have run on the same rows (unpadded), into ``audit``: rows, the largest
        difference of a logit or value, and the decisions whose pick differs, kind, direction then duration head by
        head as the Rust actor picks (``policy::logits``: the legal logits plus one Gumbel draw shared by both)."""
        obs = self._views(self._device_rows, count)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
            eager = _flat(network.heads(obs)[0], self.hits)
        a, b = graphed.float().cpu().numpy(), eager.float().cpu().numpy()
        size = self.queue.logits_size
        both = np.isfinite(a[:, :size + 1]) & np.isfinite(b[:, :size + 1])
        self.audit['rows'] += count
        self.audit['max_diff'] = max(self.audit['max_diff'], float(np.abs(a[:, :size + 1] - b[:, :size + 1])[both]
                                                                   .max(initial=0.0)))
        mask = obs['action_mask'].cpu().numpy()
        noise = -np.log(-np.log(np.random.default_rng(self.audit['rows']).uniform(1e-12, 1.0, a[:, :size].shape)))

        def pick(logits, i, lo, hi) -> int:
            return int(np.where(mask[i, lo:hi], logits[i, lo:hi] + noise[i, lo:hi], -np.inf).argmax())
        kinds, dirs, durations = NUM_KINDS, NUM_DIRECTIONS, NUM_DURATIONS
        for i in range(count):
            kind = pick(a, i, 0, kinds)
            same = kind == pick(b, i, 0, kinds)
            if same:
                d0, u0 = kinds + kind * dirs, kinds + kinds * dirs + kind * durations
                same = (pick(a, i, d0, d0 + dirs) == pick(b, i, d0, d0 + dirs)
                        and pick(a, i, u0, u0 + durations) == pick(b, i, u0, u0 + durations))
            self.audit['flips'] += int(not same)

    def _state_rows(self, network, batch) -> Optional[torch.Tensor]:
        fresh = network.initial_state(len(batch)) if hasattr(network, 'initial_state') else None
        if fresh is None:
            return None
        fresh = fresh.to(self.device)
        for i, (slot, job, step, bootstrap) in enumerate(zip(batch.slot, batch.job, batch.step, batch.bootstrap)):
            kept = self._states.get((batch.model, slot))
            if kept is not None and (bootstrap or (step > 0 and kept[0] == job)):
                fresh[i] = kept[1]
        return fresh

    def _keep_states(self, batch, state: torch.Tensor):
        for i, (slot, job, bootstrap) in enumerate(zip(batch.slot, batch.job, batch.bootstrap)):
            if not bootstrap:
                self._states[(batch.model, slot)] = (job, state[i].detach())

    def close(self, reason: str = "the network server stopped"):
        """Fails every waiting and later request and ends the thread."""
        self.queue.close(reason)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()


_SERVERS: 'weakref.WeakSet[Server]' = weakref.WeakSet()


@atexit.register
def _close_servers():
    """Closes every live server and joins its thread while the interpreter still runs (atexit runs before it
    finalizes): no daemon thread of ours is inside torch when it does.  A pool still playing then fails its
    waiting envs with the reason (the process is ending)."""
    for server in list(_SERVERS):
        server.close("the process is exiting")


_DEFAULTS: dict[bool, Server] = {}


def default_server(wand: bool = False) -> Server:
    """The process's server (created on first use) for the pools without the wand's observation keys, or with
    ``wand`` for those with them (``EnvPool.wand``): a queue holds one layout."""
    server = _DEFAULTS.get(wand)
    if server is None or server.queue.closed:
        server = _DEFAULTS[wand] = Server(wand=wand)
    return server


def running_server() -> Optional[Server]:
    """The server a training's rollouts use, None when none serves: its tasks are all with the wand or all without
    (``lab.recipe.check_obs_agree``)."""
    return next(iter(_DEFAULTS.values()), None)
