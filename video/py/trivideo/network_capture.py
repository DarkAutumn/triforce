"""The network that plays a replay's run, seen deciding: run as a script under the code that played the run (its
commit, exported and built by `trivideo.network`), never imported by `trivideo`.

    python network_capture.py REPLAY OUT

The run is played again from the replay's start with every action forced to the one it recorded (a server of the
pool's external networks answers each decision with logits that leave only that action), so the game goes exactly
as it went (checked: the inputs are the replay's, frame for frame); each decision's observation is kept. The network
then runs on those observations with hooks (checked: its distributions are the recorded ones), and OUT gets, per
decision: the inputs, the grid encoder's conv maps, the attention layers' tokens and Link's attention, the towers'
activations, the outputs, the map's saliency (how much each tile cell moved the action taken: gradient times input
at the tile embedding) and the strongest links between the towers' layers (weight times activation).

OUT: `TFNET1\\n`, a little-endian u32 header length, the header (JSON: `decisions`, `arrays` each with `name`,
`dtype`, `shape`, `offset` from the data's start, `scale` for quantized ones: value = q / 127 * scale for int8, q /
255 * scale for uint8; plus `layout`), then the arrays."""

import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from triforce import _native, paths, replay as treplay
from triforce.actions import NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS
from triforce.registry import load_model
from triforce.runner import ChainPool, Policies, Route

K, D, U = NUM_KINDS, NUM_DIRECTIONS, NUM_DURATIONS
# The recorded distributions' least log-probability (a byte of 254 sixteenths), and how far the network's may be from
# them: half a sixteenth of rounding and the float noise of another machine's arithmetic.
RECORD_FLOOR = -254 / 16
TOLERANCE = 0.1
BATCH = 128
EDGES = 48          # strongest links kept between two tower layers, per decision
MAGIC = b"TFNET1\n"


class CaptureError(RuntimeError):
    pass


def resimulate(replay: "_native.Replay", data: bytes) -> tuple[dict, Path, int]:
    """The run played again with its recorded actions: each decision's observation (key -> [N, ...]), the
    checkpoint, and how many decisions the replay records."""
    meta = replay.meta
    meta = json.loads(meta) if isinstance(meta, str) else meta
    source = replay.source
    if source.get("kind") != "power-on":
        raise CaptureError(f"the run starts from {source}; only a power-on start is played again")
    recorded = replay.decisions()
    actions = np.asarray(recorded["action"])
    models = meta["models"]
    checkpoints = {m["checkpoint_sha1"] for m in models}
    if len(checkpoints) != 1:
        raise CaptureError(f"the run is played by {len(checkpoints)} networks; one network is shown")
    first = models[0]
    ckpt = paths.run_dir(first["family"], first["run"]) / "ckpt.pt"
    if hashlib.sha1(ckpt.read_bytes()).hexdigest() != first["checkpoint_sha1"]:
        raise CaptureError(f"{ckpt} is not the checkpoint the run was played with")
    names = [m["name"] for m in models]
    policies = Policies(checkpoints={n: str(ckpt) for n in names}, route=meta["route"])
    route = Route.load(meta["route"], power_on={"name": source["name"], "delay": source["delay"]})
    queue = _native.ExternalQueue()
    size = queue.logits_size
    policies.policies = [queue.policy(0, 1)] * len(policies.policies)
    kept: list[dict] = []
    state: dict = {"stop": False, "error": None}

    def forced(action) -> np.ndarray:
        row = np.full(size, -1e9, dtype=np.float32)
        k, d, u = (int(x) for x in action)
        row[k] = row[K + k * D + d] = row[K + K * D + k * U + u] = 0.0
        return row

    def serve():
        try:
            while not state["stop"]:
                batch = queue.take(timeout=0.5, gather=0.0, target=1)
                if batch is None:
                    continue
                n = len(batch["slot"])
                logits = np.empty((n, size), dtype=np.float32)
                for row in range(n):
                    if batch["bootstrap"][row]:
                        logits[row] = forced((1, 0, 0))
                        continue
                    i = len(kept)
                    if i >= len(actions):
                        raise CaptureError(f"the run asks for decision {i + 1}; the replay records {len(actions)}")
                    kept.append({k: v[row].copy() for k, v in batch["obs"].items()})
                    logits[row] = forced(actions[i])
                queue.answer(batch["slot"], logits, np.zeros(n, dtype=np.float32), None)
        except BaseException as error:  # noqa: BLE001  (raised by the caller)
            state["error"] = error
            queue.close(str(error))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    record = treplay.record_options(treplay.meta("chain", []))
    played = []
    with ChainPool(route, [source["delay"] // 4], policies, num_envs=1, record=record) as pool:
        pool.play()
        while True:
            idle = pool.pool.wait_idle(timeout=0.2)
            played += [e["data"] for e in pool.poll_events() if e["type"] == "replay"]
            if state["error"] is not None:
                raise state["error"]
            if idle:
                break
    state["stop"] = True
    thread.join()
    if not played:
        raise CaptureError("the run played again left no recording")
    want, got = np.asarray(replay.inputs()), np.asarray(_native.Replay(bytes(played[0])).inputs())
    if len(want) != len(got) or not np.array_equal(want, got):
        n = min(len(want), len(got))
        at = next((i for i in range(n) if want[i] != got[i]), n)
        raise CaptureError(f"the run played again leaves the replay at frame {at} ({len(got)} frames against "
                           f"{len(want)}): it is not the code that played it")
    if len(kept) != len(actions):
        raise CaptureError(f"{len(kept)} decisions played again, {len(actions)} recorded")
    return {k: np.stack([o[k] for o in kept]) for k in kept[0]}, ckpt, len(actions)


def masked_log_softmax(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(x.masked_fill(~mask, float("-inf")), dim=-1)


class Hooks:
    """What a forward pass of the hit network leaves behind: activations by name, Link's attention per layer."""

    def __init__(self, network):
        self.network = network
        self.seen: dict[str, torch.Tensor] = {}
        self.handles = []
        towers = {"policy": network.policy_tower, "value": network.value_tower, "hit": network.hit_tower}
        for name, tower in towers.items():
            layers = [m for m in tower if isinstance(m, torch.nn.Linear)]
            acts = [i for i, m in enumerate(tower) if not isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm))]
            for n, i in enumerate(acts):
                self._keep(tower[i], f"{name}{n}")
            for n, layer in enumerate(layers):
                self._keep_input(layer, f"{name}_in{n}")
        body = network.grid_encoder.body
        convs = [i for i, m in enumerate(body) if isinstance(m, torch.nn.ReLU)]
        for n, i in enumerate(convs):
            self._keep(body[i], f"conv{n}")
        self.handles.append(network.grid_encoder.tile_embedding.register_forward_hook(self._embedded))
        for n, layer in enumerate(network.transformer.layers):
            self._keep(layer, f"tokens{n}")
            attention = layer.self_attn
            forward = attention.forward

            def attend(*args, _forward=forward, _n=n, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False
                out, weights = _forward(*args, **kwargs)
                self.seen[f"attention{_n}"] = weights
                return out, weights
            attention.forward = attend

    def _keep(self, module, name):
        self.handles.append(module.register_forward_hook(lambda _m, _i, out: self.seen.__setitem__(name, out)))

    def _keep_input(self, module, name):
        self.handles.append(module.register_forward_hook(lambda _m, i, _o: self.seen.__setitem__(name, i[0])))

    def _embedded(self, _module, _inputs, out):
        out.retain_grad()
        self.seen["embedded"] = out


def quantize(x: np.ndarray, signed: bool = True) -> tuple[np.ndarray, float]:
    """An array as int8 (signed) or uint8 and its scale: the 99.9th percentile of its magnitude."""
    scale = float(np.percentile(np.abs(x), 99.9)) or 1.0
    if signed:
        return np.clip(np.round(x / scale * 127), -127, 127).astype(np.int8), scale
    return np.clip(np.round(x / scale * 255), 0, 255).astype(np.uint8), scale


def analyse(network, obs: dict, recorded: dict, device) -> dict:
    """The network on every kept observation, batch by batch: the arrays OUT holds (floats, quantized later)."""
    hooks = Hooks(network)
    out: dict[str, list] = {}
    frames = np.asarray(recorded["frame"])
    actions = torch.as_tensor(np.asarray(recorded["action"]), dtype=torch.long)
    dist = np.asarray(recorded["dist"])
    worst = 0.0
    towers = {"policy": network.policy_tower, "value": network.value_tower, "hit": network.hit_tower}
    for lo in range(0, len(frames), BATCH):
        hi = min(lo + BATCH, len(frames))
        batch = {k: torch.from_numpy(v[lo:hi]).to(device) for k, v in obs.items()}
        hooks.seen.clear()
        heads, _ = network.heads(batch)
        mask = batch["action_mask"].bool()
        kind_m, dir_m = mask[:, :K], mask[:, K:K + K * D].view(-1, K, D)
        dur_m = mask[:, K + K * D:].view(-1, K, U)
        kind_lp = masked_log_softmax(heads.kind, kind_m)
        dir_lp = masked_log_softmax(heads.direction, dir_m)
        dur_lp = masked_log_softmax(heads.duration, dur_m)
        rows = torch.arange(hi - lo, device=device)
        act = actions[lo:hi].to(device)
        taken = (kind_lp[rows, act[:, 0]]
                 + torch.where(dir_m[rows, act[:, 0]].sum(-1) > 1, dir_lp[rows, act[:, 0], act[:, 1]], 0.0)
                 + torch.where(dur_m[rows, act[:, 0]].sum(-1) > 1, dur_lp[rows, act[:, 0], act[:, 2]], 0.0))
        taken.sum().backward()
        embedded = hooks.seen["embedded"]
        saliency = (embedded.grad * embedded).abs().sum(-1)      # [B, 22, 32]
        # The recorded distributions: the kinds' and the taken kind's directions and durations, where both are finite;
        # the record keeps a log-probability in 1/16 nats down to its floor (`replay::quantize_log_prob`).
        want = torch.as_tensor(dist[lo:hi], device=device)
        mine = torch.cat([kind_lp, dir_lp.reshape(hi - lo, -1), dur_lp.reshape(hi - lo, -1)], dim=-1)
        mine = torch.where(torch.isfinite(mine), mine.clamp(min=RECORD_FLOOR), mine)
        both = torch.isfinite(want) & torch.isfinite(mine)
        taken_rows = torch.zeros_like(both)
        taken_rows[:, :K] = True
        for i, k in enumerate(act[:, 0].tolist()):
            taken_rows[i, K + k * D:K + (k + 1) * D] = True
            taken_rows[i, K + K * D + k * U:K + K * D + (k + 1) * U] = True
        gap = torch.where(both & taken_rows, (mine - want).abs(), torch.zeros_like(mine)).max()
        worst = max(worst, float(gap))
        seen = {k: v.detach() for k, v in hooks.seen.items() if k != "embedded"}
        kept = {
            "grid": batch["grid"].to(torch.uint8),
            "entity_types": batch["entity_types"].to(torch.uint8),
            "entity_xy": torch.stack([torch.round(batch["entity_features"][..., 1] * 255),
                                      torch.round(batch["entity_features"][..., 2] * 176)], dim=-1).to(torch.uint8),
            "entity_present": (batch["entity_features"][..., 0] > 0).to(torch.uint8),
            "trunk": seen["value_in0"],
            "conv0": seen["conv0"].mean(1),
            "conv1": seen["conv1"],
            "conv2": seen["conv2"].view(hi - lo, 32, 6, 8),
            "tokens": torch.stack([seen["tokens0"], seen["tokens1"]], dim=1),
            "attention": torch.stack([seen["attention0"][:, :, 0, :], seen["attention1"][:, :, 0, :]], dim=1),
            "kind_p": kind_lp.exp().detach(),
            "direction_p": dir_lp.exp()[rows, act[:, 0]].detach(),
            "duration_p": dur_lp.exp()[rows, act[:, 0]].detach(),
            "hit_p": torch.sigmoid(heads.aux["hit"]).detach(),
            "value": heads.value.detach(),
            "saliency": saliency.detach(),
        }
        for name in towers:
            kept[f"{name}_tower"] = torch.stack([seen[f"{name}{n}"] for n in range(3)], dim=1)
        # The strongest links into each tower layer: |weight x the activation it reads|, the top EDGES of them.
        srcs, dsts, ws = [], [], []
        for name, tower in towers.items():
            for n, layer in enumerate(m for m in tower if isinstance(m, torch.nn.Linear)):
                into = seen[f"{name}_in{n}"]                                  # [B, in]
                contribution = layer.weight.detach().unsqueeze(0) * into.unsqueeze(1)   # [B, out, in]
                flat = contribution.reshape(hi - lo, -1)
                top = flat.abs().topk(EDGES, dim=-1).indices
                srcs.append(top % into.shape[1])
                dsts.append(top // into.shape[1])
                ws.append(flat.gather(1, top))
        kept["edge_src"] = torch.stack(srcs, dim=1).to(torch.int32)
        kept["edge_dst"] = torch.stack(dsts, dim=1).to(torch.int32)
        kept["edge_w"] = torch.stack(ws, dim=1)
        for k, v in kept.items():
            out.setdefault(k, []).append(v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy())
        network.zero_grad(set_to_none=True)
        print(f"analysed {hi} of {len(frames)} decisions", flush=True)
    if worst > TOLERANCE:
        raise CaptureError(f"the network's distributions differ from the recorded ones by {worst:.3f} nats: it is "
                           f"not the network that played")
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    arrays["frame"] = frames.astype(np.uint32)
    arrays["action"] = np.asarray(recorded["action"]).astype(np.uint8)
    print(f"the distributions agree with the recorded ones within {worst:.3f} nats", flush=True)
    return arrays


# How each array is stored: unsigned (0..scale), signed, or as it is.
UNSIGNED = {"conv0", "conv1", "conv2", "saliency"}
PROBABILITIES = {"attention", "kind_p", "direction_p", "duration_p", "hit_p"}
EXACT = {"frame", "action", "grid", "entity_types", "entity_xy", "entity_present", "edge_src", "edge_dst", "value"}


def write(path: Path, arrays: dict, layout: dict):
    header: dict = {"decisions": int(len(arrays["frame"])), "arrays": [], "layout": layout}
    blobs, offset = [], 0
    for name, value in arrays.items():
        scale = None
        if name in PROBABILITIES:
            value, scale = np.clip(np.round(value * 255), 0, 255).astype(np.uint8), 1.0
        elif name in UNSIGNED:
            value, scale = quantize(value, signed=False)
        elif name not in EXACT:
            value, scale = quantize(value)
        elif name in ("edge_src", "edge_dst"):
            value = value.astype(np.uint16)
        elif name == "value":
            value = value.astype(np.float32)
        raw = np.ascontiguousarray(value).tobytes()
        header["arrays"].append({"name": name, "dtype": value.dtype.str, "shape": list(value.shape),
                                 "offset": offset, "scale": scale})
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(MAGIC + len(text).to_bytes(4, "little") + text)
        for blob in blobs:
            f.write(blob)


def capture(replay_path: str, out_path: str) -> int:
    data = Path(replay_path).read_bytes()
    replay = _native.Replay(data)
    began = time.time()
    obs, ckpt, _ = resimulate(replay, data)
    print(f"played again in {time.time() - began:.0f} s: {len(obs['grid'])} decisions, the replay's inputs", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network, _ = load_model(str(ckpt))
    network = network.to(device).eval()
    arrays = analyse(network, obs, replay.decisions(), device)
    vectors = [(k, int(network.config.obs_spec[k]["shape"][0])) for k in network.vector_keys]
    trunk = [("room", 16), ("link", int(network.config["link_out"])), ("grid", int(network.grid_encoder.output_dim))]
    layout = {"trunk": trunk + vectors, "towers": ["policy", "value", "hit"], "edges": EDGES,
              "kinds": list(_native.ACTION_KINDS), "directions": list(_native.DIRECTIONS),
              "durations": list(_native.DURATIONS), "parameters": sum(p.numel() for p in network.parameters())}
    write(Path(out_path), arrays, layout)
    print(f"written {out_path} in {time.time() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(capture(*sys.argv[1:]))
    except CaptureError as error:
        print(f"network_capture: {error}", file=sys.stderr)
        sys.exit(1)
