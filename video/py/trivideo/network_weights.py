"""A network's weights laid out as one picture of the network: run as a script with the checkout's own Python (torch,
`triforce`), never imported by `trivideo` (`trivideo.network.weights` runs it and keeps what it writes).

    python network_weights.py FAMILY RUN SHA1 OUT

Every weight is a pixel of a plane, each tensor a block in its true shape (inputs across, outputs down; a conv's
kernels as 3 x 3 tiles; a long thin matrix wrapped into near-square chunks; a vector as a thin strip), the blocks of a
part of the network (GROUPS) in a row in the network's order, the parts in BANDS top to bottom as the data flows (a
band's parts side by side): about as wide as a screen is for its height.

OUT: `TFWGT2\\n`, a little-endian u32 header length, the header (JSON: `width`, `height`, `parameters`, `blocks` each
with `name`, `x`, `y`, `width`, `height`, `parameters` and `scale` (its 99th percentile of |w|), `groups` each with
`name`, `x`, `y` (its blocks' top left), `start` (the x, y the flight begins on)), then the plane as little-endian
f32s row by row, NaN where no weight is."""

import hashlib
import json
import sys

import numpy as np
import torch

from triforce import paths

# The parts of the network: a name and the modules (state-dict prefixes) in it; and the bands they are laid in.
GROUPS = (
    ("WHAT IT SEES", ("room_embedding", "grid_encoder")),
    ("ATTENTION", ("role", "type_embedding", "link_proj", "token_proj", "transformer", "link_out")),
    ("POLICY", ("policy_tower", "kind_condition", "kind_embedding", "kind_head", "direction_head", "duration_head")),
    ("VALUE", ("value_tower", "value_head")),
    ("DANGER", ("hit_tower", "hit_head")),
)
BANDS = (("WHAT IT SEES", "ATTENTION"), ("POLICY",), ("VALUE", "DANGER"))
GAP = 24          # between blocks in a row
STRIP_GAP = 4     # before a vector's strip
STRIP = 6         # a vector's strip's width
GROUP_GAP = 160   # between parts side by side
ROW_GAP = 160     # above a band (its parts' names go in it)
LONG = 4          # a matrix longer than this many times its width (or wider) is wrapped
START = "policy_tower.0.weight"
MAGIC = b"TFWGT2\n"


def plane(value: np.ndarray) -> np.ndarray:
    """A tensor as a 2-D block of its weights (NaN where the block has no weight)."""
    if value.ndim == 4:  # a conv's kernels: out x in tiles, a pixel apart
        o, i, kh, kw = value.shape
        out = np.full((o * (kh + 1) - 1, i * (kw + 1) - 1), np.nan, dtype=np.float32)
        for a in range(o):
            for b in range(i):
                out[a * (kh + 1):a * (kh + 1) + kh, b * (kw + 1):b * (kw + 1) + kw] = value[a, b]
        return out
    if value.ndim == 1:  # a vector: a strip down
        return np.repeat(value[:, None], STRIP, axis=1).astype(np.float32)
    w = value.reshape(value.shape[0], -1).astype(np.float32)
    h, wd = w.shape
    if h > LONG * wd:  # tall: chunks of rows side by side
        n = max(1, round((h / wd) ** 0.5))
        rows = -(-h // n)
        padded = np.full((rows * n, wd), np.nan, dtype=np.float32)
        padded[:h] = w
        return np.hstack([padded[k * rows:(k + 1) * rows] for k in range(n)])
    if wd > LONG * h:  # wide: chunks of columns one under another
        n = max(1, round((wd / h) ** 0.5))
        cols = -(-wd // n)
        padded = np.full((h, cols * n), np.nan, dtype=np.float32)
        padded[:, :wd] = w
        return np.vstack([padded[:, k * cols:(k + 1) * cols] for k in range(n)])
    return w


def weights(family: str, run: str, sha1: str, out_path: str) -> int:
    ckpt = paths.run_dir(family, run) / "ckpt.pt"
    if hashlib.sha1(ckpt.read_bytes()).hexdigest() != sha1:
        print(f"network_weights: {ckpt} is not the checkpoint the run was played with", file=sys.stderr)
        return 1
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    grouped = {name: [] for name, _ in GROUPS}
    for name, value in state.items():
        group = next((g for g, prefixes in GROUPS if name.split(".")[0] in prefixes), None)
        if group is None:
            print(f"network_weights: {name} is in no group of GROUPS", file=sys.stderr)
            return 1
        grouped[group].append((name, value.float().numpy()))
    # Each part: its blocks left to right (a vector right after the block before it).
    parts = {}
    for group, _ in GROUPS:
        placed, x = [], 0
        for name, value in grouped[group]:
            block = plane(value)
            if placed:
                x += STRIP_GAP if value.ndim == 1 else GAP
            placed.append((name, block, value, x))
            x += block.shape[1]
        parts[group] = (placed, x, max(b.shape[0] for _, b, _, _ in placed))
    bands = [(names, sum(parts[n][1] for n in names) + GROUP_GAP * (len(names) - 1), max(parts[n][2] for n in names))
             for names in BANDS]
    width = max(w for _, w, _ in bands)
    height = sum(h for _, _, h in bands) + ROW_GAP * len(bands)
    picture = np.full((height, width), np.nan, dtype=np.float32)
    blocks, groups, y = [], [], 0
    for names, band_width, band_height in bands:
        y += ROW_GAP
        left = (width - band_width) // 2
        for group in names:
            placed, part_width, _ = parts[group]
            groups.append({"name": group, "x": left, "y": y})
            for name, block, value, x in placed:
                h, w = block.shape
                picture[y:y + h, left + x:left + x + w] = block
                scale = float(np.percentile(np.abs(value), 99)) or 1.0
                blocks.append({"name": name, "x": left + x, "y": y, "width": w, "height": h,
                               "parameters": int(value.size), "scale": scale})
            left += part_width + GROUP_GAP
        y += band_height
    start = next(b for b in blocks if b["name"] == START)
    header = {"width": width, "height": height, "parameters": int(sum(b["parameters"] for b in blocks)),
              "blocks": blocks, "groups": groups,
              "start": [start["x"] + start["width"] // 2, start["y"] + start["height"] // 2]}
    text = json.dumps(header).encode()
    with open(out_path, "wb") as f:
        f.write(MAGIC + len(text).to_bytes(4, "little") + text + picture.astype("<f4").tobytes())
    print(f"{header['parameters']} weights on a {width} x {height} plane", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(weights(*sys.argv[1:]))
