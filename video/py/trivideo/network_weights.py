"""A network's weights as one picture: run as a script with the checkout's own Python (torch, `triforce`), never
imported by `trivideo` (`trivideo.network.weights` runs it and keeps what it writes).

    python network_weights.py FAMILY RUN SHA1 OUT

OUT: `TFWGT1\\n`, a little-endian u32 header length, the header (JSON: `width`, `height`, `parameters`, `blocks`
each with `name`, `x`, `y` (where its first weight is), `parameters` and `label`), then the RGBA pixels."""

import hashlib
import json
import sys

import numpy as np
import torch

from triforce import paths

# The weights picture: every parameter a pixel, in the network's own order, row after row of a wall this wide.
WALL = 1920
LABEL = 24  # the band above a big block that names it
BIG = 8 * WALL  # a block this big starts on a new row under its name; smaller ones run on after the one before
POSITIVE = np.array([0.15, 0.55, 1.0])
NEGATIVE = np.array([1.0, 0.55, 0.1])
MAGIC = b"TFWGT1\n"


def weights(family: str, run: str, sha1: str, out_path: str) -> int:
    """The checkpoint's weights as one wall: each parameter a pixel, the tensors flattened in the network's order and
    laid row after row WALL wide; blue positive, orange negative, black at zero, each tensor scaled by its own 99th
    percentile. A big tensor starts on a new row under a band for its name (the header's blocks: where each starts,
    its band's top for a big one); the small ones (biases, norms) run on one after another."""
    ckpt = paths.run_dir(family, run) / "ckpt.pt"
    if hashlib.sha1(ckpt.read_bytes()).hexdigest() != sha1:
        print(f"network_weights: {ckpt} is not the checkpoint the run was played with", file=sys.stderr)
        return 1
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    placed, cursor = [], 0  # cursor: the next pixel, as an index into the wall row by row
    for name, value in state.items():
        w = value.float().numpy().reshape(-1)
        if w.size >= BIG:
            cursor = -(-cursor // WALL) * WALL + LABEL * WALL  # a new row, under its name's band
        placed.append((name, w, cursor))
        cursor += w.size
    width, height = WALL, -(-cursor // WALL)
    picture = np.zeros((height * width, 4), dtype=np.uint8)
    picture[:, 3] = 255
    for _, w, at in placed:
        scale = float(np.percentile(np.abs(w), 99)) or 1.0
        v = np.clip(w / scale, -1, 1)
        strength = np.sqrt(np.abs(v))[:, None]
        picture[at:at + w.size, :3] = (np.where(v[:, None] >= 0, POSITIVE, NEGATIVE) * strength * 255).astype(np.uint8)
    header = {"width": width, "height": height, "parameters": int(sum(w.size for _, w, _ in placed)),
              "blocks": [{"name": name, "x": at % WALL, "y": at // WALL, "parameters": int(w.size),
                          "label": w.size >= BIG} for name, w, at in placed]}
    text = json.dumps(header).encode()
    with open(out_path, "wb") as f:
        f.write(MAGIC + len(text).to_bytes(4, "little") + text + picture.tobytes())
    print(f"{header['parameters']} weights in a {width} x {height} picture", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(weights(*sys.argv[1:]))
