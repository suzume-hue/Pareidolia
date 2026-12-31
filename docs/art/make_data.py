"""Records decoding traces and activations into data.js. Needs torch and a C compiler.

    python docs/art/make_data.py [folder with finished traces]
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "training"))
import weights  # noqa: E402
from model import CELLS, REGISTERS, UNKNOWN  # noqa: E402
from palette import GRID, NO_SHADE, PALETTE, decode  # noqa: E402

SEEDS = range(101, 165)
FIGURE_SEED, FIGURE_STEP = 102, 15          # shown in the architecture figure
MODEL = ROOT / "model/sprites.bin"

side = np.arange(CELLS).reshape(GRID // 2, GRID // 2, 2, 2)
ROW_ORDER = side.transpose(0, 2, 1, 3).reshape(-1)   # converts patch order to row order


def trace(seed, folder):
    path = folder / f"s{seed}.bin"
    if not path.exists():
        program = folder / "trace"
        if not program.exists():
            mac = sys.platform == "darwin"
            libraries = ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"] if mac else ["-lopenblas", "-lm"]
            sources = [ROOT / "docs/art/trace.c", ROOT / "src/draw.c", ROOT / "src/model.c"]
            subprocess.run(["cc", "-O3", "-march=native", "-std=gnu11", *sources, *libraries, "-o", program], check=True)
        path.write_bytes(subprocess.run([program, "sprite", str(seed), MODEL], capture_output=True, check=True).stdout)
    return np.frombuffer(path.read_bytes(), np.int32).reshape(3, CELLS).copy()      # colours, shades, sampling steps


def as_drawing(colours, shades):
    """A palette of hex colours, and for each cell, row by row, its index in it (0 is transparent)."""
    rgba = decode(colours[ROW_ORDER], shades[ROW_ORDER])
    names = ["#%02x%02x%02x" % tuple(c[:3]) if c[3] else "" for c in rgba]
    palette = [""] + sorted(set(names) - {""})
    return {"palette": palette, "cells": [palette.index(n) for n in names]}


def record_activations(model, colours, shades, steps):
    """One forward pass on a partially decoded sprite: argmax prediction, and the activations of every layer as RGB."""
    known = torch.from_numpy(steps <= FIGURE_STEP)
    seen_colours = torch.where(known, torch.from_numpy(colours), UNKNOWN)[None].long()
    seen_shades = torch.where(known, torch.from_numpy(shades), NO_SHADE)[None].long()
    layers = []
    hooks = [model.blocks[0].register_forward_pre_hook(lambda _, x: layers.append(x[0][0]))]
    hooks += [b.register_forward_hook(lambda _, x, y: layers.append(y[0])) for b in model.blocks]
    with torch.no_grad():
        colour_scores, _ = model(seen_colours, seen_shades, seen_colours.clamp(max=UNKNOWN - 1))
        predicted = torch.where(known, seen_colours[0], colour_scores[0].argmax(-1))
        _, shade_scores = model(seen_colours, seen_shades, predicted[None])
    for hook in hooks:
        hook.remove()
    predicted_shades = torch.where(predicted == 0, NO_SHADE, torch.where(known, seen_shades[0], shade_scores[0].argmax(-1)))

    # PCA fitted jointly over all layers. The top three components map to RGB.
    x = torch.stack(layers[:9])[:, REGISTERS:]
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
    flat = (x - x.mean((0, 1))).flatten(0, 1)
    directions = torch.linalg.svd(flat, full_matrices=False)[2][:3]
    rgb = (flat @ directions.T).view(9, -1, 3)
    low, high = rgb.flatten(0, 1).quantile(.02, 0), rgb.flatten(0, 1).quantile(.98, 0)
    rgb = ((rgb - low) / (high - low)).clamp(0, 1)
    rgb = rgb.mean(-1, keepdim=True).lerp(rgb, .62)                   # desaturate
    hexes = [["#%02x%02x%02x" % tuple(int(28 + 222 * v) for v in cell) for cell in layer] for layer in rgb.tolist()]

    # A partially observed patch for the embedding panel.
    filled = (known & (seen_colours[0] > 0)).view(-1, 4).sum(1)
    patch = int(((filled == 2) | (filled == 3)).float().argmax())
    token = layers[0][REGISTERS + patch]
    cells = []
    for c in range(4 * patch, 4 * patch + 4):
        colour, shade = int(seen_colours[0, c]), int(seen_shades[0, c])
        hue = "" if colour in (0, UNKNOWN) else "#%02x%02x%02x" % tuple(int(v) for v in PALETTE[colour - 1])
        cells.append({"colour": hue, "shade": None if colour in (0, UNKNOWN) else shade})
    return {"known": [int(k) for k in known.numpy()[ROW_ORDER]], "prediction": as_drawing(predicted.numpy(), predicted_shades.numpy()),
            "layers": hexes, "patch": patch, "patchCells": cells, "token": [round(v, 3) for v in (token / token.abs().max()).tolist()]}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else temporary)
        sprites = []
        for seed in SEEDS:
            colours, shades, steps = trace(seed, folder)
            sprites.append({"seed": seed, **as_drawing(colours, shades), "steps": steps[ROW_ORDER].tolist()})
        inside = {"seed": FIGURE_SEED, "step": FIGURE_STEP, **record_activations(weights.load(MODEL), *trace(FIGURE_SEED, folder))}
    text = json.dumps({"sprites": sprites, "inside": inside}, separators=(",", ":"))
    (ROOT / "docs/art/data.js").write_text(f"// Made by make_data.py from the released model.\nconst DATA = {text};\n")
