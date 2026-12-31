"""Compares the PyTorch and C models. Run with: python tests/test_training.py (needs torch)"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
import weights  # noqa: E402
from model import CELLS, SpriteModel, hide  # noqa: E402
from palette import COLOURS, NO_SHADE, SHADES  # noqa: E402


def compile_predict(folder):
    program = f"{folder}/predict"
    mac = sys.platform == "darwin"
    libraries = ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"] if mac else ["-lopenblas", "-lm"]
    subprocess.run(["cc", "-O2", "-std=gnu11", ROOT / "tests/predict.c", ROOT / "src/model.c", *libraries, "-o", program], check=True)
    return program


def biggest_difference(program, model_path):
    torch.manual_seed(0)
    colours = torch.randint(COLOURS, (1, CELLS))
    shades = torch.where(colours > 0, torch.randint(SHADES, (1, CELLS)), NO_SHADE)
    seen_colours, seen_shades, _ = hide(colours, shades, .6)
    model = weights.load(model_path)
    with torch.no_grad():
        colour_scores, shade_scores = model(seen_colours, seen_shades, colours)
        shade_scores -= model.shade_bias(colours)              # the C program adds this when sampling
    sprite = torch.cat([seen_colours, seen_shades]).numpy().astype(np.int32).tobytes()
    out = np.frombuffer(subprocess.run([program, model_path], input=sprite, capture_output=True, check=True).stdout, "<f4")
    ours = np.concatenate([colour_scores.flatten().numpy(), shade_scores.flatten().numpy()])
    return np.abs(ours - out).max(), np.abs(ours).max()


with tempfile.TemporaryDirectory() as folder:
    program = compile_predict(folder)
    difference, size = biggest_difference(program, ROOT / "model/sprites.bin")
    assert difference < 1e-3 * size
    print(f"ok  PyTorch and C scores match for the released model (largest score {size:.0f}, largest difference {difference:.1e})")

    weights.save(SpriteModel(dim=64, layers=2, heads=4), f"{folder}/small.bin")
    difference, size = biggest_difference(program, f"{folder}/small.bin")
    assert difference < 1e-3 * max(size, 1)
    print("ok  a model exported from PyTorch loads in C")
