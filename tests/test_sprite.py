"""Checks the command-line program. Run with: make test (needs numpy and pillow)"""
import os
import pathlib
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image

PROGRAM = pathlib.Path(__file__).resolve().parent.parent / "sprite"
PAPER = (24, 24, 30)


def run(*args, folder=None):
    result = subprocess.run([PROGRAM, *map(str, args)], cwd=folder, capture_output=True, text=True,
                            env=os.environ | {"COLORTERM": "truecolor"})
    assert result.returncode == 0, result.stderr
    return result.stdout


def cells(image, scale=10):
    return np.asarray(image)[scale // 2::scale, scale // 2::scale]


def on_paper(rgba):
    return np.where(rgba[..., 3:] > 0, rgba[..., :3], PAPER)


def terminal_cells(text):
    rows = [re.findall(r"\x1b\[(?:48;2;([\d;]+)|0)m  ", line) for line in text.splitlines()]
    return np.array([[tuple(map(int, c.split(";"))) if c else PAPER for c in row] for row in rows])


with tempfile.TemporaryDirectory() as folder:
    run("--save", "-s", 101, "-n", 6, "-o", "a.png", folder=folder)     # also checks that it runs from another folder
    run("--wobble", "-s", 101, "-n", 6, "-o", "a.gif", folder=folder)
    png = cells(Image.open(f"{folder}/a.png"))
    gif = Image.open(f"{folder}/a.gif")

    assert png.shape == (32, 32, 4) and 0 < (png[..., 3] > 0).mean() < 1
    print("ok  the PNG has opaque and transparent cells")

    assert (terminal_cells(run("-s", 101, "-n", 6)) == on_paper(png)).all()
    print("ok  terminal and PNG output match for the same seed")

    assert gif.n_frames == 8 and (cells(gif.convert("RGB")) == on_paper(png)).all()
    print("ok  the first animation frame matches the sprite for that seed")

    assert run("-s", 102, "-n", 6) != run("-s", 101, "-n", 6)
    print("ok  different seeds give different sprites")
