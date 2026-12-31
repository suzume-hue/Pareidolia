"""Renders the README animations and recolours their background to match the figures. Run `make` first."""
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
TERMINAL, PAPER = bytes([24, 24, 30]), bytes([246, 244, 238])

for motion, seed in {"wobble": 113, "sway": 111, "morph": 102}.items():
    path = ROOT / f"docs/figures/{motion}.gif"
    subprocess.run([ROOT / "sprite", f"--{motion}", "-s", str(seed), "-o", path], check=True)
    gif = bytearray(path.read_bytes())
    entries = 2 << (gif[10] & 7)                       # the colour table follows a 13-byte header
    for i in range(13, 13 + 3 * entries, 3):
        if gif[i:i + 3] == TERMINAL:
            gif[i:i + 3] = PAPER
    path.write_bytes(gif)
