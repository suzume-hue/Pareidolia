"""Convert 32x32 RGBA sprites to a colour and a shade per cell, and back.

Every cell gets a colour (0 is transparent, 1-240 are xterm palette colours) and a shade
(0-8 from dark to bright, or 9-12 for the direction of an outline). That gives 2,160
combinations of colour and brightness, and any sprite can be printed as coloured text.

    python training/palette.py --table src/colour_table.h      rewrite the table used by the C program
"""
import functools
import sys

import numpy as np

GRID, COLOURS, SHADES = 32, 241, 13
NO_SHADE = SHADES
BRIGHTNESSES = 9                                 # shades 0-8; the rest are outlines
VERTICAL, HORIZONTAL, FALLING, RISING = 9, 10, 12, 11    # | _ \ /

LEVELS = [0, 95, 135, 175, 215, 255]
PALETTE = np.array([(r, g, b) for r in LEVELS for g in LEVELS for b in LEVELS]
                   + [(8 + 10 * i,) * 3 for i in range(24)], np.float32)


def to_linear(rgb):
    c = np.asarray(rgb, np.float32) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def to_lab(rgb):
    """sRGB to CIELAB (D65)."""
    xyz = to_linear(rgb) @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T
    x = xyz / np.array([.9505, 1, 1.089])
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _match(rgb):
    """RGB (n,3) -> palette index and brightness step, both (n,)."""
    brightness = np.clip(to_lab(rgb)[:, 0] / 100 * BRIGHTNESSES, 0, BRIGHTNESSES - 1).astype(int)
    # Brighten dark colours before matching, so that hue is preserved. The shade stores the brightness.
    top = rgb.max(-1, keepdims=True)
    target = 105 + top * 150 / 255
    lifted = np.where(top > 0, rgb * target / np.maximum(top, 1), target)
    palette = to_lab(PALETTE)
    index = np.concatenate([((to_lab(lifted[i:i + 4096])[:, None] - palette) ** 2).sum(-1).argmin(-1)
                            for i in range(0, len(rgb), 4096)])
    return index, brightness


def encode(sprites):
    """uint8 RGBA (n,32,32,4) -> colours and shades, both uint8 (n,32,32)."""
    solid = sprites[..., 3] > 127
    distinct, where = np.unique(sprites[..., :3].reshape(-1, 3), axis=0, return_inverse=True)
    index, brightness = _match(distinct.astype(np.float32))
    where = where.reshape(solid.shape)
    colours, shades = index[where] + 1, brightness[where]

    # Boundary cells store the orientation of the outline instead of a lightness level.
    padded = np.pad(solid, ((0, 0), (1, 1), (1, 1)))
    up, down = padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]
    left, right = padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]
    side, end = left ^ right, up ^ down
    shades = np.where(side & ~end, VERTICAL, shades)
    shades = np.where(end & ~side & ~down, HORIZONTAL, shades)
    shades = np.where(end & side, np.where(up == left, RISING, FALLING), shades)
    return (np.where(solid, colours, 0).astype(np.uint8),
            np.where(solid, shades, NO_SHADE).astype(np.uint8))


@functools.lru_cache(None)
def shade_table():
    """Mean RGB of the colours that map to each palette colour and brightness: (240, 9, 3).

    Computed by encoding a regular grid of RGB colours."""
    g = np.arange(2, 256, 4)
    rgb = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    index, brightness = _match(rgb)
    pair, size = index * BRIGHTNESSES + brightness, len(PALETTE) * BRIGHTNESSES
    count = np.bincount(pair, minlength=size)
    mean = np.stack([np.bincount(pair, rgb[:, i], size) for i in range(3)], -1) / np.maximum(count, 1)[:, None]
    return np.rint(np.where(count[:, None] > 0, mean, _tinted(size))).reshape(len(PALETTE), BRIGHTNESSES, 3)


def _tinted(size):
    """Fallback for pairs that no RGB colour maps to: the palette colour scaled to that brightness."""
    index, brightness = np.divmod(np.arange(size), BRIGHTNESSES)
    linear = to_linear(PALETTE[index])
    f = ((brightness + .5) / BRIGHTNESSES * 100 + 16) / 116
    luminance = np.where(f > 6 / 29, f ** 3, (f - 16 / 116) / 7.787)
    linear = np.clip(linear * (luminance / np.maximum(linear @ [.2126, .7152, .0722], 1e-4))[:, None], 0, 1)
    return 255 * np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)


def decode(colours, shades):
    """Colours and shades (..., 32, 32) -> uint8 RGBA. The C program does the same in output.c."""
    index = np.maximum(colours.astype(int) - 1, 0)
    inside = shade_table()[index, np.minimum(shades, BRIGHTNESSES - 1)]
    lifted = PALETTE[index]
    top = lifted.max(-1, keepdims=True)
    outline = lifted * np.maximum((top - 105) * 1.7, 12) / np.maximum(top, 1)      # reverse the brightening in _match
    rgb = np.where((shades < BRIGHTNESSES)[..., None], inside, outline)
    alpha = np.where(colours > 0, 255, 0)[..., None]
    return np.rint(np.concatenate([np.where(alpha > 0, rgb, 0), alpha], -1)).astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--table":
        sys.exit(__doc__)
    with open(sys.argv[2], "w") as f:
        f.write("// Mean RGB of the colours that map to each palette colour (240) and brightness (9).\n"
                "// Generated by: python3 training/palette.py --table src/colour_table.h\n"
                "static const unsigned char SHADE_RGB[240][9][3] = {\n")
        for row in shade_table().astype(int):
            f.write("{" + ",".join("{%d,%d,%d}" % tuple(c) for c in row) + "},\n")
        f.write("};\n")
