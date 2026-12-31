"""Save and load the model file that the C program reads.

Vectors are float32. Matrices are int8 with one float32 scale per row."""
import os
import struct

import numpy as np
import torch

from model import SpriteModel

MAGIC = b"SPR1"


def tensors_in_order(model):
    """(tensor, is a matrix) in the order that src/model.c reads them."""
    yield model.registers, False
    yield from ((m, True) for m in (model.colour_embed.weight, model.shade_embed.weight, model.positions))
    for b in model.blocks:
        yield b.attention_norm.gain, False
        yield from ((m, True) for m in (b.attention.qkv.weight, b.attention.out.weight))
        yield b.ffn_norm.gain, False
        yield from ((m, True) for m in (b.ffn.up.weight, b.ffn.down.weight))
    yield model.final_norm.gain, False
    yield from ((m, True) for m in (model.colour_head.weight, model.shade_head.weight, model.shade_bias.weight))


def save(model, path):
    with open(path + ".part", "wb") as f:
        f.write(MAGIC + struct.pack("<4i", *model.shape))
        for tensor, is_matrix in tensors_in_order(model):
            x = tensor.detach().float().cpu().numpy().astype("<f4")
            if not is_matrix:
                f.write(x.tobytes())
                continue
            scale = np.maximum(np.abs(x).max(1, keepdims=True) / 127, 1e-12).astype("<f4")
            f.write(scale.tobytes() + np.round(x / scale).clip(-127, 127).astype(np.int8).tobytes())
    os.replace(path + ".part", path)             # atomic, so an interrupted save cannot corrupt the file


@torch.no_grad()
def load(path):
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError(f"{path} is not a sprite model file")
        dim, layers, heads, _ = struct.unpack("<4i", f.read(16))
        model = SpriteModel(dim, layers, heads)
        for tensor, is_matrix in tensors_in_order(model):
            rows = len(tensor)
            if is_matrix:
                scale = np.frombuffer(f.read(4 * rows), "<f4")[:, None]
                x = np.frombuffer(f.read(tensor.numel()), np.int8).reshape(tensor.shape) * scale
            else:
                x = np.frombuffer(f.read(4 * tensor.numel()), "<f4").reshape(tensor.shape)
            tensor.copy_(torch.from_numpy(x.astype(np.float32)))
    return model.eval()
