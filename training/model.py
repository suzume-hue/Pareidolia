"""Bidirectional transformer over 2x2 patches, trained to predict masked cells."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from palette import COLOURS, GRID, NO_SHADE, SHADES

CELLS = GRID * GRID
PATCH_CELLS = 4                                  # each 2x2 patch of cells becomes one token
PATCHES = CELLS // PATCH_CELLS
REGISTERS = 12                                   # extra learned tokens, not tied to a patch
UNKNOWN = COLOURS                                # mask token


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x.float()                            # half precision can overflow when squared
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v)
        return self.out(mixed.transpose(1, 2).reshape(batch, tokens, dim))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.attention_norm, self.attention = RMSNorm(dim), Attention(dim, heads)
        self.ffn_norm, self.ffn = RMSNorm(dim), SwiGLU(dim, 2 * dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class SpriteModel(nn.Module):
    def __init__(self, dim=320, layers=8, heads=8, dropout=0.):
        super().__init__()
        self.shape = dim, layers, heads, 2 * dim
        self.registers = nn.Parameter(torch.randn(REGISTERS, dim) * .02)
        self.positions = nn.Parameter(torch.randn(PATCHES, dim) * .02)
        # Separate embedding rows for each of the four positions within a patch.
        self.colour_embed = nn.Embedding(PATCH_CELLS * (COLOURS + 1), dim)
        self.shade_embed = nn.Embedding(PATCH_CELLS * (SHADES + 1), dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.final_norm = RMSNorm(dim)
        self.colour_head = nn.Linear(dim, PATCH_CELLS * COLOURS, bias=False)
        self.shade_head = nn.Linear(dim, PATCH_CELLS * SHADES, bias=False)
        self.shade_bias = nn.Embedding(COLOURS, SHADES)
        self.register_buffer("corner", torch.arange(CELLS) % PATCH_CELLS, persistent=False)

        for name, p in self.named_parameters():
            if p.ndim == 2 and name not in ("registers", "positions"):
                into_residual = name.endswith(("attention.out.weight", "ffn.down.weight"))
                nn.init.normal_(p, std=.02 / (2 * layers) ** .5 if into_residual else .02)
        nn.init.zeros_(self.shade_bias.weight)

    def forward(self, colours, shades, true_colours):
        """Scores for every colour and shade, for every cell.

        colours, shades: (batch, 1024), with masked cells set to UNKNOWN and NO_SHADE.
        true_colours:    the shade is predicted given the colour."""
        cells = self.colour_embed(self.corner * (COLOURS + 1) + colours) + self.shade_embed(self.corner * (SHADES + 1) + shades)
        patches = cells.unflatten(1, (PATCHES, PATCH_CELLS)).sum(2) + self.positions
        x = torch.cat([self.registers.expand(len(patches), -1, -1), patches], 1)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x[:, REGISTERS:])
        colour_scores = self.colour_head(x).unflatten(-1, (PATCH_CELLS, COLOURS)).flatten(1, 2)
        shade_scores = self.shade_head(x).unflatten(-1, (PATCH_CELLS, SHADES)).flatten(1, 2)
        return colour_scores, shade_scores + self.shade_bias(true_colours)


def hide(colours, shades, share):
    """Mask each cell independently with probability `share`."""
    hidden = torch.rand(colours.shape, device=colours.device) < share
    return colours.masked_fill(hidden, UNKNOWN), shades.masked_fill(hidden, NO_SHADE), hidden


def loss(model, colours, shades, share=None):
    """Cross-entropy on masked cells: (colour, shade). Transparent cells have no shade target."""
    if share is None:                            # cosine schedule from MaskGIT
        share = torch.cos(torch.rand(len(colours), 1, device=colours.device) * torch.pi / 2).clamp(min=1 / 64)
    seen_colours, seen_shades, hidden = hide(colours, shades, share)
    colour_scores, shade_scores = model(seen_colours, seen_shades, colours)
    solid = hidden & (colours > 0)
    return (F.cross_entropy(colour_scores[hidden].float(), colours[hidden]),
            F.cross_entropy(shade_scores[solid].float(), shades[solid]))
