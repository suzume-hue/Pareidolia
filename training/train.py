"""Train the sprite model.

    python training/train.py sprites.npz --hours 8
    torchrun --nproc_per_node 2 training/train.py sprites.npz --hours 8      on two GPUs

Writes sprites.bin for the C program, best.bin with the lowest validation loss, and checkpoint.pt.
Run the same command again to resume from checkpoint.pt.
"""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import weights
from model import CELLS, SpriteModel, loss
from palette import FALLING, RISING, SHADES

CHECKPOINT = "checkpoint.pt"


def cells_by_patch(grids):
    """(n,32,32) -> (n,1024), with the four cells of each 2x2 patch next to each other."""
    n, side = len(grids), grids.shape[1] // 2
    return torch.from_numpy(grids).view(n, side, 2, side, 2).transpose(2, 3).reshape(n, CELLS)


class Sprites:
    """The whole dataset, held on the GPU."""

    def __init__(self, data, split, device):
        self.colours = cells_by_patch(data[f"{split}_colours"]).to(device)
        self.shades = cells_by_patch(data[f"{split}_shades"]).to(device)
        # Horizontal flips, except for categories that may contain text.
        writing = ("symbol", "sign", "letter", "number", "text")
        self.can_mirror = torch.tensor([not any(w in str(c) for w in writing) for c in data[f"{split}_categories"]], device=device)
        side = 16
        self.mirrored_cell = torch.arange(CELLS, device=device).view(side, side, 2, 2).flip(1, 3).reshape(-1)
        self.mirrored_shade = torch.arange(SHADES + 1, device=device)
        self.mirrored_shade[[FALLING, RISING]] = self.mirrored_shade[[RISING, FALLING]]

    def __len__(self):
        return len(self.colours)

    def random_batch(self, size):
        device = self.colours.device
        i = torch.randint(len(self), (size,), device=device)
        colours, shades = self.colours[i].long(), self.shades[i].long()
        flip = ((torch.rand(size, device=device) < .5) & self.can_mirror[i])[:, None]
        return (torch.where(flip, colours[:, self.mirrored_cell], colours),
                torch.where(flip, self.mirrored_shade[shades[:, self.mirrored_cell]], shades))


@torch.no_grad()
def validate(model, sprites, amp):
    """Loss at a fixed mask ratio of cos(pi/4), with the same masks every time."""
    generator_state = torch.get_rng_state(), torch.cuda.get_rng_state() if amp else None
    torch.manual_seed(1)
    share = math.cos(math.pi / 4)
    total = 0
    for i in range(0, len(sprites), 240):
        with torch.autocast(sprites.colours.device.type, torch.float16, enabled=amp):
            batch = sprites.colours[i:i + 240].long(), sprites.shades[i:i + 240].long()
            total += sum(loss(model, *batch, share)).item() * len(batch[0])
    torch.set_rng_state(generator_state[0])
    if amp:
        torch.cuda.set_rng_state(generator_state[1])
    return total / len(sprites)


def learning_rate(peak, step, progress, warmup):
    """Linear warm-up, then cosine decay to 2% of the peak over the time budget."""
    return peak * min(1, (step + 1) / warmup) * (.02 + .98 * .5 * (1 + math.cos(math.pi * progress)))


def train(args):
    amp = torch.cuda.is_available()
    rank, gpus = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if amp else "cpu")
    if amp:
        torch.cuda.set_device(device)
    if gpus > 1:
        dist.init_process_group("nccl" if amp else "gloo")
    log = print if rank == 0 else lambda *a, **k: None

    data = np.load(args.data)
    sprites, held_out = Sprites(data, "train", device), Sprites(data, "val", device)

    torch.manual_seed(0)
    model = SpriteModel(args.dim, args.layers, args.heads, args.dropout).to(device)
    average = copy.deepcopy(model).eval()        # EMA, used for validation and export
    matrices = [p for p in model.parameters() if p.ndim > 1]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    optimiser = torch.optim.AdamW([{"params": matrices, "weight_decay": .03}, {"params": vectors, "weight_decay": 0}],
                                  lr=args.lr, betas=(.9, .98))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    saved = {"model": model, "average": average, "optimiser": optimiser, "scaler": scaler}
    step, seconds_before, best = 0, 0., math.inf
    if os.path.exists(CHECKPOINT):
        c = torch.load(CHECKPOINT, map_location=device)
        for name, part in saved.items():
            part.load_state_dict(c[name])
        step, seconds_before, best = c["step"], c["seconds"], c["best"]
        log("resuming from step", step)
    network = torch.compile(model) if amp else model
    if gpus > 1:
        network = DistributedDataParallel(network)
    log(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {len(sprites)} sprites, {gpus} x {device.type}", flush=True)

    start = last_save = time.time()
    torch.manual_seed(1 + step * gpus + rank)    # different batches on each GPU, and after a restart

    def seconds_used():
        used = torch.tensor(seconds_before + time.time() - start, dtype=torch.float64, device=device)
        if gpus > 1:
            dist.broadcast(used, 0)              # so that all GPUs stop at the same step
        return used.item()

    def save():
        state = {name: part.state_dict() for name, part in saved.items()}
        torch.save(state | {"step": step, "seconds": seconds_before + time.time() - start, "best": best}, CHECKPOINT + ".part")
        os.replace(CHECKPOINT + ".part", CHECKPOINT)
        weights.save(average, "sprites.bin")

    while (progress := seconds_used() / (args.hours * 3600)) < 1:
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(args.lr, step, progress, args.warmup)
        with torch.autocast(device.type, torch.float16, enabled=amp):
            colour_loss, shade_loss = loss(network, *sprites.random_batch(args.batch))
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(colour_loss + shade_loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(optimiser)
        scaler.update()
        step += 1
        with torch.no_grad():
            keep = min(args.average, (step + 1) / (step + 10))
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - keep)

        if rank == 0 and step % args.log_every == 0:
            line = f"step {step}  {progress:.1%}  colour {colour_loss:.3f}  shade {shade_loss:.3f}"
            if step % (10 * args.log_every) == 0:
                score = validate(average, held_out, amp)
                line += f"  validation {score:.4f}"
                if score < best:
                    best = score
                    weights.save(average, "best.bin")
            print(line, flush=True)
        if rank == 0 and time.time() - last_save > 900:
            save()
            last_save = time.time()

    if rank == 0:
        save()
        print(f"done after {step} steps: sprites.bin, {os.path.getsize('sprites.bin') / 1e6:.1f} MB")
    if gpus > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--dim", type=int, default=320)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=.05)
    p.add_argument("--batch", type=int, default=256, help="sprites per GPU")
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--average", type=float, default=.9995, help="EMA decay")
    p.add_argument("--log-every", type=int, default=100)
    train(p.parse_args())
