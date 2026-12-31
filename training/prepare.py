"""Convert the parquet files of the dataset to a single .npz file.

    python training/prepare.py sprites/ sprites.npz
"""
import glob
import io
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from palette import encode


def read_split(folder, split):
    colours, shades, categories = [], [], []
    for path in sorted(glob.glob(f"{folder}/**/{split}-*.parquet", recursive=True)):
        for batch in pq.ParquetFile(path).iter_batches(4096, columns=["image", "category"]):
            rows = batch.to_pylist()
            rgba = np.stack([np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGBA")) for r in rows])
            c, s = encode(rgba)
            colours.append(c), shades.append(s)
            categories += [r["category"] or "" for r in rows]
        print(split, len(categories), flush=True)
    return {f"{split}_colours": np.concatenate(colours), f"{split}_shades": np.concatenate(shades),
            f"{split}_categories": np.array(categories)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    np.savez_compressed(sys.argv[2], **read_split(sys.argv[1], "train"), **read_split(sys.argv[1], "val"))
