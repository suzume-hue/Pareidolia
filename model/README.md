# Model card: Pareidolia

A transformer that generates 32×32 pixel art, trained by predicting masked cells. The weights are in `sprites.bin`.

| | |
|---|---|
| Parameters | 8,939,133 |
| Transformer | 8 blocks, 320 wide, 8 attention heads, SwiGLU feed-forward 640 wide |
| Tokens | 256 patches of 2×2 cells, plus 12 registers |
| Output | For each cell, a score for 241 colours and 13 shades |
| File | 9.1 MB. Matrices are int8 with a float32 scale per row, vectors are float32 |
| Licence | MIT |

## Training

| | |
|---|---|
| Data | [pixelart-172k](https://huggingface.co/datasets/azygod/pixelart-172k), 172,330 sprites, MIT licence. The captions were not used |
| Augmentation | Random horizontal flips, except for categories that may contain text |
| Mask ratio | cos(πu/2) with u random between 0 and 1, and at least 1/64 |
| Loss | Cross-entropy on masked cells. Shade only counts on cells that are not transparent |
| Optimiser | AdamW, β = (0.9, 0.98), peak LR 8e-4, 1,000 warm-up steps, cosine decay to 2% |
| Regularisation | Weight decay 0.03 on matrices, dropout 0.05, gradient norm clipped at 1 |
| Weight averaging | EMA of 0.9995, used for the released weights |
| Batch | 512 (2 × 256, two T4s, fp16) |
| Length | 50,190 steps, about 150 epochs, 8 hours |

Validation loss is **0.642** (colour + shade) on 720 sprites kept out of training, with 71% of cells masked. Over the last 10,000 steps it fell from 0.645, so it had nearly stopped improving.

The weights were trained with an earlier version of the code in `training/`. That version had 12 token slots reserved for text, which were never used. They are the registers here. `tests/test_training.py` checks that the current PyTorch model and the C program give matching results with these weights.

## Sampling

The defaults are 24 steps and a temperature of 0.9, chosen by comparing small batches by eye. With 6 steps, more sprites had broken shapes. At a temperature of 0.6, about half of them came out as dark shapes with little detail.

## Limitations

- There is no text prompt or other control over the subject.
- Many sprites do not show a recognisable object.
- The training images were made by other AI models and were not all reviewed. The output reproduces their style and biases.
- No standard quality score such as FID was measured, and the sprites were not checked for copies of training images.

## File format

Little-endian. A 20-byte header holds the magic `SPR1` and four int32 values (width, blocks, heads, feed-forward width). Tensors follow in the order of `tensors_in_order` in [`training/weights.py`](../training/weights.py). Each matrix is its float32 row scales followed by int8 values. Vectors and registers are raw float32.
