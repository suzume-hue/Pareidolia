# Pareidolia

> *Pareidolia: seeing a familiar image in a random pattern, like a face in a cloud.*

![32 sprites being drawn from empty grids](docs/figures/hero.gif)

Pareidolia is a small transformer that generates 32×32 pixel art. It has 8.9 million parameters, the model file is 9 MB, and it runs on a CPU from a C program with no Python or ML libraries. One sprite takes 2 to 3 seconds on a dual-core 2018 MacBook Air.

The animation above shows seeds 101 to 132 being generated, with cells filled in the order they were sampled. Dots are masked cells.

## Usage

```bash
git clone https://github.com/suzume-hue/Pareidolia
cd Pareidolia
make
./sprite
```

On Linux, install OpenBLAS and zlib first: `sudo apt install libopenblas-dev zlib1g-dev`. On a Mac you only need the Xcode command line tools.

| Command | Output |
|---|---|
| `./sprite` | A sprite in the terminal |
| `./sprite --watch` | The same, shown step by step as it is drawn |
| `./sprite --text` | A sprite made of coloured text characters |
| `./sprite --save` | A PNG with a transparent background |
| `./sprite --sheet` | 16 sprites in one PNG, with their seeds |
| `./sprite --wobble`, `--sway`, `--morph` | An animated GIF |

Each sprite has a seed. The same seed gives the same sprite, so it can be saved or animated later: `./sprite --morph -s 102`. Results may differ on another computer because of floating-point rounding. Run `./sprite --help` for the other options.

![Sprites for seeds 101 to 164](docs/figures/gallery.png)

*Every seed from 101 to 164.*

## How sprites are generated

![One sprite over 24 steps, with the number of masked cells falling to zero](docs/figures/decoding.png)

The model was trained to fill in missing parts of sprites. During training, some cells are hidden (masked) and the model has to predict their original values. Generating a sprite starts with all 1,024 cells masked, and they are filled in over 24 steps.

At each step the model outputs probabilities for every masked cell, and a value is sampled for each. The samples with the highest probability are kept and the rest are masked again. Some random noise is added to that ranking for variety. Only a few cells are kept in the early steps, when most of the grid is still masked, and more in the later ones. This method comes from [MaskGIT](https://arxiv.org/abs/2202.04200).

## Architecture

![The model, from a masked sprite to a prediction, with the patch embedding and one transformer block in detail](docs/figures/architecture.png)

*Seed 102 at step 15 of 24. The coloured tiles are the model's real activations after each block, reduced to three values per patch with PCA and shown as colours.*

- **Colour and shade.** Each cell is stored as one of 240 terminal colours (or transparent), plus a shade. The shade is either one of nine brightness levels or the direction of an outline. That gives 2,160 combinations of colour and brightness, and a sprite can also be printed as text.
- **Patches.** Each 2×2 block of cells becomes one token, so the transformer handles 256 tokens instead of 1,024. Attention then compares about 15 times fewer pairs.
- **Transformer.** There are 8 blocks, each with 8 attention heads. Every patch can attend to every other patch. There are also 12 register tokens, which are learned and are not part of the output.
- **Output.** The model predicts a colour for each cell, then a shade that depends on the sampled colour.

## Animation

| `--wobble` | `--sway` | `--morph` |
|:-:|:-:|:-:|
| ![A mug, seed 113](docs/figures/wobble.gif) | ![A plant, seed 111](docs/figures/sway.gif) | ![A wizard hat, seed 102](docs/figures/morph.gif) |
| Each frame resamples 20% of the original sprite | Each frame shifts the rows sideways and resamples the gaps | Each frame resamples 35% of the previous frame |

The model was only trained on still images. The animations work by masking part of a sprite and sampling those cells again for each frame. `--wobble` and `--sway` start every frame from the original sprite, so the shape stays the same. `--morph` starts from the previous frame, so the changes add up over 24 frames.

## Training

The training data is [pixelart-172k](https://huggingface.co/datasets/azygod/pixelart-172k) (172,330 sprites, MIT licence).

```bash
pip install -r requirements.txt huggingface_hub
hf download azygod/pixelart-172k --repo-type dataset --include "data/*" --local-dir sprites
python training/prepare.py sprites sprites.npz
torchrun --nproc_per_node 2 training/train.py sprites.npz --hours 8
mv sprites.bin model/sprites.bin
```

With one GPU, replace `torchrun --nproc_per_node 2` with `python`. `--hours` sets how long to train, and the learning rate schedule is spread over that time. If training stops early, run the same command again to continue.

The model in this repository trained for 8 hours on two T4 GPUs (50,190 steps) and reached a validation loss of 0.642. The full settings are in the [model card](model/README.md).

## Repository

```
src/model.c      loads the model and runs it
src/draw.c       generates sprites and animations
src/output.c     terminal, PNG and GIF output
src/main.c       command line options
model/           trained model and model card
training/        PyTorch model, data preparation and training
tests/           tests for the C program and the PyTorch model
docs/art/        p5.js code for the figures
```

`make test` tests the program. `python tests/test_training.py` checks that the C and PyTorch versions give the same results.

## Limitations

- There is no text prompt. The only control is the seed.
- Many sprites have clean outlines and shading but do not show a recognisable object.
- The training images were made by other AI models, so the output reproduces their style and biases.
- Image quality was judged by eye. No standard score such as FID was measured, and the sprites were not checked for copies of training images.

## References

- Chang et al. [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/abs/2202.04200). CVPR 2022.
- Darcet et al. [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588). 2023.
- Shazeer. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). 2020.

Inspired by [Neuron.ttf](https://github.com/M4cs/Neuron.ttf) by Max Bridgland, an image model that fits in a font file.

## Licence

MIT
