# Figures

The figures are p5.js sketches that use recordings of the released model. `data.js` holds the step at which each cell was filled for seeds 101 to 164, and the activations shown in the architecture figure.

```bash
python docs/art/serve.py
```

Open [localhost:8032/art/?figure=architecture](http://localhost:8032/art/?figure=architecture). The other figures are `hero`, `gallery` and `decoding`. Adding `&save` writes the result to `docs/figures`.

| Script | Output |
|---|---|
| `hero_gif.sh` | `hero.gif`, from the frames saved by `?figure=hero&save` (needs ffmpeg) |
| `motion_gifs.py` | `wobble.gif`, `sway.gif` and `morph.gif`, from the C program |
| `make_data.py` | `data.js` (needs PyTorch and a C compiler, takes several minutes) |
