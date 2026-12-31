// Records decoding traces for the figures. Run by make_data.py.
//   trace sprite SEED    for each cell: its final colour and shade, and the step at which it was filled
//   trace morph SEED     every frame of a morph
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/draw.h"

static int filled_at[CELLS];

static void remember(const Sprite *p, int step) {
  for (int c = 0; c < CELLS; c++) if (!filled_at[c] && p->colour[c] != UNKNOWN) filled_at[c] = step;
}

int main(int argc, char **argv) {
  if (argc != 4) fail("usage: trace sprite|morph SEED MODEL");
  Model *model = model_load(argv[3]);
  if (!model) fail("could not open the model file");
  Sprite sprite;
  set_seed(strtoull(argv[2], NULL, 10));
  draw_sprite(model, &sprite, (Settings){24, .9f, 3}, remember);
  if (!strcmp(argv[1], "sprite")) {
    fwrite(&sprite, sizeof sprite, 1, stdout);
    fwrite(filled_at, sizeof filled_at, 1, stdout);
  } else {
    static Sprite frames[MAX_FRAMES];
    int count = animate(model, &sprite, MORPH, frames);
    fwrite(frames, sizeof *frames, count, stdout);
  }
  return 0;
}
