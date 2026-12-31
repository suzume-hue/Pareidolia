// Reads a sprite from stdin as ints and writes the network's raw scores to stdout, for test_training.py.
#include <stdio.h>

#include "../src/model.h"

int main(int argc, char **argv) {
  static float colours[CELLS][COLOURS], shades[CELLS][SHADES];
  Sprite known;
  Model *model = argc > 1 ? model_load(argv[1]) : NULL;
  if (!model || fread(&known, sizeof known, 1, stdin) != 1) return 1;
  model_predict(model, &known, colours, shades);
  fwrite(colours, sizeof colours, 1, stdout);
  fwrite(shades, sizeof shades, 1, stdout);
  return 0;
}
