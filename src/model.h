// Loads the model and runs it.
#ifndef MODEL_H
#define MODEL_H

enum {
  GRID = 32,                  // a picture is GRID x GRID cells
  CELLS = GRID * GRID,
  PATCH_CELLS = 4,            // each 2x2 patch of cells becomes one token
  PATCHES = CELLS / PATCH_CELLS,
  REGISTERS = 12,             // extra learned tokens, not tied to a patch
  TOKENS = REGISTERS + PATCHES,
  COLOURS = 241,              // 0 is transparent, 1-240 are palette colours
  SHADES = 13,                // 0-8 dark to bright, 9-12 outline directions
  UNKNOWN = COLOURS,          // mask token
  NO_SHADE = SHADES           // transparent or masked
};

// Cells are stored patch by patch, not row by row. Use cell_at() to find one.
typedef struct { int colour[CELLS], shade[CELLS]; } Sprite;

static inline int cell_at(int x, int y) {
  return (y / 2 * (GRID / 2) + x / 2) * PATCH_CELLS + y % 2 * 2 + x % 2;
}

typedef struct Model Model;

Model *model_load(const char *path);          // NULL if the file cannot be opened

// Computes a score for every colour and shade, for each cell.
void model_predict(const Model *m, const Sprite *known,
                   float colour_scores[CELLS][COLOURS], float shade_scores[CELLS][SHADES]);

// Added to a cell's shade scores once its colour is sampled.
const float *model_shade_bias(const Model *m, int colour);

void softmax(float *x, int n);
void *allocate(unsigned long bytes);
void fail(const char *message);

#endif
