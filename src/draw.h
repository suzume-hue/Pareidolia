// Generates sprites by filling in masked cells step by step, and animates them.
#ifndef DRAW_H
#define DRAW_H

#include "model.h"

typedef struct {
  int steps;                  // number of sampling steps
  float temperature;          // higher gives more variety
  float order_noise;          // noise added when ranking which cells to keep
} Settings;

typedef enum { WOBBLE, SWAY, MORPH } Motion;
enum { MAX_FRAMES = 24 };

typedef void (*StepSeen)(const Sprite *p, int step);

void set_seed(unsigned long long seed);

// Fills every UNKNOWN cell. `seen`, if not NULL, is called after each step.
void fill_unknown(const Model *m, Sprite *p, Settings s, StepSeen seen);

// Starts from a fully masked grid.
void draw_sprite(const Model *m, Sprite *p, Settings s, StepSeen seen);

// Writes the animation frames and returns how many. frames[0] is a copy of `start`.
int animate(const Model *m, const Sprite *start, Motion motion, Sprite frames[MAX_FRAMES]);

#endif
