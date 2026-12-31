#include "draw.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const float PI = 3.14159265358979f;

// ---- random numbers ----

static uint64_t state = 1;

void set_seed(unsigned long long seed) { state = seed * 0x9E3779B97F4A7C15ull + 1; }

static float random_float(void) {   // xorshift64, uniform in (0, 1)
  state ^= state << 13, state ^= state >> 7, state ^= state << 17;
  return ((state >> 40) + .5f) / 16777216.f;
}

static int sample_index(const float *probability, int n) {
  float r = random_float(), sum = 0;
  int most_likely = 0;
  for (int i = 0; i < n; i++) if ((sum += probability[i]) > r) return i;
  for (int i = 1; i < n; i++) if (probability[i] > probability[most_likely]) most_likely = i;
  return most_likely;
}

// ---- iterative decoding ----

static int descending(const void *a, const void *b) {
  float x = *(const float *)a, y = *(const float *)b;
  return (x < y) - (x > y);
}

static void mask_cell(Sprite *p, int cell) { p->colour[cell] = UNKNOWN, p->shade[cell] = NO_SHADE; }

void fill_unknown(const Model *m, Sprite *p, Settings s, StepSeen seen) {
  static float colours[CELLS][COLOURS], shades[CELLS][SHADES];
  float score[CELLS], ranked[CELLS];
  Sprite sampled;
  int unknown_at_start = 0;
  for (int c = 0; c < CELLS; c++) unknown_at_start += p->colour[c] == UNKNOWN;
  if (!unknown_at_start) return;

  for (int step = 1; step <= s.steps; step++) {
    float progress = (float)step / s.steps;
    int unknown = 0;
    model_predict(m, p, colours, shades);

    // Sample every masked cell: first a colour, then a shade given that colour.
    for (int c = 0; c < CELLS; c++) {
      if (p->colour[c] != UNKNOWN) continue;
      for (int i = 0; i < COLOURS; i++) colours[c][i] /= s.temperature;
      softmax(colours[c], COLOURS);
      int colour = sampled.colour[c] = sample_index(colours[c], COLOURS);
      sampled.shade[c] = NO_SHADE;
      if (colour) {
        const float *bias = model_shade_bias(m, colour);
        for (int i = 0; i < SHADES; i++) shades[c][i] += bias[i];
        softmax(shades[c], SHADES);
        sampled.shade[c] = sample_index(shades[c], SHADES);
      }
      float noise = -logf(-logf(random_float()));          // Gumbel noise, scaled down to 0 by the last step
      score[c] = logf(colours[c][colour] + 1e-9f) + s.order_noise * (1 - progress) * noise;
      ranked[unknown++] = score[c];
    }

    // Keep the samples with the highest probability. A cosine schedule sets how many cells stay masked.
    int stay_unknown = step == s.steps ? 0 : (int)(unknown_at_start * cosf(progress * PI / 2));
    int keep = unknown - stay_unknown;
    if (keep < 1) keep = 1;
    if (keep > unknown) keep = unknown;
    qsort(ranked, unknown, sizeof *ranked, descending);
    float cutoff = unknown ? ranked[keep - 1] : 0;
    for (int c = 0; c < CELLS; c++)
      if (p->colour[c] == UNKNOWN && score[c] >= cutoff)
        p->colour[c] = sampled.colour[c], p->shade[c] = sampled.shade[c];
    if (seen) seen(p, step);
  }
}

void draw_sprite(const Model *m, Sprite *p, Settings s, StepSeen seen) {
  for (int c = 0; c < CELLS; c++) mask_cell(p, c);
  fill_unknown(m, p, s, seen);
}

// ---- animation: mask part of a frame and fill it in again ----

static void mask_patches(Sprite *p, float share) {
  for (int patch = 0; patch < CELLS; patch += PATCH_CELLS)
    if (random_float() < share)
      for (int c = patch; c < patch + PATCH_CELLS; c++) mask_cell(p, c);
}

static int top_row(const Sprite *p, int lowest) {
  for (int y = 0; y < lowest; y++)
    for (int x = 0; x < GRID; x++) if (p->colour[cell_at(x, y)]) return y;
  return lowest;
}

// Shifts each row sideways, then masks cells next to rows with a different shift.
static void lean(const Sprite *from, Sprite *to, float amount) {
  int ground = GRID - 4, top = top_row(from, ground - 1), shift[GRID];
  for (int y = 0; y < GRID; y++) shift[y] = lrintf(amount * fmaxf(0, (ground - y) / (float)(ground - top)));
  for (int y = 0; y < GRID; y++) for (int x = 0; x < GRID; x++) {
    int source = x - shift[y], c = cell_at(x, y), inside = source >= 0 && source < GRID;
    to->colour[c] = inside ? from->colour[cell_at(source, y)] : 0;
    to->shade[c] = to->colour[c] ? from->shade[cell_at(source, y)] : NO_SHADE;
  }
  for (int y = 1; y < GRID; y++)
    if (shift[y] != shift[y - 1])
      for (int i = 0; i < 2 * GRID; i++) if (random_float() < .6) mask_cell(to, cell_at(i / 2, y - i % 2));
}

int animate(const Model *m, const Sprite *start, Motion motion, Sprite frames[MAX_FRAMES]) {
  int count = motion == MORPH ? MAX_FRAMES : 8;
  frames[0] = *start;
  for (int f = 1; f < count; f++) {
    Settings s = {3, .6f, 1};
    if (motion == WOBBLE) {                          // resample 20% of the first frame
      frames[f] = *start;
      mask_patches(&frames[f], .2f);
    } else if (motion == SWAY) {                     // shift the rows of the first frame and resample the gaps
      s.temperature = .5f;
      lean(start, &frames[f], 2.6f * sinf(2 * PI * f / count));
    } else {                                         // resample 35% of the previous frame
      s.temperature = .9f;
      frames[f] = frames[f - 1];
      mask_patches(&frames[f], .35f);
    }
    fill_unknown(m, &frames[f], s, NULL);
    fputc('.', stderr);
  }
  return count;
}
