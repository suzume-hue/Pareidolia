#include "model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

typedef struct {
  float *attention_norm, *qkv, *attention_out;
  float *ffn_norm, *ffn_up, *ffn_down;
} Block;

struct Model {
  int dim, layers, heads, hidden;
  float *registers, *colour_embed, *shade_embed, *positions;
  Block *blocks;
  float *final_norm, *colour_head, *shade_head, *shade_bias;
};

void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(1);
}

void *allocate(unsigned long bytes) {
  void *p = calloc(bytes, 1);
  if (!p) fail("out of memory");
  return p;
}

// ---- loading ----

static void read_exactly(FILE *f, void *to, size_t bytes) {
  if (fread(to, 1, bytes, f) != bytes) fail("the model file is cut short");
}

static float *read_floats(FILE *f, int count) {
  float *x = allocate(sizeof(float) * count);
  read_exactly(f, x, sizeof(float) * count);
  return x;
}

// Matrices are stored as int8, with one float scale per row.
static float *read_matrix(FILE *f, int rows, int cols) {
  float *scale = read_floats(f, rows);
  float *x = allocate(sizeof(float) * rows * cols);
  int8_t *q = allocate(cols);
  for (int r = 0; r < rows; r++) {
    read_exactly(f, q, cols);
    for (int c = 0; c < cols; c++) x[r * cols + c] = q[c] * scale[r];
  }
  free(scale);
  free(q);
  return x;
}

Model *model_load(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  char magic[4];
  int32_t shape[4];
  read_exactly(f, magic, 4);
  if (memcmp(magic, "SPR1", 4)) fail("that is not a sprite model file");
  read_exactly(f, shape, sizeof shape);

  Model *m = allocate(sizeof *m);
  int d = m->dim = shape[0];
  m->layers = shape[1], m->heads = shape[2], m->hidden = shape[3];
  if (d < 1 || d > 4096 || m->layers < 1 || m->layers > 64 || m->heads < 1 || d % m->heads ||
      m->hidden < 1 || m->hidden > 16384) fail("the model file has an impossible shape");

  m->registers = read_floats(f, REGISTERS * d);
  m->colour_embed = read_matrix(f, PATCH_CELLS * (COLOURS + 1), d);
  m->shade_embed = read_matrix(f, PATCH_CELLS * (SHADES + 1), d);
  m->positions = read_matrix(f, PATCHES, d);
  m->blocks = allocate(sizeof(Block) * m->layers);
  for (Block *b = m->blocks; b < m->blocks + m->layers; b++) {
    b->attention_norm = read_floats(f, d);
    b->qkv = read_matrix(f, 3 * d, d);
    b->attention_out = read_matrix(f, d, d);
    b->ffn_norm = read_floats(f, d);
    b->ffn_up = read_matrix(f, 2 * m->hidden, d);
    b->ffn_down = read_matrix(f, d, m->hidden);
  }
  m->final_norm = read_floats(f, d);
  m->colour_head = read_matrix(f, PATCH_CELLS * COLOURS, d);
  m->shade_head = read_matrix(f, PATCH_CELLS * SHADES, d);
  m->shade_bias = read_matrix(f, COLOURS, SHADES);
  fclose(f);
  return m;
}

const float *model_shade_bias(const Model *m, int colour) { return m->shade_bias + colour * SHADES; }

// ---- matrix operations ----

static void exp_all(float *x, int n) {
#ifdef __APPLE__
  vvexpf(x, x, &n);
#else
  for (int i = 0; i < n; i++) x[i] = expf(x[i]);
#endif
}

void softmax(float *x, int n) {
  float max = x[0], sum = 0;
  for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
  for (int i = 0; i < n; i++) x[i] -= max;
  exp_all(x, n);
  for (int i = 0; i < n; i++) sum += x[i];
  for (int i = 0; i < n; i++) x[i] /= sum;
}

// y = x W^T, for `rows` rows of x.
static void linear(const float *x, const float *w, float *y, int rows, int in, int out) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in, 1, x, in, w, in, 0, y, out);
}

static void rms_norm(const float *x, const float *gain, float *y, int rows, int d) {
  for (int r = 0; r < rows; r++, x += d, y += d) {
    float sum = 0;
    for (int i = 0; i < d; i++) sum += x[i] * x[i];
    float scale = 1 / sqrtf(sum / d + 1e-6f);
    for (int i = 0; i < d; i++) y[i] = x[i] * scale * gain[i];
  }
}

static void add(float *x, const float *y, int n) {
  for (int i = 0; i < n; i++) x[i] += y[i];
}

// ---- the network ----

// Bidirectional multi-head attention.
static void attention(const Model *m, const Block *b, const float *x, float *out) {
  int d = m->dim, head = d / m->heads;
  float *qkv = allocate(sizeof(float) * TOKENS * 3 * d);
  float *mixed = allocate(sizeof(float) * TOKENS * d);
  float *weights = allocate(sizeof(float) * TOKENS * TOKENS);
  linear(x, b->qkv, qkv, TOKENS, d, 3 * d);
  for (int h = 0; h < m->heads; h++) {
    const float *q = qkv + h * head, *k = q + d, *v = k + d;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, TOKENS, TOKENS, head, 1 / sqrtf(head),
                q, 3 * d, k, 3 * d, 0, weights, TOKENS);
    for (int t = 0; t < TOKENS; t++) softmax(weights + t * TOKENS, TOKENS);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, TOKENS, head, TOKENS, 1,
                weights, TOKENS, v, 3 * d, 0, mixed + h * head, d);
  }
  linear(mixed, b->attention_out, out, TOKENS, d, d);
  free(qkv), free(mixed), free(weights);
}

// SwiGLU: down(silu(gate) * value).
static void feed_forward(const Model *m, const Block *b, const float *x, float *out) {
  int d = m->dim, n = m->hidden;
  float *up = allocate(sizeof(float) * TOKENS * 2 * n);
  float *gate = allocate(sizeof(float) * n);
  linear(x, b->ffn_up, up, TOKENS, d, 2 * n);
  for (int t = 0; t < TOKENS; t++) {
    float *g = up + t * 2 * n, *value = g + n;
    for (int i = 0; i < n; i++) gate[i] = -g[i];
    exp_all(gate, n);
    for (int i = 0; i < n; i++) g[i] = g[i] / (1 + gate[i]) * value[i];
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, TOKENS, d, n, 1, up, 2 * n, b->ffn_down, n, 0, out, d);
  free(up), free(gate);
}

// Patch token = position + sum of the colour and shade embeddings of its four cells.
static void embed(const Model *m, const Sprite *p, float *x) {
  int d = m->dim;
  memcpy(x, m->registers, sizeof(float) * REGISTERS * d);
  memcpy(x + REGISTERS * d, m->positions, sizeof(float) * PATCHES * d);
  for (int c = 0; c < CELLS; c++) {
    float *token = x + (REGISTERS + c / PATCH_CELLS) * d;
    int slot = c % PATCH_CELLS;
    const float *colour = m->colour_embed + (slot * (COLOURS + 1) + p->colour[c]) * d;
    const float *shade = m->shade_embed + (slot * (SHADES + 1) + p->shade[c]) * d;
    for (int i = 0; i < d; i++) token[i] += colour[i] + shade[i];
  }
}

void model_predict(const Model *m, const Sprite *known,
                   float colour_scores[CELLS][COLOURS], float shade_scores[CELLS][SHADES]) {
  int d = m->dim, size = TOKENS * d;
  float *x = allocate(sizeof(float) * size), *normed = allocate(sizeof(float) * size), *change = allocate(sizeof(float) * size);
  embed(m, known, x);
  for (const Block *b = m->blocks; b < m->blocks + m->layers; b++) {
    rms_norm(x, b->attention_norm, normed, TOKENS, d);
    attention(m, b, normed, change);
    add(x, change, size);
    rms_norm(x, b->ffn_norm, normed, TOKENS, d);
    feed_forward(m, b, normed, change);
    add(x, change, size);
  }
  rms_norm(x + REGISTERS * d, m->final_norm, normed, PATCHES, d);
  linear(normed, m->colour_head, colour_scores[0], PATCHES, d, PATCH_CELLS * COLOURS);
  linear(normed, m->shade_head, shade_scores[0], PATCHES, d, PATCH_CELLS * SHADES);
  free(x), free(normed), free(change);
}
