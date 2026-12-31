#include "output.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#include "colour_table.h"      // SHADE_RGB, made by training/palette.py

typedef struct { uint8_t r, g, b; } RGB;

static const RGB PAPER = {24, 24, 30};
static const char LETTERS[] = ":;=+*o#%@|_/\\";
static const int LEVELS[] = {0, 95, 135, 175, 215, 255};

// ---- colour ----

// The xterm palette from 16 up: a 6x6x6 colour cube, then 24 greys.
static RGB palette(int i) {
  if (i >= 216) { uint8_t grey = 8 + 10 * (i - 216); return (RGB){grey, grey, grey}; }
  return (RGB){LEVELS[i / 36], LEVELS[i / 6 % 6], LEVELS[i % 6]};
}

static RGB cell_rgb(const Sprite *p, int cell) {
  int colour = p->colour[cell] - 1, shade = p->shade[cell];
  if (shade < 9) {
    const unsigned char *c = SHADE_RGB[colour][shade];
    return (RGB){c[0], c[1], c[2]};
  }
  // Outline cells store no brightness. Reverse the brightening that palette.py applies to dark colours.
  RGB c = palette(colour);
  float top = fmaxf(fmaxf(c.r, c.g), c.b), k = fmaxf((top - 105) * 1.7f, 12) / fmaxf(top, 1);
  return (RGB){lrintf(c.r * k), lrintf(c.g * k), lrintf(c.b * k)};
}

static int nearest_palette_index(RGB c) {
  int best = 0;
  float closest = 1e9f;
  for (int i = 0; i < 240; i++) {
    RGB q = palette(i);
    float r = c.r - q.r, g = c.g - q.g, b = c.b - q.b, distance = 2 * r * r + 4 * g * g + 3 * b * b;
    if (distance < closest) closest = distance, best = i;
  }
  return best;
}

// ---- terminal ----

void print_sprite(const Sprite *p, Look look) {
  const char *support = getenv("COLORTERM");
  int full_colour = support && (!strcmp(support, "truecolor") || !strcmp(support, "24bit"));
  for (int y = 0; y < GRID; y++) {
    for (int x = 0; x < GRID; x++) {
      int c = cell_at(x, y), colour = p->colour[c];
      if (!colour) printf("\x1b[0m  ");
      else if (colour == UNKNOWN) printf("\x1b[0m\x1b[38;5;240m. ");
      else if (look == AS_TEXT) {
        char letter = LETTERS[p->shade[c]];
        printf("\x1b[38;5;%dm%c%c", colour + 15, letter, letter);
      } else {
        RGB rgb = cell_rgb(p, c);
        if (full_colour) printf("\x1b[48;2;%d;%d;%dm  ", rgb.r, rgb.g, rgb.b);
        else printf("\x1b[48;5;%dm  ", 16 + nearest_palette_index(rgb));
      }
    }
    printf("\x1b[0m\n");
  }
  fflush(stdout);
}

// ---- PNG ----

typedef struct { int width, height; uint8_t *rgba; } Canvas;

static Canvas new_canvas(int width, int height) {
  return (Canvas){width, height, allocate((size_t)width * height * 4)};
}

static void square(Canvas c, int x, int y, int size, RGB colour) {
  for (int j = y; j < y + size; j++) for (int i = x; i < x + size; i++) {
    uint8_t *pixel = c.rgba + ((size_t)j * c.width + i) * 4;
    pixel[0] = colour.r, pixel[1] = colour.g, pixel[2] = colour.b, pixel[3] = 255;
  }
}

static void place(Canvas c, const Sprite *p, int left, int top, int scale) {
  for (int y = 0; y < GRID; y++) for (int x = 0; x < GRID; x++) {
    int cell = cell_at(x, y);
    if (p->colour[cell]) square(c, left + x * scale, top + y * scale, scale, cell_rgb(p, cell));
  }
}

static void write_chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n) {
  uint32_t crc = crc32(crc32(0, (const uint8_t *)type, 4), data, n);
  uint8_t length[] = {n >> 24, n >> 16, n >> 8, n}, check[] = {crc >> 24, crc >> 16, crc >> 8, crc};
  fwrite(length, 1, 4, f), fwrite(type, 1, 4, f), fwrite(data, 1, n, f), fwrite(check, 1, 4, f);
}

static void write_png(const char *path, Canvas c) {
  size_t row = (size_t)c.width * 4, size = (row + 1) * c.height;
  uint8_t *raw = allocate(size);                     // every row starts with a 0: "no filter"
  for (int y = 0; y < c.height; y++) memcpy(raw + y * (row + 1) + 1, c.rgba + y * row, row);
  uLongf packed_size = compressBound(size);
  uint8_t *packed = allocate(packed_size);
  if (compress2(packed, &packed_size, raw, size, 9) != Z_OK) fail("could not compress the picture");

  FILE *f = fopen(path, "wb");
  if (!f) fail("could not write that file");
  uint8_t header[] = {c.width >> 24, c.width >> 16, c.width >> 8, c.width,
                      c.height >> 24, c.height >> 16, c.height >> 8, c.height, 8, 6, 0, 0, 0};
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  write_chunk(f, "IHDR", header, sizeof header);
  write_chunk(f, "IDAT", packed, packed_size);
  write_chunk(f, "IEND", packed, 0);
  if (fclose(f)) fail("could not finish writing that file");
  free(raw), free(packed);
}

void save_png(const char *path, const Sprite *p) {
  Canvas c = new_canvas(GRID * 10, GRID * 10);
  place(c, p, 0, 0, 10);
  write_png(path, c);
  free(c.rgba);
}

// ---- sheet of sprites with seed numbers ----

static void draw_number(Canvas c, int middle, int top, unsigned long long value) {
  // One digit per entry: 3 dots across, 5 down, one octal digit per row.
  static const uint16_t dots[] = {075557, 026227, 071747, 071717, 055711, 074717, 074757, 071111, 075757, 075717};
  enum { DOT = 3 };
  char text[24];
  int n = snprintf(text, sizeof text, "%llu", value), left = middle - (n * 4 - 1) * DOT / 2;
  for (int i = 0; i < n; i++) for (int d = 0; d < 15; d++)
    if (dots[text[i] - '0'] >> (14 - d) & 1)
      square(c, left + (i * 4 + d % 3) * DOT, top + d / 3 * DOT, DOT, (RGB){235, 235, 240});
}

void save_sheet(const char *path, const Sprite *pictures, int count, unsigned long long first_seed) {
  enum { ACROSS = 4, SCALE = 6, MARGIN = 8, WIDE = GRID * SCALE + 2 * MARGIN, TALL = WIDE + 24 };
  Canvas c = new_canvas(ACROSS * WIDE, (count + ACROSS - 1) / ACROSS * TALL);
  for (int y = 0; y < c.height; y++) for (int x = 0; x < c.width; x++) square(c, x, y, 1, PAPER);
  for (int i = 0; i < count; i++) {
    int left = i % ACROSS * WIDE, top = i / ACROSS * TALL;
    place(c, &pictures[i], left + MARGIN, top + MARGIN, SCALE);
    draw_number(c, left + WIDE / 2, top + WIDE, first_seed + i);
  }
  write_png(path, c);
  free(c.rgba);
}

// ---- GIF ----

// GIF packs variable-width codes lowest bit first, in blocks of up to 255 bytes.
typedef struct { FILE *f; uint32_t bits; int bit_count, length; uint8_t block[255]; } CodeWriter;

static void flush_block(CodeWriter *w) {
  if (w->length) fputc(w->length, w->f), fwrite(w->block, 1, w->length, w->f);
  w->length = 0;
}

static void write_code(CodeWriter *w, int code, int width) {
  w->bits |= (uint32_t)code << w->bit_count;
  for (w->bit_count += width; w->bit_count >= 8; w->bit_count -= 8, w->bits >>= 8) {
    w->block[w->length++] = w->bits;
    if (w->length == 255) flush_block(w);
  }
}

static void write_lzw(FILE *f, const uint8_t *pixels, int n) {
  enum { CLEAR = 256, END = 257, FIRST = 258, LIMIT = 4096 };
  static uint16_t next[LIMIT][256];                  // next[string][byte] is the code of string + byte
  CodeWriter w = {.f = f};
  int width = 9, count = FIRST, string = pixels[0];
  memset(next, 0, sizeof next);
  fputc(8, f);
  write_code(&w, CLEAR, width);
  for (int i = 1; i < n; i++) {
    int byte = pixels[i];
    if (next[string][byte]) { string = next[string][byte]; continue; }
    write_code(&w, string, width);
    if (count < LIMIT) {
      next[string][byte] = count;
      if (count++ == 1 << width) width++;
    } else {                                         // dictionary full: reset it
      write_code(&w, CLEAR, width);
      memset(next, 0, sizeof next);
      width = 9, count = FIRST;
    }
    string = byte;
  }
  write_code(&w, string, width);
  if (count == 1 << width && width < 12) width++;
  write_code(&w, END, width);
  write_code(&w, 0, 7);                              // flush the remaining bits
  flush_block(&w);
  fputc(0, f);
}

// Finds a colour in the table, adding it if there is room. If the table is full, returns the nearest colour.
static int table_index(RGB table[256], int *used, RGB c) {
  int best = 0, closest = 1 << 30;
  for (int i = 0; i < *used; i++) {
    int r = table[i].r - c.r, g = table[i].g - c.g, b = table[i].b - c.b, distance = r * r + g * g + b * b;
    if (distance < closest) closest = distance, best = i;
  }
  if (closest && *used < 256) table[best = (*used)++] = c;
  return best;
}

void save_gif(const char *path, const Sprite *frames, int count, int there_and_back) {
  enum { SCALE = 10, SIDE = GRID * SCALE, DELAY = 16 };   // delay in hundredths of a second
  RGB table[256] = {{0, 0, 0}};
  int used = 0, shown = there_and_back ? 2 * count - 2 : count;
  uint8_t *index = allocate((size_t)count * CELLS), *pixels = allocate(SIDE * SIDE);
  for (int f = 0; f < count; f++) for (int c = 0; c < CELLS; c++)
    index[f * CELLS + c] = table_index(table, &used, frames[f].colour[c] ? cell_rgb(&frames[f], c) : PAPER);

  FILE *out = fopen(path, "wb");
  if (!out) fail("could not write that file");
  uint8_t header[] = {'G', 'I', 'F', '8', '9', 'a', SIDE & 255, SIDE >> 8, SIDE & 255, SIDE >> 8, 0xF7, 0, 0};
  fwrite(header, 1, sizeof header, out);
  fwrite(table, 1, sizeof table, out);
  fwrite("\x21\xFF\x0BNETSCAPE2.0\x03\x01\0\0", 1, 19, out);   // loop forever
  for (int s = 0; s < shown; s++) {
    const uint8_t *frame = index + (s < count ? s : shown - s) * CELLS;
    for (int y = 0; y < SIDE; y++) for (int x = 0; x < SIDE; x++) pixels[y * SIDE + x] = frame[cell_at(x / SCALE, y / SCALE)];
    uint8_t intro[] = {0x21, 0xF9, 4, 4, DELAY, 0, 0, 0, 0x2C, 0, 0, 0, 0, SIDE & 255, SIDE >> 8, SIDE & 255, SIDE >> 8, 0};
    fwrite(intro, 1, sizeof intro, out);
    write_lzw(out, pixels, SIDE * SIDE);
  }
  fputc(0x3B, out);
  if (fclose(out)) fail("could not finish writing that file");
  free(index), free(pixels);
}
