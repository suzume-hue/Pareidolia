// Terminal, PNG and GIF output.
#ifndef OUTPUT_H
#define OUTPUT_H

#include "model.h"

typedef enum { AS_PIXELS, AS_TEXT } Look;

void print_sprite(const Sprite *p, Look look);
void save_png(const char *path, const Sprite *p);                 // transparent background
void save_sheet(const char *path, const Sprite *pictures, int count, unsigned long long first_seed);
void save_gif(const char *path, const Sprite *frames, int count, int there_and_back);

#endif
