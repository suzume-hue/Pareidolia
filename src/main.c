#ifndef __APPLE__
#define _GNU_SOURCE
#endif
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "draw.h"
#include "output.h"

static const char USAGE[] =
  "Pareidolia draws 32x32 pixel art.\n\n"
  "  sprite                 draw one in the terminal\n"
  "  sprite --watch         show each step as it is drawn\n"
  "  sprite --text          draw it in coloured characters\n"
  "  sprite --save          save it as a PNG\n"
  "  sprite --sheet         save 16 as one PNG, with their seeds\n"
  "  sprite --wobble | --sway | --morph     save an animated GIF\n\n"
  "  -s seed         the same seed always gives the same picture\n"
  "  -o file         name the saved file\n"
  "  -n steps        default 24; fewer is faster, with lower quality\n"
  "  -t temperature  default 0.9; higher gives more variety\n"
  "  -m file         use another model\n";

typedef enum { PRINT, SAVE, SHEET, ANIMATE } Job;
typedef struct {
  Job job;
  Look look;
  int watch;
  Motion motion;
  const char *motion_name, *output, *model;
  unsigned long long seed;
  Settings settings;
} Options;

static unsigned long long random_seed(void) {
  return ((unsigned long long)time(NULL) * 2654435761u ^ (unsigned)getpid() * 40503u) % 1000000;
}

static Options parse(int argc, char **argv) {
  Options o = {.seed = random_seed(), .settings = {24, .9f, 3}};
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i], *value = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--watch")) o.watch = 1;
    else if (!strcmp(a, "--text")) o.look = AS_TEXT;
    else if (!strcmp(a, "--save")) o.job = SAVE;
    else if (!strcmp(a, "--sheet")) o.job = SHEET;
    else if (!strcmp(a, "--wobble")) o.job = ANIMATE, o.motion = WOBBLE, o.motion_name = "wobble";
    else if (!strcmp(a, "--sway")) o.job = ANIMATE, o.motion = SWAY, o.motion_name = "sway";
    else if (!strcmp(a, "--morph")) o.job = ANIMATE, o.motion = MORPH, o.motion_name = "morph";
    else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { fputs(USAGE, stdout); exit(0); }
    else if (a[0] == '-' && a[1] && !a[2] && strchr("sontm", a[1]) && value) {
      i++;
      if (a[1] == 's') o.seed = strtoull(value, NULL, 10);
      if (a[1] == 'o') o.output = value;
      if (a[1] == 'n') o.settings.steps = atoi(value);
      if (a[1] == 't') o.settings.temperature = atof(value);
      if (a[1] == 'm') o.model = value;
    } else { fprintf(stderr, "unknown option \"%s\", see --help\n", a); exit(1); }
  }
  if (o.output && o.job == PRINT) o.job = SAVE;
  if (o.settings.steps < 1 || !(o.settings.temperature > 0)) fail("steps must be at least 1, and temperature above 0");
  return o;
}

// Finds model/sprites.bin in the same folder as the program.
static Model *load_default_model(void) {
  char program[PATH_MAX] = "", path[PATH_MAX + 32];
#ifdef __APPLE__
  char raw[PATH_MAX];
  uint32_t size = sizeof raw;
  if (_NSGetExecutablePath(raw, &size) || !realpath(raw, program)) return NULL;
#else
  if (readlink("/proc/self/exe", program, sizeof program - 1) < 0) return NULL;
#endif
  *strrchr(program, '/') = 0;
  snprintf(path, sizeof path, "%s/model/sprites.bin", program);
  return model_load(path);
}

static void show_step(const Sprite *p, int step) {
  if (step > 1) printf("\x1b[%dA", GRID);            // draw over the previous step
  print_sprite(p, AS_PIXELS);
}

static void show_step_as_text(const Sprite *p, int step) {
  if (step > 1) printf("\x1b[%dA", GRID);
  print_sprite(p, AS_TEXT);
}

int main(int argc, char **argv) {
  Options o = parse(argc, argv);
  Model *model = o.model ? model_load(o.model) : load_default_model();
  if (!model) fail("could not open the model file");

  char name[64];
  if (!o.output) {
    const char *kind = o.job == SHEET ? "sheet" : o.job == ANIMATE ? o.motion_name : "sprite";
    snprintf(name, sizeof name, "%s-%llu.%s", kind, o.seed, o.job == ANIMATE ? "gif" : "png");
    o.output = name;
  }

  Sprite picture;
  if (o.job == SHEET) {
    enum { COUNT = 16 };
    static Sprite sheet[COUNT];
    for (int i = 0; i < COUNT; i++) {
      set_seed(o.seed + i);
      draw_sprite(model, &sheet[i], o.settings, NULL);
      fputc('.', stderr);
    }
    save_sheet(o.output, sheet, COUNT, o.seed);
  } else {
    int watching = o.watch && o.job == PRINT;
    set_seed(o.seed);
    draw_sprite(model, &picture, o.settings, !watching ? NULL : o.look == AS_TEXT ? show_step_as_text : show_step);
    if (o.job == PRINT && !watching) print_sprite(&picture, o.look);
    if (o.job == SAVE) save_png(o.output, &picture);
    if (o.job == ANIMATE) {
      static Sprite frames[MAX_FRAMES];
      int count = animate(model, &picture, o.motion, frames);
      save_gif(o.output, frames, count, o.motion == MORPH);
    }
  }
  if (o.job == PRINT) fprintf(stderr, "seed %llu\n", o.seed);
  else printf("saved %s\n", o.output);
  return 0;
}
