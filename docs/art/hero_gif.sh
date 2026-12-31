#!/bin/sh
# Converts docs/figures/frames to docs/figures/hero.gif, using one palette for all frames.
cd "$(dirname "$0")/../figures" || exit 1
ffmpeg -v error -y -framerate 20 -i frames/hero-%03d.png \
  -filter_complex "split[a][b];[a]palettegen=max_colors=255:stats_mode=full:reserve_transparent=0[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  hero.gif
