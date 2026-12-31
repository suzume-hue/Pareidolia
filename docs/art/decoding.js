// Mask schedule and intermediate states for one seed.
function setup() {
  still("decoding", 1140, 432, () => {
    const sprite = spriteWithSeed(104), stepX = step => 52 + step * 32.4;
    const open = step => sprite.steps.filter(s => s > step).length;
    const floor = 196, tall = 138;

    label("Cells still masked", 44, 34, { size: 15, weight: 600 });
    for (let s = 0; s <= 24; s++) {              // one dot per 32 masked cells
      const dots = open(s) / 32, chosen = s && s % 4 === 0;
      noStroke();
      fill(chosen ? ACCENT : INK);
      for (let d = 0; d < dots; d++) circle(stepX(s), floor - d * tall / 32 - 3, 3.4);
      if (!dots) { fill(ACCENT); circle(stepX(s), floor - 3, 1.4); }
    }
    label("1,024 masked", stepX(0) - 8, floor + 20, { font: MONO, size: 11.5, colour: QUIET });

    for (let s = 4; s <= 24; s += 4) {
      const cell = 3.7, left = stepX(s) - GRID * cell / 2, top = 238;
      rule(stepX(s), floor + 7, stepX(s), top - 8, ACCENT, 1);
      drawSprite(sprite, left, top, cell, s, "#b3aea1");
      label(`Step ${s}`, stepX(s), top + GRID * cell + 28, { size: 13.5, weight: 600, align: "center" });
      label(`${open(s)} masked`, stepX(s), top + GRID * cell + 47, { font: MONO, size: 11.5, colour: QUIET, align: "center" });
    }

    const x = 924, y = 58, cell = 162 / GRID;    // the step at which each cell was filled
    label("When each cell was filled", x, 34, { size: 15, weight: 600 });
    noStroke();
    const colourOf = step => lerpColor(color("#ece8dc"), color(INK), Math.pow((step - 1) / 23, 1.25));
    sprite.steps.forEach((s, i) => {
      fill(colourOf(s));
      square(x + i % GRID * cell, y + Math.floor(i / GRID) * cell, cell + .3);
    });
    for (let s = 1; s <= 24; s++) { fill(colourOf(s)); rect(x + (s - 1) * 162 / 24, y + 178, 162 / 24 + .3, 9); }
    label("step 1", x, y + 206, { font: MONO, size: 11.5, colour: QUIET });
    label("step 24", x + 162, y + 206, { font: MONO, size: 11.5, colour: QUIET, align: "right" });
    label("On average, empty cells were\nfilled at step 15, coloured\ncells at step 17 (64 sprites).", x, y + 246, { size: 13.5 });
  });
}
