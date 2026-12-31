// Shared by all figures. Masked cells are dots, decoded cells are squares.
const PAPER = "#f6f4ee", INK = "#17171b", QUIET = "#8b877c", FAINT = "#cfcabd", ACCENT = "#e5482d";
const SANS = "IBM Plex Sans", MONO = "IBM Plex Mono";
const GRID = 32;
const saving = new URLSearchParams(location.search).has("save");

const spriteWithSeed = seed => DATA.sprites.find(s => s.seed === seed);

// Draws a sprite as it was after `step` steps. Fractional steps interpolate the size of the squares.
function drawSprite(sprite, left, top, cell, step = Infinity, dot = FAINT) {
  noStroke();
  for (let i = 0; i < GRID * GRID; i++) {
    const x = left + (i % GRID + .5) * cell, y = top + (Math.floor(i / GRID) + .5) * cell;
    const grown = constrain(step - sprite.steps[i] + 1, 0, 1);
    if (grown < 1) {
      fill(dot);
      circle(x, y, cell * .3 * (1 - grown));
    }
    if (grown > 0 && sprite.cells[i]) {
      fill(sprite.palette[sprite.cells[i]]);
      const seam = Number.isInteger(cell) ? 0 : .35;             // overlap to hide antialiasing seams
      const size = cell * grown + (grown === 1 ? seam : 0);
      square(x - size / 2, y - size / 2, size);
    }
  }
}

function label(words, x, y, { size = 13, font = SANS, weight = 400, colour = INK, align = LEFT } = {}) {
  drawingContext.save();                         // p5 caches the fill colour
  drawingContext.font = `${weight} ${size}px "${font}"`;
  drawingContext.textAlign = align;
  drawingContext.textBaseline = "alphabetic";
  drawingContext.fillStyle = colour;
  words.split("\n").forEach((line, i) => drawingContext.fillText(line, x, y + i * size * 1.38));
  drawingContext.restore();
}

function rule(x1, y1, x2, y2, colour = INK, weight = 1, dash = []) {
  push();
  stroke(colour);
  strokeWeight(weight);
  drawingContext.setLineDash(dash);
  line(x1, y1, x2, y2);
  pop();
}

function arrow(x1, y1, x2, y2, colour = INK) {
  rule(x1, y1, x2, y2, colour, 1.1);
  const a = Math.atan2(y2 - y1, x2 - x1);
  noStroke();
  fill(colour);
  triangle(x2, y2, x2 - 7 * Math.cos(a - .38), y2 - 7 * Math.sin(a - .38), x2 - 7 * Math.cos(a + .38), y2 - 7 * Math.sin(a + .38));
}

async function saveTo(name) {
  const blob = await new Promise(done => drawingContext.canvas.toBlob(done));
  await fetch(`/figures/${name}.png`, { method: "POST", body: blob });
}

// Draws a still figure after the fonts load, and saves it if the URL contains &save.
async function still(name, wide, tall, paint) {
  pixelDensity(2.5);
  createCanvas(wide, tall);
  noLoop();
  await Promise.all([400, 500, 600].flatMap(w => [document.fonts.load(`${w} 16px "${SANS}"`), w < 600 && document.fonts.load(`${w} 16px "${MONO}"`)]));
  background(PAPER);
  paint();
  if (saving) await saveTo(name);
  document.title = "ready";
}
