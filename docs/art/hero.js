// Seeds 101-132, replayed in their recorded decoding order.
const ACROSS = 8, DOWN = 4, PITCH = 160, CELL = 4, FRAMES = 150;
let now = 0;

function setup() {
  pixelDensity(1);
  createCanvas(ACROSS * PITCH, DOWN * PITCH);
  frameRate(20);
}

// Decoding step as a function of cycle time: decode, hold, reverse.
function stepAt(t) {
  const steps = 25;
  if (t < .5) return t / .5 * steps;
  if (t < .84) return steps;
  return steps * (1 - (t - .84) / .16);
}

function paint(frame) {
  background(PAPER);
  for (let i = 0; i < ACROSS * DOWN; i++) {
    const column = i % ACROSS, row = Math.floor(i / ACROSS);
    const late = (column * .7 + row) / (ACROSS * .7 + DOWN) * .42;       // diagonal phase offset
    const t = ((frame / FRAMES - late) % 1 + 1) % 1;
    const edge = (PITCH - GRID * CELL) / 2;
    drawSprite(DATA.sprites[i], column * PITCH + edge, row * PITCH + edge, CELL, stepAt(t));
  }
}

async function draw() {
  if (!saving) return paint(now++);
  noLoop();
  for (let f = 0; f < FRAMES; f++) {
    paint(f);
    await saveTo(`frames/hero-${String(f).padStart(3, "0")}`);
  }
  document.title = "ready";
}
