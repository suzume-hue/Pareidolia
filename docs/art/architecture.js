// Architecture figure, drawn from a recorded forward pass.
const LEAN = { across: .62, up: -.3 };           // shear applied to every card
const CARD = 158;

function setup() {
  still("architecture", 1140, 706, () => {
    const { inside } = DATA, sprite = spriteWithSeed(inside.seed), top = 150;
    const blockX = i => 372 + i * 67;

    card(44, top, () => drawSprite(sprite, 0, 0, CARD / GRID, inside.step));
    arrow(157, top + 66, 207, top + 66);
    card(222, top, () => tiles(inside.layers[0]));
    registers(222, top);
    arrow(332, top + 66, 362, top + 66);
    for (let i = 0; i < 8; i++) card(blockX(i), top, () => tiles(inside.layers[i + 1]));
    arrow(952, top + 66, 988, top + 66);
    card(1002, top, () => drawSprite({ ...inside.prediction, steps: Array(GRID * GRID).fill(0) }, 0, 0, CARD / GRID));

    const y = 40;
    caption(44, y, "Masked input", "32 × 32 cells,\nstep 15 of 24");
    caption(222, y, "Tokens", "256 patches\n+ 12 registers");
    caption(372, y, "8 transformer blocks", "268 tokens, 320 numbers each. Colours show the activations after each block");
    caption(1002, y, "Prediction", "241 colours,\n13 shades");

    // Lines from the cards to the two detail panels.
    rule(222, top + CARD + 4, 44, 372, FAINT, 1, [3, 4]);
    rule(222 + CARD * LEAN.across, top + CARD * (1 + LEAN.up) + 4, 520, 372, FAINT, 1, [3, 4]);
    rule(blockX(7), top + CARD + 4, 580, 372, FAINT, 1, [3, 4]);
    rule(blockX(7) + CARD * LEAN.across, top + CARD * (1 + LEAN.up) + 4, 1096, 372, FAINT, 1, [3, 4]);
    makingAToken(44, 372, 476, 292, inside);
    insideABlock(580, 372, 516, 292);
  });
}

function card(x, y, paintFace) {
  push();
  applyMatrix(LEAN.across, LEAN.up, 0, 1, x, y);
  noStroke();
  fill(23, 23, 27, 16);
  rect(5, 6, CARD, CARD);
  fill("#fffefb");
  stroke(INK);
  strokeWeight(.8);
  rect(0, 0, CARD, CARD);
  paintFace();
  noFill();
  stroke(INK);
  strokeWeight(.8);
  rect(0, 0, CARD, CARD);
  pop();
}

function tiles(colours) {
  const size = CARD / 16;
  noStroke();
  colours.forEach((c, i) => {
    fill(c);
    rect(i % 16 * size, Math.floor(i / 16) * size, size + .3, size + .3);
  });
}

function registers(x, y) {
  push();
  applyMatrix(LEAN.across, LEAN.up, 0, 1, x, y);
  noStroke();
  fill(INK);
  for (let i = 0; i < 12; i++) circle((i + .5) * CARD / 12, -10, 5.5);
  pop();
}

function caption(x, y, title, detail) {
  label(title, x, y, { size: 15, weight: 600 });
  label(detail, x, y + 20, { size: 12.5, colour: "#5c5950" });
}

function panel(x, y, wide, tall, title) {
  fill("#fffefb");
  stroke(FAINT);
  strokeWeight(1);
  rect(x, y, wide, tall, 3);
  label(title, x + 22, y + 32, { size: 15, weight: 600 });
}

function plus(x, y) {
  fill("#fffefb");
  stroke(INK);
  strokeWeight(1.1);
  circle(x, y, 19);
  rule(x - 4.5, y, x + 4.5, y, INK, 1.1);
  rule(x, y - 4.5, x, y + 4.5, INK, 1.1);
}

// Patch embedding: colour + shade + position.
function makingAToken(x, y, wide, tall, { patchCells, patch, token }) {
  panel(x, y, wide, tall, "Patch embedding");
  const rows = [["Colour", 0], ["Shade", 1], ["Position", 2]], sumX = x + 372, sumY = y + 122;
  rows.forEach(([name, r]) => {
    const rowY = y + 68 + r * 54;
    label(name, x + 22, rowY + 5, { size: 13.5 });
    if (r < 2) patchCells.forEach((cell, i) => {
      const cx = x + 118 + i * 38;
      stroke(FAINT);
      strokeWeight(1);
      noFill();
      rect(cx - 14, rowY - 14, 28, 28);
      noStroke();
      if (cell.shade === null) { fill(QUIET); circle(cx, rowY, 6); return; }
      if (r === 0) { fill(cell.colour); rect(cx - 14, rowY - 14, 28, 28); }
      else label(String(cell.shade), cx, rowY + 5, { font: MONO, size: 13, align: "center" });
    });
    else for (let i = 0; i < 256; i++) {
      noStroke();
      fill(i === patch ? ACCENT : FAINT);
      const size = i === patch ? 5 : 1.6;
      circle(x + 107 + i % 16 * 2.9, rowY - 21 + Math.floor(i / 16) * 2.9, size);
    }
    const from = r < 2 ? x + 256 : x + 164;
    if (r === 1) arrow(from, rowY, sumX - 11, sumY);
    else { rule(from, rowY, sumX, rowY, INK, 1.1); arrow(sumX, rowY, sumX, sumY + (r ? 11 : -11)); }
  });
  plus(sumX, sumY);
  rule(sumX + 10, sumY, x + wide - 34, sumY, INK, 1.1);
  arrow(x + wide - 34, sumY, x + wide - 34, y + tall - 62);
  token.forEach((v, i) => {                      // signed square root of the recorded values
    const tx = x + 22 + i * (wide - 44) / 320, mid = y + tall - 38;
    rule(tx, mid, tx, mid - Math.sign(v) * Math.sqrt(Math.abs(v)) * 21, v > 0 ? INK : ACCENT, .9);
  });
  label("One token: 320 numbers", x + 22, y + tall - 66, { size: 12.5, colour: "#5c5950" });
}

// Pre-norm residual block.
function insideABlock(x, y, wide, tall) {
  panel(x, y, wide, tall, "Transformer block");
  const main = y + 222, branch = y + 112, left = x + 24, right = x + wide - 24;
  arrow(left, main, right, main);
  [[x + 52, "Attention", "8 heads", "shares information\nbetween patches"], [x + 282, "SwiGLU", "640 wide", "processes each\npatch separately"]].forEach(([bx, name, size, meaning]) => {
    noStroke();
    fill(INK);
    circle(bx, main, 5);
    rule(bx, main, bx, branch, INK, 1.1);
    arrow(bx, branch, bx + 14, branch);
    part(bx + 14, branch - 27, 34, 54);
    push();
    translate(bx + 35, branch);
    rotate(-HALF_PI);
    label("RMSNorm", 0, 0, { size: 10.5, align: "center" });
    pop();
    arrow(bx + 48, branch, bx + 62, branch);
    part(bx + 62, branch - 27, 96, 54, true);
    label(name, bx + 110, branch - 1, { size: 14, weight: 600, colour: PAPER, align: "center" });
    label(size, bx + 110, branch + 16, { size: 11.5, colour: FAINT, align: "center" });
    rule(bx + 158, branch, bx + 178, branch, INK, 1.1);
    arrow(bx + 178, branch, bx + 178, main - 11);
    plus(bx + 178, main);
    label(meaning, bx + 62, branch + 50, { size: 12.5, colour: "#5c5950" });
  });
  label("tokens in", left, main + 26, { size: 12.5, colour: "#5c5950" });
  label("tokens out", right, main + 26, { size: 12.5, colour: "#5c5950", align: "right" });
}

function part(x, y, wide, tall, dark) {
  fill(dark ? INK : PAPER);
  stroke(INK);
  strokeWeight(1.1);
  rect(x, y, wide, tall, 2);
}
