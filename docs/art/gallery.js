// Seeds 101-164.
function setup() {
  const across = 8, pitch = 132, cell = 3.25, edge = 34;
  still("gallery", edge * 2 + across * pitch, edge * 2 + 8 * (pitch + 8) - 6, () => {
    DATA.sprites.forEach((sprite, i) => {
      const x = edge + i % across * pitch, y = edge + Math.floor(i / across) * (pitch + 8);
      drawSprite(sprite, x + (pitch - GRID * cell) / 2, y, cell);
      label(String(sprite.seed), x + pitch / 2, y + pitch - 10, { font: MONO, size: 11, colour: QUIET, align: "center" });
    });
  });
}
