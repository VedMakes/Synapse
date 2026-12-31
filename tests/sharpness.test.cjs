const test = require('node:test');
const assert = require('node:assert/strict');

/** Draw for `seconds`; `cost(scale)` is how long a frame takes. */
async function drawn(seconds, cost, sharpness) {
  const { Sharpness } = await import('../renderer/sharpness.js');
  const picture = sharpness ?? new Sharpness();
  for (let time = 0; time < seconds; time += cost(picture.scale)) picture.note(cost(picture.scale));
  return picture;
}

test('a computer that keeps up gets the full picture, whatever its screen and pauses', async () => {
  for (const hz of [60, 144]) assert.equal((await drawn(30, () => 1 / hz)).scale, 1);
  const picture = await drawn(3.5, () => 1 / 60);
  picture.note(60); // The tab was hidden.
  assert.equal((await drawn(30, () => 1 / 60, picture)).scale, 1);
});

test('the picture gets softer only as far as it takes to be smooth', async () => {
  assert.equal((await drawn(30, (scale) => 0.035 * scale ** 2)).scale, 0.7);
  assert.equal((await drawn(30, (scale) => 0.7 * scale ** 2)).scale, 0.5);
});

test('the picture stays sharp when making it softer does not help', async () => {
  const picture = await drawn(30, () => 1 / 30);
  assert.equal(picture.scale, 1);
  assert.equal(picture.settled, true);
});

test('a short stutter changes nothing', async () => {
  const picture = await drawn(2.5, () => 1 / 60);
  for (let i = 0; i < 5; i += 1) picture.note(0.3);
  assert.equal((await drawn(10, () => 1 / 60, picture)).scale, 1);
});
