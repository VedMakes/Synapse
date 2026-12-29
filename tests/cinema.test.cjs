const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const square = [[0, 0], [10, 0], [10, 10], [0, 10]];

test('a wall between two points blocks the view', async () => {
  const { sees } = await import('../renderer/cinema.js');
  assert.equal(sees([square], [2, 3], [8, 7]), true);
  assert.equal(sees([square], [2, 3], [12, 7]), false);
  assert.equal(sees([square], [-2, 5], [12, 6]), false);
});

test('a camera behind a crest stands high enough to see over it', async () => {
  const { heightOverCrests } = await import('../renderer/cinema.js');
  const track = { L: 100, centerline: Array(100).fill([0, 0]), height: Array(100).fill(0) };
  const flat = heightOverCrests(track, 10, 60);
  track.height[35] = 4; // Halfway: the line from the car over it ends about twice as high.
  assert.ok(heightOverCrests(track, 10, 60) > 7);
  assert.ok(flat < 3);
});

for (const name of ['bahrain', 'monaco', 'spa']) {
  test(`trackside cameras in ${name} see the car arrive`, async () => {
    const { sees, tracksideSpot } = await import('../renderer/cinema.js');
    const file = path.join(__dirname, `../tracks/train/${name}.json`);
    const track = JSON.parse(fs.readFileSync(file, 'utf8'));
    let found = 0;
    const tries = 60;
    for (let i = 0; i < tries; i++) {
      const index = Math.floor((i / tries) * track.centerline.length);
      const spot = tracksideSpot(track, [], track.s[index], 45, () => i % 2);
      if (spot === null) continue;
      found += 1;
      assert.ok(sees([track.barrier_left, track.barrier_right], [spot.x, spot.y], track.centerline[index]));
    }
    assert.ok(found > tries / 3);
  });
}
