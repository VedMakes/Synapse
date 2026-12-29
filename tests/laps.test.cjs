const test = require('node:test');
const assert = require('node:assert/strict');

const square = { centerline: [[0, 0], [100, 0], [100, 100], [0, 100]] };

test('a recorded lap tells when it reached any distance', async () => {
  const { distancesAlong, timeAtDistance } = await import('../renderer/laps.js');
  const { Road } = await import('../renderer/road.js');
  // Ten metres a tick around a 400 m square, crossing the start line at the end.
  const frames = Array.from({ length: 41 }, (_, i) => {
    const along = (10 * i) % 400;
    const side = Math.floor(along / 100);
    const rest = along % 100;
    return [[rest, 0], [100, rest], [100 - rest, 100], [0, 100 - rest]][side];
  });
  const distances = distancesAlong(new Road(square), frames);
  assert.equal(Math.round(distances.at(-1)), 400);

  const at = (distance) => timeAtDistance(distances, distance, 10, 4.1);
  assert.equal(at(-3), 0);
  assert.equal(at(0), 0);
  assert.ok(Math.abs(at(155) - 1.55) < 1e-9);
  assert.equal(at(500), 4.1);
});

test('only a faster race replaces the best one, and every track has its own', async (t) => {
  const stored = new Map();
  globalThis.localStorage = {
    getItem: (key) => stored.get(key) ?? null,
    setItem: (key, value) => stored.set(key, value),
  };
  t.after(() => { delete globalThis.localStorage; });
  const { bestRace, saveRace } = await import('../renderer/saved.js');
  const track = { meta: { content_hash: 'a' } };
  assert.equal(bestRace(track), null);
  assert.equal(saveRace(track, { lap_time_s: 90, frames: [[1, 2]] }), true);
  assert.equal(saveRace(track, { lap_time_s: 91, frames: [] }), false);
  assert.deepEqual(bestRace(track), { lap_time_s: 90, frames: [[1, 2]] });
  assert.equal(saveRace(track, { lap_time_s: 89, frames: [] }), true);
  assert.equal(bestRace({ meta: { content_hash: 'b' } }), null);
});
