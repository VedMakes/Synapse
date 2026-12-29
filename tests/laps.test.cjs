const test = require('node:test');
const assert = require('node:assert/strict');

const square = { centerline: [[0, 0], [100, 0], [100, 100], [0, 100]] };

const format = { tick_hz: 10, fields: ['x', 'y', 'heading', 'speed', 'steer'] };

/** Drive `ticks` ticks of `step` metres around the 400 m square. */
function driven(ticks, step) {
  return Array.from({ length: ticks + 1 }, (_, i) => {
    const along = (step * i) % 400;
    const side = Math.floor(along / 100);
    const rest = along % 100;
    const [x, y] = [[rest, 0], [100, rest], [100 - rest, 100], [0, 100 - rest]][side];
    return [x, y, (side * Math.PI) / 2, step * format.tick_hz, 0];
  });
}

async function lap(options) {
  const { Lap } = await import('../renderer/laps.js');
  const { Road } = await import('../renderer/road.js');
  return new Lap(new Road(square), format, options);
}

test('a recorded lap tells when it reached any distance', async () => {
  const recorded = await lap({ frames: driven(40, 10), lap_time_s: 4.1 });
  assert.equal(Math.round(recorded.distances.at(-1)), 400);
  assert.equal(recorded.timeAt(-3), 0);
  assert.equal(recorded.timeAt(0), 0);
  assert.ok(Math.abs(recorded.timeAt(155) - 1.55) < 1e-9);
  assert.equal(recorded.timeAt(500), 4.1);
  assert.equal(recorded.at(4.05).x, recorded.frames.at(-1)[0]);
  assert.equal(recorded.at(4.1), null);
});

test('a live lap is projected to the present and stops when its driver goes quiet', async () => {
  const live = await lap({ delay: 0.2 });
  assert.equal(live.at(0), null);
  for (const frame of driven(5, 10)) live.push(frame);
  assert.ok(Math.abs(live.at(0.5).x - 50) < 1e-9);
  assert.ok(Math.abs(live.at(0.6).x - 60) < 1e-9);
  assert.ok(Math.abs(live.at(60).x - 150) < 1e-9);
  live.time = 0.6;
  assert.equal(live.at(0.6), null);
});

test('a live lap keeps turning while it is projected', async () => {
  const live = await lap({ delay: 0.2 });
  live.push([0, 0, 0, 10, 0]);
  live.push([1, 0, 0.1, 10, 0]);
  const car = live.at(0.3);
  assert.ok(Math.abs(car.heading - 0.3) < 1e-9);
  assert.ok(car.y > 0.2);
});

test('gaps are measured at the place of the car behind', async () => {
  const [fast, slow] = [await lap(), await lap()];
  assert.equal(fast.gapTo(slow), 0);
  for (const frame of driven(10, 10)) fast.push(frame);
  for (const frame of driven(10, 5)) slow.push(frame);
  assert.ok(Math.abs(fast.gapTo(slow) + 0.5) < 1e-9);
  assert.ok(Math.abs(slow.gapTo(fast) - 0.5) < 1e-9);
  Object.assign(fast, { time: 4 });
  Object.assign(slow, { time: 9 });
  assert.equal(slow.gapTo(fast), 5);
  slow.out = true;
  assert.equal(slow.gapTo(fast), Infinity);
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
