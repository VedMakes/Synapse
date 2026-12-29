const test = require('node:test');
const assert = require('node:assert/strict');

test('recorded laps blend between ticks and stop at the finish', async () => {
  const { lapAt } = await import('../renderer/laps.js');
  const laps = { tick_hz: 10, fields: ['x', 'y', 'heading', 'speed', 'steer'] };
  const driver = { frames: [[0, 0, 3.1, 10, 0], [1, 2, -3.1, 20, 0.5]] };
  const middle = lapAt(laps, driver, 0.05);
  assert.deepEqual([middle.x, middle.y, middle.speed, middle.steer], [0.5, 1, 15, 0.25]);
  assert.ok(Math.abs(Math.cos(middle.heading) + 1) < 1e-9); // The short way round, through pi.
  assert.equal(lapAt(laps, driver, 99).x, 1);
});

test('about half of all races run at night, the same for every viewer', async () => {
  const { isNight } = await import('../renderer/playback.js');
  const ids = Array.from({ length: 2000 }, () => `live-${require('node:crypto').randomUUID().replaceAll('-', '')}`);
  const nights = ids.filter(isNight).length;
  assert.ok(nights > 850 && nights < 1150, `${nights} of ${ids.length}`);
  assert.equal(isNight(ids[0]), isNight(ids[0]));
});
