const test = require('node:test');
const assert = require('node:assert/strict');

const car = (x, y, heading, speed) => ({ x, y, heading, speed });

test('a source is heard from where it is around the listener', async () => {
  const { hear } = await import('../renderer/hearing.js');
  const north = car(10, 10, Math.PI / 2, 0);
  const near = (heard, ahead, right) => {
    assert.ok(Math.hypot(heard.ahead - ahead, heard.right - right) < 1e-9);
    assert.ok(Math.abs(heard.distance - 5) < 1e-9);
  };
  near(hear(north, car(10, 15, 0, 0)), 5, 0);
  near(hear(north, car(15, 10, 0, 0)), 0, 5);
  near(hear(north, car(10, 5, 0, 0)), -5, 0);
});

test('pitch rises as the gap closes, falls as it opens, and holds at an equal speed', async () => {
  const { hear } = await import('../renderer/hearing.js');
  const listener = car(0, 0, 0, 0);
  assert.ok(Math.abs(hear(listener, car(-100, 0, 0, 60)).pitch - 343 / 283) < 1e-9);
  assert.ok(Math.abs(hear(listener, car(100, 0, 0, 60)).pitch - 343 / 403) < 1e-9);
  assert.equal(hear(car(0, 0, 0, 60), car(30, 4, 0, 60)).pitch, 1);
  const chaser = car(-30, 0, 0, 70);
  assert.ok(Math.abs(hear(car(0, 0, 0, 60), chaser, 3).pitch - hear(car(0, 0, 0, 60), chaser).pitch ** 3) < 1e-9);
  // Head on at full speed, and in the same spot, it stays a usable number.
  for (const [x, heading] of [[50, Math.PI], [0, 1]]) {
    const { pitch } = hear(car(0, 0, 0, 80), car(x, 0, heading, 80), 3);
    assert.ok(pitch > 0.1 && pitch < 8);
  }
});

test('a lap distance is in a tunnel only between its ends', async () => {
  const { inTunnel } = await import('../renderer/hearing.js');
  assert.deepEqual([5, 15, 25].map((s) => inTunnel([{ from: 10, to: 20 }], s)), [false, true, false]);
  assert.equal(inTunnel([], 5), false);
});

test('the crowd never goes quiet, clips or clicks where it repeats', async () => {
  const { CROWD_LOOP_S, CROWD_SAMPLE_RATE, crowdLoop } = await import('../renderer/crowd.js');
  const samples = crowdLoop();
  assert.equal(samples.length, CROWD_LOOP_S * CROWD_SAMPLE_RATE);
  assert.ok(samples.every((value) => Math.abs(value) < 1));
  for (let second = 0; second < CROWD_LOOP_S; second++) {
    const part = samples.subarray(second * CROWD_SAMPLE_RATE, (second + 1) * CROWD_SAMPLE_RATE);
    assert.ok(Math.sqrt(part.reduce((sum, value) => sum + value * value, 0) / part.length) > 0.08);
  }
  const steps = samples.map((value, n) => Math.abs(value - samples.at(n - 1)));
  assert.ok(steps[0] <= steps.subarray(1).reduce((most, step) => Math.max(most, step), 0));
});
