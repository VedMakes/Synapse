const test = require('node:test');
const assert = require('node:assert/strict');

test('a recording keeps the states of a lap, the answers to them, and whether it hit a wall', async () => {
  const { Recorder } = await import('../renderer/recorder.js');
  const { carAt } = await import('../renderer/physics.js');
  const recorder = new Recorder({ meta: { content_hash: 'abc' } });
  recorder.add(carAt(1, 2, 3), [0.5, -1]);
  assert.equal(recorder.crashed, false);
  recorder.crash();

  const { fields, runs: [run, ...others] } = recorder.export({ tick_hz: 30, car: {} });
  assert.deepEqual([run.track_hash, run.crashed, others.length], ['abc', true, 0]);
  const sample = Object.fromEntries(fields.map((name, i) => [name, run.samples[0][i]]));
  assert.deepEqual(sample, {
    x: 1, y: 2, heading: 3, speed: 0, lateral_velocity: 0, yaw_rate: 0, steering_angle: 0, steering: 0.5, pedal: -1,
  });
});
