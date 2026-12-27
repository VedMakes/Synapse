const test = require('node:test');
const assert = require('node:assert/strict');

test('a recording keeps every run apart, with the state and the answer to it', async () => {
  const { Recorder } = await import('../renderer/recorder.js');
  const { carAt } = await import('../renderer/physics.js');
  const track = { meta: { content_hash: 'abc' } };
  const recorder = new Recorder();
  assert.equal(recorder.saved, true);
  recorder.start(track);
  recorder.start(track); // An empty run is replaced.
  recorder.add(carAt(1, 2, 3), [0.5, -1]);
  recorder.crash();
  recorder.start(track);
  recorder.add(carAt(4, 5, 6), [0, 1]);
  assert.equal(recorder.saved, false);
  assert.equal(recorder.ticks, 2);

  const { fields, runs } = recorder.export({ tick_hz: 30, car: {} });
  assert.equal(recorder.saved, true);
  assert.deepEqual(runs.map(({ track_hash: hash, crashed }) => [hash, crashed]), [['abc', true], ['abc', false]]);
  const sample = Object.fromEntries(fields.map((name, i) => [name, runs[0].samples[0][i]]));
  assert.deepEqual(sample, {
    x: 1, y: 2, heading: 3, speed: 0, lateral_velocity: 0, yaw_rate: 0, steering_angle: 0, steering: 0.5, pedal: -1,
  });
});
