const test = require('node:test');
const assert = require('node:assert/strict');

const ring = [[0, 0], [100, 0], [100, 100], [0, 100]];
const hello = {
  kind: 'synapse.live.hello', schema_version: 1, car: { length_m: 4.8, width_m: 2, wheelbase_m: 2.8 }, run_id: 'r', physics_hz: 30, control_hz: 30,
  track: { meta: {}, height: [0, 0, 0, 0], centerline: ring, left_boundary: ring, right_boundary: ring, barrier_left: ring, barrier_right: ring },
  entrants: [{ participant_id: 'a', label: 'A' }],
};
const state = (seq, time, x, heading = 0) => JSON.stringify({
  kind: 'synapse.live.state', schema_version: 1, run_id: 'r', seq, tick: seq, sim_time_s: time,
  cars: [{
    participant_id: 'a', status: 'running', x, y: 0, heading, speed: 10, lateral_velocity: 0, yaw_rate: 0,
    steer: 0, steering_command: null, throttle_brake: null, events: [],
  }],
});
const end = JSON.stringify({
  kind: 'synapse.live.end', schema_version: 1, run_id: 'r', seq: 99, tick: 99, sim_time_s: 2, results: [],
});

test('playback counts down, interpolates and waits for a stalled stream', async () => {
  const { DELAY_S, Playback } = await import('../renderer/playback.js');
  const playback = new Playback(JSON.stringify(hello));
  assert.equal(playback.advance(1), null);
  playback.push(state(0, 0, 0, 3));
  playback.push(state(1, 1, 10, -3));
  assert.equal(playback.advance(1)[0].x, 0);
  assert.equal(playback.time, 1 - DELAY_S);
  const [car] = playback.advance(DELAY_S - 0.5);
  assert.equal(car.x, 5);
  assert.ok(Math.abs(Math.cos(car.heading) + 1) < 1e-9, 'heading takes the short way round');
  playback.advance(10);
  assert.equal(playback.time, 1);
  assert.equal(playback.finished, false);
});

test('playback finishes only after the picture reaches the end', async () => {
  const { Playback } = await import('../renderer/playback.js');
  const playback = new Playback(JSON.stringify(hello));
  playback.push(state(0, 0, 0));
  playback.push(state(1, 2, 100));
  playback.push(end);
  assert.equal(playback.finished, false);
  assert.equal(playback.advance(100)[0].distance, 100);
  assert.equal(playback.finished, true);
});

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
