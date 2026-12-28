const test = require('node:test');
const assert = require('node:assert/strict');

let parseLiveMessage;
test.before(async () => {
  ({ parseLiveMessage } = await import('../renderer/live_source.js'));
});

function trackRing(length = 4) {
  return Array.from({ length }, (_, index) => [index, index]);
}

function hello() {
  return {
    kind: 'synapse.live.hello', schema_version: 1, car: { length_m: 4.8, width_m: 2, wheelbase_m: 2.8 }, run_id: 'run-1',
    physics_hz: 30, control_hz: 30,
    track: {
      meta: {},
      centerline: trackRing(),
      left_boundary: trackRing(),
      right_boundary: trackRing(),
      barrier_left: trackRing(),
      barrier_right: trackRing(),
      height: [0, 0, 0, 0],
    },
    entrants: [{ participant_id: 'a', label: 'Racer A' }],
  };
}

function state(seq = 1) {
  return {
    kind: 'synapse.live.state', schema_version: 1, run_id: 'run-1', seq, tick: seq,
    sim_time_s: seq / 30,
    cars: [{
      participant_id: 'a', status: 'running', x: 0, y: 0, heading: 0, speed: 0,
      lateral_velocity: 0, yaw_rate: 0, steer: 0, steering_command: 0,
      throttle_brake: 0, events: [],
    }],
  };
}

test('live source accepts hello and ordered state, then rejects stale state', () => {
  const parsedHello = parseLiveMessage(JSON.stringify(hello()));
  assert.equal(parsedHello.kind, 'synapse.live.hello');
  const parsedState = parseLiveMessage(JSON.stringify(state()), { runId: 'run-1', seq: -1 });
  assert.equal(parsedState.message.tick, 1);
  assert.throws(() => parseLiveMessage(JSON.stringify(state()), { runId: 'run-1', seq: 1 }), /stale/);
});

test('live source rejects nonfinite and unsupported packets', () => {
  const invalid = state();
  invalid.cars[0].speed = NaN;
  assert.throws(() => parseLiveMessage(JSON.stringify(invalid)), /finite/);
  assert.throws(() => parseLiveMessage(JSON.stringify({ ...hello(), kind: 'action' })), /Unsupported live message kind/);
});

test('live source rejects malformed hello track rings', () => {
  const missing = hello();
  delete missing.track.barrier_right;
  assert.throws(() => parseLiveMessage(JSON.stringify(missing)), /track\.barrier_right/);

  const unequal = hello();
  unequal.track.left_boundary = trackRing(3);
  assert.throws(() => parseLiveMessage(JSON.stringify(unequal)), /equal length/);

  const nanPoint = hello();
  nanPoint.track.centerline[1] = [Number.NaN, 0];
  assert.throws(() => parseLiveMessage(JSON.stringify(nanPoint)), /finite \[x, y\] pairs/);

  const oversized = hello();
  oversized.track.centerline = Array.from({ length: 20001 }, () => [0, 0]);
  assert.throws(() => parseLiveMessage(JSON.stringify(oversized)), /track\.centerline is invalid/);
});

test('live source rejects an over-long car label', () => {
  const invalid = state();
  invalid.cars[0].label = 'x'.repeat(201);
  assert.throws(() => parseLiveMessage(JSON.stringify(invalid)), /car\.label/);
});
