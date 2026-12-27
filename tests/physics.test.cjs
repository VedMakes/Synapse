const test = require('node:test');
const assert = require('node:assert/strict');

const trace = require('./fixtures/physics_trace.json');
const track = require('./fixtures/tracks/synthetic_oval.json');

test('the browser car drives exactly like the Python car', async () => {
  const { stepCar } = await import('../renderer/physics.js');
  for (const { start, segments, states } of trace.drives) {
    let state = { lateral_velocity: 0, yaw_rate: 0, steering_angle: 0, ...start };
    segments.forEach(({ ticks, action, off_track: offTrack, slope }, i) => {
      for (let tick = 0; tick < ticks; tick++) state = stepCar(state, action, trace.car, trace.dt, offTrack, slope);
      for (const [name, value] of Object.entries(state)) {
        assert.ok(Math.abs(value - states[i][name]) < 1e-6, `${name} after segment ${i}: ${value} != ${states[i][name]}`);
      }
    });
  }
});

test('the browser finds the same place, height and slope on the road as Python', async () => {
  const { Road } = await import('../renderer/road.js');
  const road = new Road({ ...track, height: trace.hills });
  for (const { x, y, ...expected } of trace.places) {
    const { s, height, slope } = road.at(x, y);
    [s, height, ...slope].forEach((value, i) => {
      const wanted = [expected.s, expected.height, ...expected.slope][i];
      assert.ok(Math.abs(value - wanted) < 1e-6, `${value} != ${wanted} at ${x}, ${y}`);
    });
  }
});

test('the browser finds the same track edges and barriers as Python', async () => {
  const { hitsBarrier, isOffTrack } = await import('../renderer/physics.js');
  assert.equal(new Set(trace.edges.map((edge) => `${edge.off_track} ${edge.barrier}`)).size, 3);
  for (const edge of trace.edges) {
    assert.equal(isOffTrack(track, edge, trace.car), edge.off_track);
    assert.equal(hitsBarrier(track, edge, trace.car), edge.barrier);
  }
});

test('held keys turn the car, ease off with speed and steer into slides', async () => {
  const { Keyboard } = await import('../renderer/keyboard.js');
  const { carAt } = await import('../renderer/physics.js');
  const steer = (codes, state) => {
    const keyboard = new Keyboard();
    for (const code of codes) assert.ok(keyboard.set(code, true));
    let action;
    for (let i = 0; i < 60; i++) action = keyboard.action({ ...carAt(0, 0, 0), ...state }, trace.car, trace.dt);
    return action;
  };
  assert.deepEqual(steer(['ArrowLeft', 'KeyW'], {}), [1, 1]);
  assert.deepEqual(steer(['ArrowRight', 'KeyW', 'Space'], {}), [-1, -1]);
  assert.ok(steer(['KeyA'], { speed: 50 })[0] < 0.5);
  assert.ok(steer([], { speed: 20, lateral_velocity: -8 })[0] < -0.1);
  assert.equal(new Keyboard().set('KeyQ', true), false);
});
