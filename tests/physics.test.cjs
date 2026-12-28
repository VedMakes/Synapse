const test = require('node:test');
const assert = require('node:assert/strict');

const trace = require('./fixtures/physics_trace.json');
const track = require('./fixtures/tracks/synthetic_oval.json');

test('the browser car drives exactly like the Python car', async () => {
  const { stepCar } = await import('../renderer/physics.js');
  for (const { start, segments, states } of trace.drives) {
    let state = { lateral_velocity: 0, yaw_rate: 0, steering_angle: 0, ...start };
    segments.forEach(({ ticks, action, on_grass: onGrass, slope }, i) => {
      for (let tick = 0; tick < ticks; tick++) state = stepCar(state, action, trace.car, trace.dt, onGrass, slope);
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
  const { cornersOff, hitsBarrier } = await import('../renderer/physics.js');
  assert.equal(new Set(trace.edges.map((edge) => `${edge.on_grass} ${edge.off_track} ${edge.barrier}`)).size, 4);
  for (const edge of trace.edges) {
    const off = cornersOff(track, edge, trace.car);
    assert.equal(off > 0, edge.on_grass);
    assert.equal(off === 4, edge.off_track);
    assert.equal(hitsBarrier(track, edge, trace.car), edge.barrier);
  }
});

test('held keys turn the car at any speed, even under braking, and steer into slides', async () => {
  const { Keyboard } = await import('../renderer/keyboard.js');
  const { carAt, stepCar } = await import('../renderer/physics.js');
  const hold = (codes, start, ticks) => {
    const keyboard = new Keyboard();
    for (const code of codes) assert.ok(keyboard.set(code, true));
    let state = { ...carAt(0, 0, 0), ...start };
    let action;
    for (let i = 0; i < ticks; i++) {
      action = keyboard.action(state, trace.car, trace.dt);
      state = stepCar(state, action, trace.car, trace.dt, false);
    }
    return { state, action };
  };
  for (const speed of [15, 30, 50]) {
    const coasting = hold(['ArrowLeft'], { speed }, 30).state;
    const braking = hold(['KeyA', 'Space'], { speed }, 30).state;
    assert.ok(coasting.heading > 0.5, `${speed} m/s`);
    assert.ok(braking.heading > 0.6 * coasting.heading, `${speed} m/s`);
    assert.ok(braking.speed < coasting.speed - 5, `${speed} m/s`);
    assert.ok(hold(['ArrowRight'], { speed }, 30).state.heading < -0.5, `${speed} m/s`);
  }
  assert.equal(hold(['ArrowUp', 'ArrowDown'], {}, 30).action[1], -1);
  assert.ok(hold([], { speed: 20, lateral_velocity: -8 }, 5).action[0] < -0.1);
  assert.equal(new Keyboard().set('KeyQ', true), false);
});
