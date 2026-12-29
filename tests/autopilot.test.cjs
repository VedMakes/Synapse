const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const root = join(__dirname, '..');
const trace = require('./fixtures/model_trace.json');
const oval = require('./fixtures/tracks/synthetic_oval.json');
const config = require('../config/simulation.json');

const near = (actual, expected, tolerance, label) => {
  assert.equal(actual.length, expected.length, label);
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= tolerance, `${label}, value ${i}: ${value} != ${expected[i]}`));
};
const driver = (name) => readFileSync(join(root, `config/house_drivers/${name}.onnx`));

test('a model sees the same in the browser as in Python', async () => {
  const { sense, senseCount } = await import('../renderer/senses.js');
  const { Road } = await import('../renderer/road.js');
  const road = new Road(oval);
  assert.equal(senseCount(config.sensors), trace.observations[0].length);
  trace.states.forEach((state, i) => {
    const last = [state.previous_steering_command, state.previous_longitudinal_command];
    near([...sense(oval, road, config, state, last)], trace.observations[i], 1e-6, `state ${i}`);
  });
});

test('a model answers the same in the browser as in ONNX Runtime', async () => {
  const { readModel } = await import('../renderer/onnx.js');
  const models = [
    [driver('Mika'), trace.driver],
    [Buffer.from(trace.every_operator.model, 'base64'), trace.every_operator.actions],
  ];
  for (const [bytes, actions] of models) {
    const run = readModel(bytes, 23, 2);
    trace.observations.forEach((values, i) => near(run(values), actions[i], 1e-5, `answer ${i}`));
  }
});

test('files that are not usable models are refused with a reason', async () => {
  const { readModel } = await import('../renderer/onnx.js');
  assert.throws(() => readModel(driver('Mika'), 20, 2), /expects 23 inputs/);
  assert.throws(() => readModel(driver('Mika'), 23, 3), /3 outputs/);
  assert.throws(() => readModel(Buffer.from('not a model at all'), 23, 2), /not an ONNX file/);
  assert.throws(() => readModel(driver('Mika').subarray(0, 9000), 23, 2), /not an ONNX file/);
  assert.throws(() => readModel(new Uint8Array(), 23, 2), /not an ONNX file/);
  const odd = Buffer.from(driver('Mika'));
  odd.write('Tank', odd.indexOf('Tanh'));
  assert.throws(() => readModel(odd, 23, 2), /uses Tank/);
});

test('a house driver laps Monaco in the browser as fast as in Python', async () => {
  const { Autopilot } = await import('../renderer/autopilot.js');
  const { readModel } = await import('../renderer/onnx.js');
  const { carAt, cornersOff, hitsBarrier, stepCar } = await import('../renderer/physics.js');
  const { Progress } = await import('../renderer/playback.js');
  const { Road } = await import('../renderer/road.js');
  const track = require('../tracks/train/monaco.json');
  const recorded = require('../renderer/laps/monaco.json').drivers.find(({ name }) => name === 'Mika');
  const road = new Road(track);
  const autopilot = new Autopilot(readModel(driver('Mika'), 23, 2), config);
  const start = road.at(...track.centerline[0]);
  const progress = new Progress(road);
  let state = carAt(start.x, start.y, start.heading);
  let ticks = 0;
  while (progress.update('car', state.x, state.y) < road.length && ticks < 9000) {
    const action = autopilot.action(state, { track, road });
    state = stepCar(state, action, config.car, 1 / config.tick_hz, cornersOff(track, state, config.car) > 0, road.at(state.x, state.y).slope);
    assert.ok(!hitsBarrier(track, state, config.car), `wall after ${ticks} ticks`);
    ticks += 1;
  }
  assert.ok(Math.abs(ticks / config.tick_hz - recorded.lap_time_s) < 0.2, `${ticks / config.tick_hz} s, not ${recorded.lap_time_s} s`);
});
