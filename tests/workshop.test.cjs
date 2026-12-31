const test = require('node:test');
const assert = require('node:assert/strict');

const design = import('../renderer/design.js');
const training = import('../renderer/training.js');

test('sliders keep the weights of every style', async () => {
  const { STYLES, WISHES, sliderOf, weightOf, styleOf } = await design;
  const defaults = Object.fromEntries(Object.keys(WISHES).map((name) => [name, 0]));
  for (const [style, changes] of Object.entries(STYLES)) assert.equal(styleOf({ ...defaults, ...changes }, defaults), style);
  assert.equal(styleOf({ ...defaults, speed: 3 }, defaults), undefined);
  for (const [name, { most }] of Object.entries(WISHES)) {
    assert.equal(weightOf(name, 0), 0);
    assert.equal(weightOf(name, 100), most);
    assert.equal(sliderOf(name, most), 100);
    assert.equal(sliderOf(name, -most), 0);
    for (const slider of [10, 50, 90]) assert.ok(Math.abs(sliderOf(name, weightOf(name, slider)) - slider) <= 1);
  }
});

test('sensors turn to free places and the front one stays', async () => {
  const { MAX_SENSORS, newSensor, turnSensor } = await design;
  assert.equal(turnSensor([0, 30], 0, 50), 0);
  assert.equal(turnSensor([0, 30], 1, 47), 45);
  assert.equal(turnSensor([0, 30], 1, 200), 90);
  assert.notEqual(turnSensor([0, 30], 1, 1), 0);
  let angles = [0];
  while (angles.length < MAX_SENSORS) angles = [...angles, newSensor(angles)];
  assert.equal(new Set(angles).size, MAX_SENSORS);
  assert.ok(angles.every((angle) => Math.abs(angle) <= 90));
});

test('typed sensor angles are checked', async () => {
  const { parseAngles } = await design;
  assert.deepEqual(parseAngles('0, -12.5,90'), [0, -12.5, 90]);
  for (const text of ['', '10,20', '0,0', '0,91', '0,x', '0,', Array.from({ length: 17 }, (_, i) => i).join()]) assert.throws(() => parseAngles(text), text);
});

test('a copy gets the next free name', async () => {
  const { freeName } = await design;
  assert.equal(freeName('driver-1', []), 'driver-1');
  assert.equal(freeName('driver-1', ['driver-1', 'driver-2']), 'driver-3');
  assert.equal(freeName('mika', ['mika']), 'mika-2');
});

const run = { path: 'artifacts/runs/a', steps: 50, budget_steps: 100 };
const status = (state, metrics = {}, more = {}) => ({ kind: 'training', output_dir: run.path, state, metrics, lines: [], error: null, ...more });

test('training is described by its own state only', async () => {
  const { describeTraining, isTraining } = await training;
  assert.equal(isTraining({ ...status('running'), output_dir: 'other' }, run), false);
  assert.deepEqual(describeTraining(run, status('idle')), { text: 'Stopped at 50 of 100 steps', share: 0.5 });
  assert.deepEqual(describeTraining(run, status('running', { budget_used: 75, budget_steps: 100 })), { text: 'Practising: 75 of 100 steps', share: 0.75 });
  assert.equal(describeTraining(run, status('running', { teacher_round: 2, teacher_rounds: 5 })).text, 'Copying the teacher: round 2 of 5');
  assert.match(describeTraining(run, status('failed', {}, { lines: ['Traceback', 'ValueError: bad reward', ''] })).text, /bad reward$/);
  assert.equal(describeTraining({ ...run, steps: 100 }, status('idle')).text, 'Trained for 100 steps');
});

test('charts use readable units and leave out missing values', async () => {
  const { chartPoints, ticks } = await training;
  assert.deepEqual(chartPoints([{ steps: 1, lap: null }, { steps: 2, lap: 0.5 }], 'lap'), [{ steps: 2, value: 50 }]);
  assert.deepEqual(ticks(100), [0, 25, 50, 75, 100]);
  assert.ok(ticks(101).at(-1) >= 101);
});

test('a track fits its picture', async () => {
  const { fitTrack } = await training;
  const place = fitTrack([[0, 0], [200, 0], [200, 100], [0, 100]], 100, 10);
  assert.deepEqual(place(0, 0), [10, 70]);
  assert.deepEqual(place(200, 100), [90, 30]);
});

test('laps are told and played', async () => {
  const { describeLap, describeSavedLap, playable } = await training;
  assert.equal(describeSavedLap({ lap_time_s: 95.5, driven: '20261231T101500' }), 'Your 1:35.50, 31 Dec 10:15');
  assert.equal(describeLap({ status: 'crashed', distance_m: 42.4 }), 'got 42 m far');
  assert.equal(describeLap({ status: 'crashed', distance_m: 1240 }), 'got 1.2 km far');
  const frame = { x: 1, y: 2, heading: 3, speed: 4, steering_command: 0.5 };
  const shown = playable({ tick_hz: 30, frames: Array(31).fill(frame), result: { status: 'finished' } });
  assert.equal(shown.seconds, 1);
  assert.deepEqual(shown.lap.frames[0], [1, 2, 3, 4, 0.5]);
});
