const test = require('node:test');
const assert = require('node:assert/strict');

const oval = require('./fixtures/tracks/synthetic_oval.json');

test('the map adds up to the gap at the finish and stops where a car gave up', async () => {
  const { compareLaps } = await import('../renderer/trackmap.js');
  const { Lap } = await import('../renderer/laps.js');
  const { Road } = await import('../renderer/road.js');
  const road = new Road(oval);
  const drive = (speed, until) => {
    const lap = new Lap(road, { tick_hz: 30, fields: ['x', 'y'] });
    for (let s = 0; s <= until; s += speed / 30) lap.push(road.pointAt(s));
    return lap;
  };
  const [slow, fast, stopped] = [drive(40, road.length), drive(50, road.length), drive(50, road.length / 2)];
  slow.time = road.length / 40;
  fast.time = road.length / 50;
  const pieces = compareLaps(slow, fast, road.length, 10);
  const total = pieces.reduce((sum, { lost }) => sum + lost, 0);
  assert.ok(Math.abs(total - (slow.time - fast.time)) < 1e-6);
  assert.ok(pieces.every(({ lost }) => lost > 0));
  const known = compareLaps(stopped, fast, road.length, 10).map(({ lost }) => lost !== null);
  assert.deepEqual(known.slice(0, 4), [true, true, true, true]);
  assert.deepEqual(known.slice(5), [false, false, false, false, false]);
  assert.ok(compareLaps(slow, undefined, road.length, 10).every(({ lost }) => lost === null));
});
