const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');

const read = (name) => JSON.parse(readFileSync(`${__dirname}/../${name}`, 'utf8'));

test('an opponent drives by itself from the start line, and goes on after a crash', async () => {
  const { Opponent } = await import('../renderer/opponent.js');
  const { Road } = await import('../renderer/road.js');
  const track = read('tracks/train/monaco.json');
  const config = read('config/simulation.json');
  let rests = 0;
  const flatOut = { action: () => [0, 1], rest: () => { rests += 1; } };
  const opponent = new Opponent('Flat out', flatOut, config);
  const road = new Road(track);
  for (let start = 0; start < 2; start += 1) { // It can line up again.
    rests = 0;
    opponent.start(track, road);
    for (let i = 0; i < 20 * config.tick_hz; i += 1) opponent.tick();
    const { lap } = opponent;
    assert.equal(lap.frames.length, 20 * config.tick_hz);
    assert.ok(Math.hypot(lap.frames[0][0] - track.centerline[0][0], lap.frames[0][1] - track.centerline[0][1]) < 0.1);
    assert.ok(lap.distances.at(-1) > 100);
    assert.ok(rests > 1, 'it never hit a wall');
  }
});
