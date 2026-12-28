const test = require('node:test');
const assert = require('node:assert/strict');

const shapes = import('../renderer/shapes.js');

test('no building touches a wall or the road', async () => {
  const { distanceTo } = await shapes;
  const { SURROUNDINGS } = await import('../renderer/surroundings.js');
  for (const [name, { buildings }] of Object.entries(SURROUNDINGS)) {
    const track = require(`../tracks/train/${name}.json`);
    assert.ok(buildings.length > 20, `${name} has ${buildings.length} buildings`);
    for (const [height, ...flat] of buildings) {
      assert.ok(height > 0);
      assert.ok(flat.length >= 6 && flat.length % 2 === 0 && flat.every(Number.isFinite));
      const ring = [];
      for (let i = 0; i < flat.length; i += 2) ring.push([flat[i], flat[i + 1]]);
      for (const line of [track.barrier_left, track.barrier_right, track.centerline]) {
        for (const [x, y] of line) {
          if (Math.hypot(x - ring[0][0], y - ring[0][1]) > 400) continue;
          assert.ok(distanceTo(ring, x, y) > 1, `a ${name} building stands at ${x}, ${y}`);
        }
      }
    }
  }
});

test('the harbour is made of finite points', async () => {
  const { SURROUNDINGS } = await import('../renderer/surroundings.js');
  const { sea, piers, yachts, hills } = SURROUNDINGS.monaco;
  for (const [points, size] of [[sea, 2], [piers.flat(), 2], [yachts, 4], [hills, 3]]) {
    assert.ok(points.length > 0);
    assert.ok(points.every((point) => point.length === size && point.every(Number.isFinite)));
  }
});

test('shape helpers measure outlines, laps and corners', async () => {
  const { isInside, distanceTo, indexAt, sharpestCorners, turnTowards } = await shapes;
  const square = [[0, 0], [10, 0], [10, 10], [0, 10]];
  assert.equal(isInside(square, 5, 5), true);
  assert.equal(isInside(square, 15, 5), false);
  assert.equal(distanceTo(square, 5, 5), 0);
  assert.equal(distanceTo(square, 13, 14), 5);
  for (const [dx, dy] of [[1, 0], [0, 1], [-0.6, 0.8], [0.6, -0.8]]) {
    const turn = turnTowards([dx, dy]); // three.js turns +z to (sin, cos) in x and z.
    assert.ok(Math.abs(Math.sin(turn) - dx) < 1e-9 && Math.abs(Math.cos(turn) + dy) < 1e-9);
  }
  const lap = { L: 100, centerline: Array(10), s: [0, 10, 20, 30, 40, 50, 60, 70, 80, 90], curvature: [3, 0, 0, 0, -2, 0, 0, 0, 0, 4] };
  assert.equal(indexAt(lap, -5), 9);
  assert.equal(indexAt(lap, 105), 0);
  assert.deepEqual(sharpestCorners(lap, 2, 20), [9, 4]);
});

test('the tunnel has its real length and is open to the sea', async () => {
  const { heightUnderRoof, indexAt } = await shapes;
  const { SURROUNDINGS } = await import('../renderer/surroundings.js');
  const { sea, tunnels: [tunnel, ...others] } = SURROUNDINGS.monaco;
  assert.equal(others.length, 0);
  const { from, to, open } = tunnel;
  assert.ok(to - from > 300 && to - from < 450);
  const track = require('../tracks/train/monaco.json');
  const middle = indexAt(track, (from + to) / 2);
  const toSea = (side) => Math.min(...sea.map(([x, y]) => Math.hypot(x - track[side][middle][0], y - track[side][middle][1])));
  assert.ok(toSea(open) < toSea(open === 'barrier_left' ? 'barrier_right' : 'barrier_left'));
  assert.equal(heightUnderRoof(16, [tunnel], (from + to) / 2), 5);
  assert.equal(heightUnderRoof(3.6, [tunnel], (from + to) / 2), 3.6);
  assert.equal(heightUnderRoof(16, [tunnel], to + 500), 16);
  assert.equal(heightUnderRoof(16, [], 800), 16);
});
