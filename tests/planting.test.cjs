const test = require('node:test');
const assert = require('node:assert/strict');

const spa = require('../tracks/train/spa.json');

test('trees stand behind the walls, off anything built, and leave the road ahead in view', async () => {
  const { plantTrees } = await import('../renderer/planting.js');
  const { landscapeOf } = await import('../renderer/landscapes.js');
  const { Road } = await import('../renderer/road.js');
  const road = new Road(spa);
  const built = { x: spa.barrier_left[700][0], y: spa.barrier_left[700][1], radius: 40 };
  const trees = plantTrees(spa, road, () => 0, [built], landscapeOf('spa').plants);
  assert.ok(trees.length > 2000, `${trees.length} trees`);
  for (const { x, y } of trees) {
    assert.ok(Math.hypot(x - built.x, y - built.y) >= built.radius);
    road.points.forEach(([px, py], i) => {
      const verge = Math.min(...[spa.barrier_left, spa.barrier_right].map((wall) => Math.hypot(wall[i][0] - px, wall[i][1] - py)));
      assert.ok(Math.hypot(x - px, y - py) > verge, `a tree on the track at ${x}, ${y}`);
    });
  }

  // With tall ground everywhere, any tree left on a line of sight would hide the road.
  const raised = plantTrees(spa, road, () => 1000, [], landscapeOf('spa').plants);
  for (let i = 0; i < road.points.length; i += 30) {
    const [ex, ey] = road.points[i].map((value, axis) => value - 9 * road.directions[i][axis]);
    const [tx, ty] = road.points[(i + 40) % road.points.length];
    const reach = Math.hypot(tx - ex, ty - ey);
    for (const { x, y, width } of raised) {
      const along = ((x - ex) * (tx - ex) + (y - ey) * (ty - ey)) / reach;
      const aside = Math.abs((x - ex) * (ty - ey) - (y - ey) * (tx - ex)) / reach;
      assert.ok(along < 0 || along > reach || aside > width / 2, `a tree hides the road from point ${i}`);
    }
  }
});
