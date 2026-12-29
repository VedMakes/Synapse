const test = require('node:test');
const assert = require('node:assert/strict');

test('cars change places only once they are clearly ahead', async () => {
  const { settle } = await import('../renderer/hud.js');
  assert.deepEqual(settle([0, 1, 2], [0, -0.04, 0.02], 0.05), [0, 1, 2]);
  assert.deepEqual(settle([0, 1, 2], [0, -0.06, -3], 0.05), [2, 1, 0]);
  // A finisher goes to the front, but never past one that finished before.
  assert.deepEqual(settle([0, 1, 2], [-Infinity, -90, -Infinity], 1), [0, 2, 1]);
});
