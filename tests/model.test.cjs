const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const simulation = require('../config/simulation.json');

/** Open the house driver Mika as if it was exported with these distance sensors. */
async function open(t, rays, configHash = 'rules') {
  const { openModel } = await import('../renderer/model.js');
  const fetched = t.mock.method(globalThis, 'fetch', async () => Response.json({
    config: { ...simulation, sensors: { ...simulation.sensors, ray_angles_deg: rays } },
    config_hash: 'rules',
  }));
  const files = [
    new File([JSON.stringify({ environment_code_hash: 'engine' })], 'manifest.json'),
    new File([JSON.stringify({ config_hash: configHash, observation: { ray_angles_deg: rays } })], 'training_contract.json'),
    new File([readFileSync(join(__dirname, '../config/house_drivers/Mika.onnx'))], 'model.onnx'),
  ];
  return { opening: openModel(files, 'engine'), openFor: (engine) => openModel(files, engine), fetched };
}

test('a model keeps the distance sensors it was trained with', async (t) => {
  const rays = simulation.sensors.ray_angles_deg.map((angle) => angle / 2);
  const { opening, fetched } = await open(t, rays);
  assert.deepEqual((await opening).config.sensors.ray_angles_deg, rays);
  assert.equal(fetched.mock.calls[0].arguments[0], `rules.json?rays=${rays}`);
});

test('a model is refused when its rules, engine or inputs differ', async (t) => {
  const rays = simulation.sensors.ray_angles_deg;
  await assert.rejects((await open(t, rays, 'other')).opening, /different simulation settings/);
  const { opening, openFor } = await open(t, rays);
  await opening;
  await assert.rejects(openFor('newer'), /different engine version/);
  await assert.rejects((await open(t, [0])).opening);
});
