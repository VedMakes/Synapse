/* Picking an exported model from this computer. In races that players' browsers drive, it never leaves it. */

import { Autopilot } from './autopilot.js';
import { readModel } from './onnx.js';
import { $, notify } from './page.js';
import { senseCount } from './senses.js';

export const MODEL_FILES = ['manifest.json', 'model.onnx', 'training_contract.json'];

/** Return the picked files by name, or explain which ones belong together. */
export function modelFiles(files) {
  const byName = new Map([...files].map((file) => [file.name, file]));
  if (byName.size !== MODEL_FILES.length || MODEL_FILES.some((name) => !byName.has(name))) {
    throw new Error(`Select these three files together: ${MODEL_FILES.join(', ')}`);
  }
  return byName;
}

/** Return a driver for an exported model. `game` tells which engine and settings it must be made for. */
export async function openModel(files, game) {
  const byName = modelFiles(files);
  const readJson = async (name) => {
    try {
      return Object(JSON.parse(await byName.get(name).text()));
    } catch {
      throw new Error(`${name} is damaged`);
    }
  };
  const [manifest, contract] = await Promise.all(['manifest.json', 'training_contract.json'].map(readJson));
  if (manifest.environment_code_hash !== game.engine) throw new Error('This model was exported for a different engine version; export it again');
  if (contract.config_hash !== game.config_hash) throw new Error('This model was trained with different simulation settings');
  const bytes = new Uint8Array(await byName.get('model.onnx').arrayBuffer());
  return new Autopilot(readModel(bytes, senseCount(game.config.sensors), 2), game.config);
}

const NOTICE_S = 6;

/** Pass the files picked on this page to `use`, and show why they cannot be used when it throws. */
export function setUpModelPicker(use) {
  $('model-files').addEventListener('change', async ({ target }) => {
    try {
      await use([...target.files]);
    } catch (error) {
      notify(error.message, NOTICE_S);
    }
    target.value = '';
  });
}
