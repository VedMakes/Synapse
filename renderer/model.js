/* Picking an exported model from this computer. It never leaves it. */

import { Autopilot } from './autopilot.js';
import { readModel } from './onnx.js';
import { $, notify } from './page.js';
import { senseCount } from './senses.js';

const MODEL_FILES = ['manifest.json', 'model.onnx', 'training_contract.json'];

/** Return the picked files by name, or explain which ones belong together. */
function modelFiles(files) {
  const byName = new Map([...files].map((file) => [file.name, file]));
  if (byName.size !== MODEL_FILES.length || MODEL_FILES.some((name) => !byName.has(name))) {
    throw new Error(`Select these three files together: ${MODEL_FILES.join(', ')}`);
  }
  return byName;
}

/**
 * Return a driver for an exported model made for this `engine`. It keeps the distance sensors it was
 * trained with; the car and the rules of the race must be the game's own.
 */
export async function openModel(files, engine) {
  const byName = modelFiles(files);
  const readJson = async (name) => {
    try {
      return Object(JSON.parse(await byName.get(name).text()));
    } catch {
      throw new Error(`${name} is damaged`);
    }
  };
  const [manifest, contract] = await Promise.all(['manifest.json', 'training_contract.json'].map(readJson));
  if (manifest.environment_code_hash !== engine) throw new Error('This model was exported for a different engine version; export it again');
  const answer = await fetch(`rules.json?rays=${contract.observation?.ray_angles_deg}`);
  if (!answer.ok) throw new Error(`This model's distance sensors are not allowed: ${await answer.text()}`);
  const { config, config_hash: configHash } = await answer.json();
  if (contract.config_hash !== configHash) throw new Error('This model was trained with different simulation settings');
  const bytes = new Uint8Array(await byName.get('model.onnx').arrayBuffer());
  return new Autopilot(readModel(bytes, senseCount(config.sensors), 2), config);
}

const NOTICE_S = 6;

/** Pass the files picked on this page to `use`, and show why they cannot be used when it throws. */
export function setUpModelPicker(use) {
  const load = async (files) => {
    try {
      await use(files);
    } catch (error) {
      notify(error.message, NOTICE_S);
    }
  };
  $('model-files').addEventListener('change', async ({ target }) => {
    await load([...target.files]);
    target.value = '';
  });
  // The Workshop's "Race this model" opens this page and hands over the files when asked.
  if (window.opener === null) return;
  addEventListener('message', ({ source, origin, data }) => {
    const local = ['127.0.0.1', 'localhost'].includes(new URL(origin).hostname);
    if (source === window.opener && local && Array.isArray(data?.modelFiles)) load(data.modelFiles);
  });
  window.opener.postMessage('synapse-ready', '*');
}
