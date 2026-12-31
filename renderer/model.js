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

/** Return the names of the drivers trained on this computer, or null when the game runs on somebody else's. */
export async function trainedDrivers() {
  const answer = await fetch('drivers.json');
  return answer.ok ? answer.json() : null;
}

/** Return a driver for one of the `trainedDrivers`. */
export async function openTrained(name, engine) {
  const files = await Promise.all(MODEL_FILES.map(async (file) => {
    const answer = await fetch(`driver/${file}?name=${encodeURIComponent(name)}`);
    if (!answer.ok) throw new Error(await answer.text());
    return new File([await answer.blob()], file);
  }));
  return openModel(files, engine);
}

const NOTICE_S = 6;
const PICKED = 'your model';

/**
 * Let the player choose who drives, and pass the model to `use`, or null for the player. The address of the page can
 * name a trained driver. On somebody else's server, where those can't be listed, the player picks the files instead.
 */
export async function setUpDriverPicker(engine, use) {
  const select = $('driver');
  let current = '';
  const choose = async (name, open) => {
    select.disabled = true;
    try {
      if (name !== '') notify(`Getting ${name} ready…`, NOTICE_S);
      use(await open());
      if (name !== '') notify(`${name} drives.`);
      current = name;
    } catch (error) {
      notify(`${name} cannot drive: ${error.message}`, NOTICE_S);
    }
    select.disabled = false;
    select.value = current;
  };
  let picked = null;
  select.addEventListener('change', () => {
    const name = select.value;
    if (name === '') choose(name, () => null);
    else choose(name, () => (picked === null ? openTrained(name, engine) : openModel(picked, engine)));
  });

  const names = await trainedDrivers();
  if (names !== null) {
    select.append(...names.map((name) => new Option(name)));
    const asked = new URLSearchParams(location.search).get('driver');
    if (asked !== null) await choose(asked, () => openTrained(asked, engine));
    return;
  }
  $('driver-files').hidden = false;
  $('model-files').addEventListener('change', async ({ target }) => {
    picked = [...target.files];
    if (![...select.options].some(({ value }) => value === PICKED)) select.append(new Option(PICKED));
    await choose(PICKED, () => openModel(picked, engine));
    target.value = '';
  });
}
