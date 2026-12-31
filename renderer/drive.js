/* SYNAPSE practice: lap after lap, alone or against the player's own drivers, with a car to tune and laps to teach with. */

import { COUNTDOWN_S, Contest } from './contest.js';
import { FRAME_FIELDS } from './laps.js';
import { saveLesson } from './lesson.js';
import { openModel } from './model.js';
import { Opponent } from './opponent.js';
import { $, notify } from './page.js';
import { lapTime } from './playback.js';
import { Player } from './player.js';
import { Recorder } from './recorder.js';
import { bestLap, saveLap, setUpTrackPicker, setWantsToTeach, wantsToTeach } from './saved.js';

const TUNABLE = {
  max_accel_mps2: ['Acceleration', 4, 24],
  max_brake_mps2: ['Brakes', 8, 36],
  peak_lateral_accel_mps2: ['Tyre grip', 8, 36],
  downforce_mps2_per_mps2: ['Downforce', 0, 0.02],
  slide_grip_factor: ['Grip while sliding', 0.5, 1],
  peak_slip_rad: ['Slide warning', 0.05, 0.25],
  runoff_grip_factor: ['Grass grip', 0.2, 1],
  runoff_drag_per_s: ['Grass drag', 0, 1.5],
};
const MAX_FRAME_S = 0.1; // After a pause, carry on instead of catching up.
const MAX_OPPONENTS = 3;
const NOTICE_S = 6;

const game = await (await fetch('game.json')).json();
const format = { tick_hz: game.config.tick_hz, fields: FRAME_FIELDS };
const opponents = new Map(); // The chosen ones, by name.
let contest = null;
let recorder = null; // The current lap. It is always recorded, so the player can decide at its end.
let tuned = false; // Whether any of the lap was driven in another car than the standard one.
let offered = null; // The last lap that can teach, until the player keeps or drops it.
let last = null;
const player = new Player(game.config, {
  tick: (state, action) => {
    recorder.add(state, action);
    tuned ||= !isStandard();
    if (opponents.size === 0) return;
    contest.record(state);
    for (const opponent of opponents.values()) opponent.tick();
  },
  wall: () => recorder.crash(),
  lap: (seconds) => {
    last = seconds;
    if (saveLap(player.track, seconds)) notify(`New best lap: ${lapTime(seconds)}`);
    showLaps();
    if ($('teach').checked) offerLesson(seconds);
    beginLap();
  },
});
const { car } = player;
// Models race the standard car, so only driving that car can teach them.
const isStandard = () => Object.keys(TUNABLE).every((key) => car[key] === game.config.car[key]);

let frames = [];
/** Once a second, show how smoothly the page draws. */
function countFrame(seconds) {
  frames.push(seconds);
  const total = frames.reduce((sum, value) => sum + value, 0);
  if (total < 1) return;
  $('frames').textContent = `${Math.round(frames.length / total)} fps, slowest frame ${Math.round(Math.max(...frames) * 1000)} ms`;
  frames = [];
}

function showLaps() {
  const best = bestLap(player.track);
  $('laps').textContent = (last === null ? '' : `Last ${lapTime(last)}  `) + (best ? `Best ${lapTime(best)}` : '');
}

function beginLap() {
  recorder = new Recorder(player.track);
  tuned = false;
}

/** Put everybody on the start line. */
function restart() {
  contest?.leave();
  for (const opponent of opponents.values()) opponent.start(player.track, player.road);
  contest = new Contest(player, format, [...opponents.values()]);
  contest.restart(opponents.size > 0 ? COUNTDOWN_S : 0);
  $('place').hidden = opponents.size === 0;
  $('standing-list').hidden = opponents.size === 0;
  last = null;
  beginLap();
  showLaps();
}

/** After a lap, ask whether to keep it to teach models with, or say why it cannot. This stays until the next lap ends. */
function offerLesson(seconds) {
  let text = 'without a crash. Save this lap to teach a model?';
  if (recorder.crashed) text = 'with a crash, so this lap cannot teach a model.';
  else if (tuned) text = 'in a tuned car. Only the standard car can teach: reset it under “Tune the car”.';
  offered = recorder.crashed || tuned ? null : recorder;
  $('lesson').hidden = false;
  $('lesson-choices').hidden = offered === null;
  $('lesson-text').textContent = `${lapTime(seconds)} ${text}`;
}

async function keepLesson() {
  if (offered === null) return;
  const recording = offered.export(game.config);
  dropLesson();
  try {
    await saveLesson(recording);
    notify('Lap saved. Choose it in the Workshop under “Who teaches it”.', NOTICE_S);
  } catch (error) {
    notify(`Lap not saved: ${error.message}.`, NOTICE_S);
  }
}

function dropLesson() {
  offered = null;
  $('lesson').hidden = true;
}

function setTeach(value) {
  $('teach').checked = value;
  setWantsToTeach(value);
  if (!value) dropLesson();
}

/** Load one of the player's trained drivers from the game server. */
async function loadOpponent(name) {
  const files = [];
  for (const file of ['manifest.json', 'model.onnx', 'training_contract.json']) {
    const answer = await fetch(`driver/${file}?name=${encodeURIComponent(name)}`);
    if (!answer.ok) throw new Error(await answer.text());
    files.push(new File([await answer.blob()], file));
  }
  return new Opponent(name, await openModel(files, game.engine), game.config);
}

async function chooseOpponent(name, chosen) {
  const boxes = [...$('opponent-list').querySelectorAll('input')];
  for (const box of boxes) box.disabled = true;
  try {
    if (chosen) {
      notify(`Getting ${name} ready…`, NOTICE_S);
      opponents.set(name, await loadOpponent(name));
      notify(`${name} is on the grid.`);
    } else opponents.delete(name);
    restart();
  } catch (error) {
    notify(`${name} cannot race: ${error.message}`, NOTICE_S);
  }
  for (const box of boxes) {
    box.checked = opponents.has(box.value);
    box.disabled = !box.checked && opponents.size === MAX_OPPONENTS;
  }
}

/** List the drivers trained on this computer. The server shows them to nobody else. */
async function listOpponents() {
  const answer = await fetch('drivers.json');
  if (!answer.ok) return;
  const names = await answer.json();
  $('opponents').hidden = false;
  $('opponents-help').textContent = names.length > 0
    ? `Choose up to ${MAX_OPPONENTS}. They start beside you.` : 'Train a driver in the Workshop first.';
  $('opponent-list').replaceChildren(...names.map((name) => {
    const label = Object.assign(document.createElement('label'), { className: 'tick' });
    const box = Object.assign(document.createElement('input'), { type: 'checkbox', value: name });
    box.addEventListener('change', () => chooseOpponent(name, box.checked));
    label.append(box, ` ${name}`);
    return label;
  }));
}

function openTrack() {
  player.openTrack(game.tracks[$('track').value]);
  restart();
}

function showTuning() {
  $('tuning').replaceChildren(...Object.entries(TUNABLE).map(([key, [name, min, max]]) => {
    const label = document.createElement('label');
    const value = document.createElement('output');
    const slider = Object.assign(document.createElement('input'), { type: 'range', min, max, step: (max - min) / 100 });
    slider.value = car[key];
    value.textContent = car[key];
    slider.addEventListener('input', () => {
      car[key] = Number(slider.value);
      value.textContent = slider.value;
    });
    label.append(`${name} `, value, slider);
    return label;
  }));
}

player.listen({
  KeyR: restart,
  KeyL: () => setTeach(!$('teach').checked),
  Enter: keepLesson,
});
$('defaults').addEventListener('click', () => {
  Object.assign(car, game.config.car);
  showTuning();
});
$('teach').addEventListener('change', ({ target }) => setTeach(target.checked));
$('lesson-save').addEventListener('click', keepLesson);
$('lesson-drop').addEventListener('click', dropLesson);
$('copy').addEventListener('click', async () => {
  const settings = JSON.stringify(Object.fromEntries(Object.keys(TUNABLE).map((key) => [key, car[key]])), null, 2);
  try {
    await navigator.clipboard.writeText(settings);
    notify('Settings copied.');
  } catch {
    notify(settings); // The clipboard needs HTTPS or localhost.
  }
});

setUpTrackPicker($('track'), game.tracks, openTrack);
$('teach').checked = wantsToTeach();
showTuning();
openTrack();
listOpponents();
player.stage.animate((seconds) => {
  countFrame(seconds);
  contest.draw(Math.min(seconds, MAX_FRAME_S));
});
