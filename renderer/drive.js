/* SYNAPSE practice: the player alone on a track, with a car to tune and driving to record. */

import { $, notify } from './page.js';
import { lapTime } from './playback.js';
import { Player } from './player.js';
import { Recorder } from './recorder.js';
import { bestLap, saveLap, setUpTrackPicker } from './saved.js';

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

const game = await (await fetch('game.json')).json();
const recorder = new Recorder();
let last = null;
const player = new Player(game.config, {
  tick: (state, action) => { if (isStandard()) recorder.add(state, action); },
  wall: () => {
    recorder.crash();
    recorder.start(player.track);
  },
  lap: (seconds) => {
    last = seconds;
    if (saveLap(player.track, seconds)) notify(`New best lap: ${lapTime(seconds)}`);
    showLaps();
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

function begin() {
  last = null;
  recorder.start(player.track);
  showLaps();
}

function openTrack() {
  player.openTrack(game.tracks[$('track').value]);
  begin();
}

function draw(seconds) {
  player.advance(seconds);
  player.draw(seconds);
  $('clock').textContent = lapTime(player.lapSeconds);
  $('recorded').textContent = isStandard() ? `Recorded ${lapTime(recorder.ticks * player.dt)}` : 'Not recording: reset the car first.';
}

function showTuning() {
  $('tuning').replaceChildren(...Object.entries(TUNABLE).map(([key, [name, min, max]]) => {
    const label = document.createElement('label');
    const value = document.createElement('output');
    const slider = Object.assign(document.createElement('input'), { type: 'range', min, max, step: (max - min) / 100 });
    slider.value = car[key];
    value.textContent = car[key];
    slider.addEventListener('input', () => {
      if (isStandard()) recorder.start(player.track);
      car[key] = Number(slider.value);
      value.textContent = slider.value;
    });
    label.append(`${name} `, value, slider);
    return label;
  }));
}

player.listen({
  KeyR: () => {
    player.restart();
    begin();
  },
});
$('defaults').addEventListener('click', () => {
  Object.assign(car, game.config.car);
  showTuning();
});
$('save').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(recorder.export(game.config))], { type: 'application/json' }));
  Object.assign(document.createElement('a'), { href: url, download: 'synapse-driving.json' }).click();
  URL.revokeObjectURL(url);
});
addEventListener('beforeunload', (event) => {
  if (!recorder.saved) event.preventDefault();
});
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
showTuning();
openTrack();
player.stage.animate((seconds) => {
  countFrame(seconds);
  draw(Math.min(seconds, MAX_FRAME_S));
});
