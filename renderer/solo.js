/* SYNAPSE solo race: one lap against the house drivers and the player's own best, all as ghosts. */

import { Contest } from './contest.js';
import { Lap } from './laps.js';
import { openModel, setUpModelPicker } from './model.js';
import { $ } from './page.js';
import { lapTime } from './playback.js';
import { Player } from './player.js';
import { bestRace, saveRace, setUpTrackPicker } from './saved.js';

const MAX_FRAME_S = 0.1; // After a pause, carry on instead of catching up.

const game = await (await fetch('game.json')).json();
let laps = null;
let contest = null;
let paused = false;
let improved = false;

const player = new Player(game.config, {
  tick: (state) => { if (contest.racing) contest.record(state); },
  lap: (seconds) => { if (contest.racing) finish(seconds); },
});

/** Bring out the house drivers, and the player's best race if there is one. */
function lineUp() {
  contest?.leave();
  const rivals = laps.drivers.map((lap) => ({ name: lap.name, lap: new Lap(player.road, laps, lap) }));
  const best = bestRace(player.track);
  if (best !== null) rivals.push({ name: 'Your best', lap: new Lap(player.road, laps, best), shadow: true });
  contest = new Contest(player, laps, rivals);
}

async function openTrack() {
  const id = $('track').value;
  const loaded = await (await fetch(`laps/${id}.json`)).json();
  if (id !== $('track').value) return; // Another track was picked while this one loaded.
  laps = loaded;
  player.openTrack(game.tracks[id]);
  lineUp();
  restart();
}

function restart() {
  if (contest === null) return;
  if (improved) lineUp();
  improved = false;
  paused = false;
  contest.restart();
  contest.hideResults();
}

function setPaused(value) {
  if (contest === null || !contest.racing) return;
  paused = value;
  $('panel').hidden = !paused;
  $('panel-title').textContent = 'Paused';
  $('panel-text').textContent = '';
  $('results').replaceChildren();
  $('map').replaceChildren();
  $('resume').hidden = false;
  if (paused) player.speakers.scape?.silence();
}

function finish(seconds) {
  const previous = bestRace(player.track);
  contest.finish(seconds);
  $('resume').hidden = true;
  $('panel-text').textContent = lapTime(seconds);
  if (player.automatic) return; // The best race is for the player's own driving.
  improved = saveRace(player.track, { lap_time_s: seconds, frames: contest.mine.frames });
  $('panel-text').textContent += previous === null ? ', your first finish' : comparison(seconds - previous.lap_time_s);
}

const comparison = (change) => (
  change < 0 ? `, a new best by ${(-change).toFixed(2)} s` : `, ${change.toFixed(2)} s off your best`
);

/** Start again with somebody else at the wheel. */
function setDriver(driver) {
  player.setDriver(driver);
  $('driver-status').textContent = player.automatic ? 'Your model drives.' : 'You drive.';
  $('model-clear').hidden = !player.automatic;
  restart();
}

player.listen({
  KeyR: restart,
  Escape: () => setPaused(!paused),
  KeyP: () => setPaused(!paused),
});
addEventListener('blur', () => setPaused(true));
$('resume').addEventListener('click', () => setPaused(false));
$('restart').addEventListener('click', restart);

setUpModelPicker(async (files) => setDriver(await openModel(files, game.engine)));
$('model-clear').addEventListener('click', () => setDriver(player.keyboard));
$('driver-status').textContent = 'You drive.';
setUpTrackPicker($('track'), game.tracks, openTrack);
await openTrack();
player.stage.animate((seconds) => { if (!paused) contest.draw(Math.min(seconds, MAX_FRAME_S)); });
