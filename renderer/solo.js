/* SYNAPSE solo race: one lap against the house drivers and the player's own best, all as ghosts. */

import * as THREE from 'three';
import { LIVERIES, buildCar, fadeCar, inLane, overlapFade, poseCar } from './car.js';
import { Gearbox } from './engine.js';
import { StartLights, Tower, numberRows, towerRow } from './hud.js';
import { distancesAlong, lapAt, timeAtDistance } from './laps.js';
import { $ } from './page.js';
import { lapTime } from './playback.js';
import { Player } from './player.js';
import { bestRace, saveRace, setUpTrackPicker } from './saved.js';
import { disposeScene } from './scene.js';

const COUNTDOWN_S = 2.5;
const LEVEL_S = 0.05; // Cars closer than this keep their places.
const GRID_LANES = [-2, 2, -4, 4]; // The ghosts start beside the player, who has the middle.
const SPREAD_S = 6; // Then they take this long to reach the line they really drove.
const COASTING_MPS2 = -1; // A ghost that slows down more than this is off the throttle.
const VOICES = [0.94, 1.05, 1.1];
const MAX_FRAME_S = 0.1; // After a pause, carry on instead of catching up.

const game = await (await fetch('game.json')).json();
const lights = new StartLights();
let race = null;

const player = new Player(game.config, {
  tick: (state) => { if (race.result === null) race.frames.push(frameOf(state)); },
  lap: (seconds) => { if (race.result === null) finish(seconds); },
});

/** Return a state in the form that recorded laps use. */
function frameOf(state) {
  const values = { ...state, steer: state.steering_angle };
  return race.laps.fields.map((name) => Number(values[name].toFixed(3)));
}

function buildGhost(lap, livery, number, voice) {
  const model = buildCar(livery, number);
  const row = towerRow(livery, lap.name);
  row.classList.toggle('unranked', voice === null);
  return { lap, livery, model, row, voice, gearbox: new Gearbox(), speed: 0, distances: distancesAlong(player.road, lap.frames) };
}

/** Bring out the house drivers, and the player's best race if there is one. */
function buildGhosts() {
  if (race.group) {
    player.stage.scene.remove(race.group);
    disposeScene(race.group);
  }
  race.ghosts = race.laps.drivers.map((lap, i) => buildGhost(lap, LIVERIES[i + 1], i + 2, VOICES[i]));
  const best = bestRace(player.track);
  // Your own ghost makes no sound and is never solid: it would only be taken for you.
  if (best !== null) race.ghosts.push(buildGhost({ name: 'Your best', ...best }, LIVERIES[0], 1, null));
  race.group = new THREE.Group().add(...race.ghosts.map(({ model }) => model));
  player.stage.scene.add(race.group);
}

async function openTrack() {
  const id = $('track').value;
  const laps = await (await fetch(`laps/${id}.json`)).json();
  if (id !== $('track').value) return; // Another track was picked while this one loaded.
  race = { laps, group: race?.group };
  player.openTrack(game.tracks[id]);
  buildGhosts();
  restart();
}

function restart() {
  if (race === null) return;
  if (race.result?.improved) buildGhosts();
  Object.assign(race, { countdown: COUNTDOWN_S, result: null, frames: [], paused: false });
  const me = towerRow(LIVERIES[0], 'You');
  me.classList.add('followed');
  race.tower = new Tower($('standing-list'), [me, ...race.ghosts.map(({ row }) => row)], LEVEL_S);
  lights.hide();
  player.restart();
  $('standings').hidden = false;
  $('panel').hidden = true;
}

function setPaused(paused) {
  if (race === null || race.result !== null) return;
  race.paused = paused;
  $('panel').hidden = !paused;
  $('panel-title').textContent = 'Paused';
  $('panel-text').textContent = '';
  $('results').replaceChildren();
  $('resume').hidden = false;
  if (paused) player.speakers.scape?.silence();
}

/** Everyone's time over the lap. The ghosts' are known from the start. */
function finish(seconds) {
  const previous = bestRace(player.track);
  const entrants = [
    { name: 'You', livery: LIVERIES[0], time: seconds, className: 'followed' },
    ...race.ghosts.map(({ lap, livery, row }) => ({ name: lap.name, livery, time: lap.lap_time_s, className: row.className })),
  ].sort((a, b) => a.time - b.time);
  race.frames.push(frameOf(player.state));
  race.result = { improved: saveRace(player.track, { lap_time_s: seconds, frames: race.frames }) };

  const house = race.laps.drivers.filter((lap) => lap.lap_time_s < seconds).length;
  $('panel-title').textContent = house === 0 ? 'You won!' : `You finished P${house + 1}`;
  $('panel-text').textContent = lapTime(seconds) + (previous === null ? ', your first finish' : comparison(seconds - previous.lap_time_s));
  const rows = entrants.map(({ name, livery, time, className }) => {
    const row = towerRow(livery, name);
    row.className = className;
    row.querySelector('.detail').textContent = time === seconds ? lapTime(time) : signed(time - seconds, 2);
    return row;
  });
  numberRows(rows);
  $('results').replaceChildren(...rows);
  $('standings').hidden = true;
  $('resume').hidden = true;
  $('panel').hidden = false;
}

const comparison = (change) => (
  change < 0 ? `, a new best by ${(-change).toFixed(2)} s` : `, ${change.toFixed(2)} s off your best`
);

/** Hold the cars until the lights go out. Return whether the race is on. */
function countDown(seconds) {
  race.countdown -= seconds;
  const lit = lights.update(race.countdown / COUNTDOWN_S);
  if (lit !== null) player.speakers.scape?.beep(lit > 0 ? 440 : 880);
  return race.countdown <= 0;
}

/** Place the ghosts for this moment of the race, and return how the audible ones sound. */
function drawGhosts(seconds) {
  const { time, pose } = player;
  const spread = Math.max(0, 1 - time / SPREAD_S);
  const heard = [];
  race.ghosts.forEach((ghost, i) => {
    const { lap, model, voice } = ghost;
    model.visible = time < lap.lap_time_s;
    if (!model.visible) return;
    const car = inLane(lapAt(race.laps, lap, time), GRID_LANES[i] * spread);
    poseCar(model, car, seconds, player.road);
    fadeCar(model, voice === null ? 1 : overlapFade(car, pose));
    if (voice === null) return;
    const pedal = car.speed - ghost.speed < COASTING_MPS2 * seconds ? 0 : 1;
    ghost.speed = car.speed;
    heard.push({ ...car, voice, engine: ghost.gearbox.update(car.speed, pedal, seconds) });
  });
  return heard;
}

/** Rivals ahead of the player have a minus: they were there earlier. */
const signed = (gap, digits) => `${gap < 0 ? '−' : '+'}${Math.abs(gap).toFixed(digits)}`;

/** List everyone by the time between them and the player at the player's place on the track. */
function showGaps() {
  const { time } = player;
  const gaps = race.ghosts.map(({ distances, lap }) => timeAtDistance(distances, player.distance, race.laps.tick_hz, lap.lap_time_s) - time);
  race.ghosts.forEach(({ row }, i) => { row.querySelector('.detail').textContent = signed(gaps[i], 1); });
  race.tower.update([0, ...gaps]);
  race.tower.showPlace($('place'), 0);
  $('clock').textContent = lapTime(player.lapSeconds);
}

function draw(seconds) {
  if (race === null || race.paused) return;
  if (countDown(seconds)) player.advance(seconds);
  player.draw(seconds, drawGhosts(seconds));
  if (race.result === null) showGaps();
}

player.listen({
  KeyR: restart,
  Escape: () => setPaused(!race?.paused),
  KeyP: () => setPaused(!race?.paused),
});
addEventListener('blur', () => setPaused(true));
$('resume').addEventListener('click', () => setPaused(false));
$('restart').addEventListener('click', restart);

setUpTrackPicker($('track'), game.tracks, openTrack);
await openTrack();
player.stage.animate((seconds) => draw(Math.min(seconds, MAX_FRAME_S)));
