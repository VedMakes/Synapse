/* The Workshop's lap viewer: a driver's best lap of a track, filmed over and over, with better laps as they are driven. */

import { LIVERIES, buildCar, poseCar } from './car.js';
import { Director } from './cinema.js';
import { lapAt } from './laps.js';
import { $ } from './page.js';
import { lapTime } from './playback.js';
import { Road } from './road.js';
import { buildTrackScene, createStage } from './scene.js';
import { SURROUNDINGS } from './surroundings.js';
import { playable } from './training.js';

const MAX_FRAME_S = 0.1;

const query = new URLSearchParams(location.search);
const driver = query.get('driver');
$('driver-name').textContent = driver;
$('back').href = `./#driver/${encodeURIComponent(driver)}`;

async function loadLap() {
  const search = new URLSearchParams({ output_dir: `artifacts/runs/${driver}`, track: query.get('track') });
  const response = await fetch(`api/lap?${search}`);
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

let replay;
try {
  replay = await loadLap();
} catch (error) {
  $('facts').textContent = error.message;
  throw error;
}
const { track } = replay;
const road = new Road(track);
const stage = createStage($('view'));
stage.setNight(false);
const car = buildCar(LIVERIES[0], 1);
stage.scene.add(buildTrackScene(track), car);
const director = new Director(stage.camera, track, road, SURROUNDINGS[track.meta.id]?.tunnels ?? []);

let shown = null;
let time = 0;
function show(next) {
  shown = playable(next);
  time = 0;
  director.cut();
  const { status, lap_time_s } = shown.result;
  $('facts').textContent = `${track.meta.display_name}: ${status === 'finished' ? lapTime(lap_time_s) : 'has not finished a lap yet'}`;
}
show(replay);

let loading = false;
stage.animate((seconds) => {
  const step = Math.min(seconds, MAX_FRAME_S);
  time += step;
  if (time >= shown.seconds && !loading) {
    // A driver in training may have driven a better lap in the meantime. Without an answer, the same lap plays again.
    loading = true;
    loadLap().catch(() => replay).then((next) => {
      replay = next;
      show(replay);
      loading = false;
    });
  }
  const state = lapAt(shown.format, shown.lap, time);
  poseCar(car, state, step, road);
  director.film(car, state.speed, step);
  stage.followSun(car.position);
  $('track-facts').textContent = `${Math.round(state.speed * 3.6)} km/h`;
});
