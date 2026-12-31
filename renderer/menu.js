/* SYNAPSE main menu: pick what to do and where, while the house drivers lap the chosen track. */

import * as THREE from 'three';
import { LIVERIES, abreast, buildCar, fadeCar, inLane, overlapFade, poseCar } from './car.js';
import { Director } from './cinema.js';
import { lapAt } from './laps.js';
import { lapTime } from './playback.js';
import { Road } from './road.js';
import { bestRace, setUpTrackPicker } from './saved.js';
import { SURROUNDINGS } from './surroundings.js';
import { buildTrackScene, createStage, disposeScene } from './scene.js';

const MAX_FRAME_S = 0.1;

const $ = (id) => document.getElementById(id);
const stage = createStage($('view'));
stage.setNight(Math.random() < 0.5);
const still = matchMedia('(prefers-reduced-motion: reduce)');
const { tracks } = await (await fetch('game.json')).json();
let show = null;

async function openTrack() {
  const id = $('track').value;
  const track = tracks[id];
  const road = new Road(track);
  const best = bestRace(track);
  $('track-facts').textContent = `${(road.length / 1000).toFixed(1)} km. ${best ? `Your best race: ${lapTime(best.lap_time_s)}` : 'No race finished yet.'}`;

  const laps = await (await fetch(`laps/${id}.json`)).json();
  if (id !== $('track').value) return; // Another track was picked while this one loaded.
  if (show !== null) {
    show.director.leave();
    stage.scene.remove(show.group);
    disposeScene(show.group);
  }
  const cars = laps.drivers.map((_, index) => buildCar(LIVERIES[index], index + 1));
  const group = new THREE.Group().add(buildTrackScene(track), ...cars);
  stage.scene.add(group);
  const fastest = laps.drivers.reduce((a, b) => (b.lap_time_s < a.lap_time_s ? b : a));
  const director = new Director(stage.camera, track, road, SURROUNDINGS[id]?.tunnels ?? []);
  show = { road, laps, cars, group, star: laps.drivers.indexOf(fastest), director, time: 0 };
}

function draw(seconds) {
  const { road, laps, cars, star, director } = show;
  show.time += seconds;
  if (show.time >= laps.drivers[star].lap_time_s) { // The show starts over once the car on camera has finished its lap.
    show.time = 0;
    director.cut();
  }
  const drawn = laps.drivers.map((driver, index) => {
    // The slower a car, the bigger its head start, so the one on camera overtakes them all halfway round.
    const headStart = (driver.lap_time_s - laps.drivers[star].lap_time_s) / 2;
    return inLane(lapAt(laps, driver, show.time + headStart), abreast(index, cars.length));
  });
  drawn.forEach((car, index) => {
    poseCar(cars[index], car, seconds, road);
    fadeCar(cars[index], index === star ? 0 : overlapFade(car, drawn[star]));
  });
  director.film(cars[star], drawn[star].speed, seconds);
  stage.followSun(cars[star].position);
}

/** Offer the Workshop when it runs on this computer. Other people's servers don't say, so there the command stays. */
$('training').addEventListener('beforetoggle', async ({ newState }) => {
  if (newState !== 'open') return;
  const answer = await fetch('workshop.json');
  const running = answer.ok && (await answer.json()).open;
  $('workshop-open').hidden = !running;
  $('workshop-get').hidden = running;
});
for (const line of document.querySelectorAll('.command')) {
  const [code, copy] = line.children;
  copy.addEventListener('click', async () => {
    getSelection().selectAllChildren(code); // Ready for Ctrl+C where the browser does not let pages copy.
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = 'Copied';
  });
}

setUpTrackPicker($('track'), tracks, openTrack);
// Coming back with the browser's Back button must show a lap set in the meantime.
addEventListener('pageshow', ({ persisted }) => { if (persisted) location.reload(); });
await openTrack();
stage.animate((seconds) => draw(still.matches ? 0 : Math.min(seconds, MAX_FRAME_S)));
