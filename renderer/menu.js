/* SYNAPSE main menu: pick what to do and where, while the house drivers lap the chosen track. */

import * as THREE from 'three';
import { LIVERIES, abreast, buildCar, inLane, poseCar } from './car.js';
import { lapAt } from './laps.js';
import { lapTime, lerpAngle } from './playback.js';
import { Road } from './road.js';
import { bestRace, setUpTrackPicker } from './saved.js';
import { heightUnderRoof } from './shapes.js';
import { SURROUNDINGS } from './surroundings.js';
import { buildTrackScene, createStage, disposeScene } from './scene.js';

// High and in line with the car, so walls and hillsides stay out of the way.
const SHOT_S = 9; // Then it cuts between behind and in front.
const CAMERA_DISTANCE_M = 20;
const CAMERA_HEIGHT_M = 16;
const SWAY_RAD = 0.45;
const TURN_PER_S = 3;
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
    stage.scene.remove(show.group);
    disposeScene(show.group);
  }
  const cars = laps.drivers.map((_, index) => buildCar(LIVERIES[index], index + 1));
  const group = new THREE.Group().add(buildTrackScene(track), ...cars);
  stage.scene.add(group);
  const fastest = laps.drivers.reduce((a, b) => (b.lap_time_s < a.lap_time_s ? b : a));
  show = { tunnels: SURROUNDINGS[id]?.tunnels ?? [], road, laps, cars, group, fastest, time: 0, heading: null };
}

function draw(seconds) {
  // The show starts over once the car on camera has finished its lap.
  show.time = (show.time + seconds) % show.fastest.lap_time_s;
  const { drivers } = show.laps;
  drivers.forEach((driver, index) => {
    poseCar(show.cars[index], inLane(lapAt(show.laps, driver, show.time), abreast(index, drivers.length)), seconds, show.road);
  });
  const { position } = show.cars[drivers.indexOf(show.fastest)];
  const { heading } = lapAt(show.laps, show.fastest, show.time);
  show.heading = lerpAngle(show.heading ?? heading, heading, 1 - Math.exp(-TURN_PER_S * seconds));
  const shot = show.time / SHOT_S;
  const angle = show.heading + Math.PI * (Math.floor(shot) + 1) + SWAY_RAD * Math.sin(2 * Math.PI * shot);
  const height = heightUnderRoof(CAMERA_HEIGHT_M, show.tunnels, show.road.at(position.x, -position.z).s);
  stage.camera.position.set(Math.cos(angle) * CAMERA_DISTANCE_M, height, -Math.sin(angle) * CAMERA_DISTANCE_M).add(position);
  stage.camera.lookAt(position.x, position.y + 1, position.z);
  stage.followSun(position);
}

setUpTrackPicker($('track'), tracks, openTrack);
// Coming back with the browser's Back button must show a lap set in the meantime.
addEventListener('pageshow', ({ persisted }) => { if (persisted) location.reload(); });
await openTrack();
stage.animate((seconds) => draw(still.matches ? 0 : Math.min(seconds, MAX_FRAME_S)));
