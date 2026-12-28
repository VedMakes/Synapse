/* SYNAPSE main menu: pick what to do and where, over a flight along the chosen track. */

import * as THREE from 'three';
import { lapTime } from './playback.js';
import { Road } from './road.js';
import { bestLap, setUpTrackPicker } from './saved.js';
import { buildTrackScene, createStage, disposeScene } from './scene.js';

const FLIGHT_MPS = 30;
const FLIGHT_HEIGHT_M = 16;
const LOOK_AHEAD_M = 70;
const MAX_FRAME_S = 0.1;

const $ = (id) => document.getElementById(id);
const stage = createStage($('view'));
const clock = new THREE.Clock();
const still = matchMedia('(prefers-reduced-motion: reduce)');
const { tracks } = await (await fetch('game.json')).json();
let flight = null;

/** Move a point on the centerline forwards along the road. */
const advance = (road, { x, y, heading }, metres) => road.at(x + metres * Math.cos(heading), y + metres * Math.sin(heading));

const above = ({ x, y, height }, metres) => new THREE.Vector3(x, height + metres, -y);

function openTrack() {
  const track = tracks[$('track').value];
  if (flight !== null) {
    stage.scene.remove(flight.scenery);
    disposeScene(flight.scenery);
  }
  const road = new Road(track);
  const start = road.at(...track.centerline[0]);
  const scenery = buildTrackScene(track);
  stage.scene.add(scenery);
  flight = { road, scenery, at: start, target: above(advance(road, start, LOOK_AHEAD_M), 0) };
  stage.camera.position.copy(above(start, FLIGHT_HEIGHT_M));

  const best = bestLap(track);
  $('track-facts').textContent = `${(road.length / 1000).toFixed(1)} km. ${best ? `Your best lap: ${lapTime(best)}` : 'No lap set yet.'}`;
}

function fly(seconds) {
  const ease = 1 - Math.exp(-1.5 * seconds);
  flight.at = advance(flight.road, flight.at, FLIGHT_MPS * seconds);
  stage.camera.position.lerp(above(flight.at, FLIGHT_HEIGHT_M), ease);
  flight.target.lerp(above(advance(flight.road, flight.at, LOOK_AHEAD_M), 0), ease);
}

setUpTrackPicker($('track'), tracks, openTrack);
// Coming back with the browser's Back button must show a lap set in the meantime.
addEventListener('pageshow', ({ persisted }) => { if (persisted) location.reload(); });
openTrack();
stage.renderer.setAnimationLoop(() => {
  const seconds = Math.min(clock.getDelta(), MAX_FRAME_S);
  if (!still.matches) fly(seconds);
  stage.camera.lookAt(flight.target);
  stage.followSun(flight.target);
  stage.render();
});
