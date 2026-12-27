/* SYNAPSE test drive: one car on the keyboard, simulated in this page. */

import * as THREE from 'three';
import { Keyboard } from './keyboard.js';
import { carAt, hitsBarrier, isOffTrack, stepCar } from './physics.js';
import { Progress, lapTime, lerp, lerpAngle } from './playback.js';
import { Recorder } from './recorder.js';
import { Road } from './road.js';
import { buildF1CarModel, buildTrackScene, createStage, disposeScene, placeOnRoad, poseCar } from './scene.js';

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
const SKID_MARKS = 1500;
const SKID_SLIP_MPS = 2.5;
const MAX_FRAME_S = 0.1; // After a pause, carry on instead of catching up.

const $ = (id) => document.getElementById(id);
const stage = createStage($('view'));
const clock = new THREE.Clock();
const keyboard = new Keyboard();
const recorder = new Recorder();
const model = buildF1CarModel('#ffd23f', '#17130a', '1');
const skids = new THREE.InstancedMesh(
  new THREE.PlaneGeometry(0.3, 0.9).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.45, depthWrite: false }),
  SKID_MARKS,
);
skids.frustumCulled = false;
stage.scene.add(model, skids);

const game = await (await fetch('game.json')).json();
const dt = 1 / game.config.tick_hz;
let car = { ...game.config.car };
// Models race the standard car, so only driving that car can teach them.
const isStandard = () => Object.keys(TUNABLE).every((key) => car[key] === game.config.car[key]);
let drive = null;
let scenery = null;

const bestKey = () => `synapse-best-${game.tracks[$('track').value].meta.content_hash}`;

function showLaps() {
  const best = Number(localStorage.getItem(bestKey()));
  const last = drive.last === null ? '' : `Last ${lapTime(drive.last)}  `;
  $('laps').textContent = last + (best ? `Best ${lapTime(best)}` : '');
}

let noticeTimer = 0;
function notify(text) {
  $('notice').textContent = text;
  $('notice').hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 2500);
}

/** Put a resting car on the centerline at its nearest point to (x, y). */
function placeCar(road, x, y) {
  const nearest = road.at(x, y);
  return carAt(nearest.x, nearest.y, nearest.heading);
}

function restart() {
  const track = game.tracks[$('track').value];
  const road = new Road(track);
  const state = placeCar(road, ...track.centerline[0]);
  const progress = new Progress(road);
  progress.update('me', state.x, state.y);
  drive = { track, road, state, previous: state, progress, laps: 0, lapTicks: 0, last: null, pending: 0, off: false, placed: false };
  keyboard.release();
  recorder.start(track);
  skids.count = 0;
  drive.marks = 0;
  showLaps();
}

function openTrack() {
  if (scenery !== null) {
    stage.scene.remove(scenery);
    disposeScene(scenery);
  }
  scenery = buildTrackScene(game.tracks[$('track').value]);
  stage.scene.add(scenery);
  restart();
}

function tick() {
  const { track, road, state } = drive;
  drive.previous = state;
  const action = keyboard.action(state, car, dt);
  if (isStandard()) recorder.add(state, action);
  drive.state = stepCar(state, action, car, dt, drive.off, road.at(state.x, state.y).slope);
  drive.lapTicks += 1;
  if (hitsBarrier(track, drive.state, car)) {
    notify('Into the wall!');
    recorder.crash();
    recorder.start(track);
    drive.state = placeCar(road, drive.state.x, drive.state.y);
    drive.previous = drive.state;
    keyboard.steering = 0;
  }
  drive.off = isOffTrack(track, drive.state, car);
  leaveSkids();

  const laps = Math.floor(drive.progress.update('me', drive.state.x, drive.state.y) / road.length);
  if (laps > drive.laps) {
    drive.laps = laps;
    drive.last = drive.lapTicks * dt;
    drive.lapTicks = 0;
    const best = Number(localStorage.getItem(bestKey()));
    if (!best || drive.last < best) {
      localStorage.setItem(bestKey(), drive.last);
      notify(`New best lap: ${lapTime(drive.last)}`);
    }
    showLaps();
  }
}

const placement = new THREE.Object3D();
function leaveSkids() {
  const { x, y, heading, speed, lateral_velocity: sideways, yaw_rate: yawRate } = drive.state;
  const axle = 0.5 * car.wheelbase_m;
  if (Math.abs(sideways - axle * yawRate) < SKID_SLIP_MPS) return;
  for (const side of [-0.8, 0.8]) {
    placeOnRoad(
      placement, drive.road,
      x - axle * Math.cos(heading) - side * Math.sin(heading),
      y - axle * Math.sin(heading) + side * Math.cos(heading),
      heading + Math.atan2(sideways, speed),
    );
    placement.position.y += 0.05;
    placement.updateMatrix();
    skids.setMatrixAt(drive.marks % SKID_MARKS, placement.matrix);
    drive.marks += 1;
  }
  skids.count = Math.min(drive.marks, SKID_MARKS);
  skids.instanceMatrix.needsUpdate = true;
}

function draw(seconds) {
  drive.pending += Math.min(seconds, MAX_FRAME_S);
  while (drive.pending >= dt) {
    drive.pending -= dt;
    tick();
  }
  const { previous: a, state: b } = drive;
  const t = drive.pending / dt;
  const heading = lerpAngle(a.heading, b.heading, t);
  const speed = lerp(a.speed, b.speed, t);
  const steer = lerp(a.steering_angle, b.steering_angle, t);
  poseCar(model, { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), heading, speed, steer }, seconds, drive.road);

  // Look where the car is going, so a slide shows the car's side.
  const travel = heading + 0.6 * Math.atan2(b.lateral_velocity, Math.max(b.speed, 5));
  const [climbX, climbY] = drive.road.at(model.position.x, -model.position.z).slope;
  const climb = climbX * Math.cos(travel) + climbY * Math.sin(travel);
  const behind = new THREE.Vector3(-Math.cos(travel) * 9, 3.6 - 9 * climb, Math.sin(travel) * 9).add(model.position);
  stage.camera.position.lerp(behind, drive.placed ? 1 - Math.exp(-9 * seconds) : 1);
  stage.camera.lookAt(model.position.x, model.position.y + 1.3, model.position.z);
  stage.followSun(model.position);
  stage.camera.fov = 54 + 0.35 * speed;
  stage.camera.updateProjectionMatrix();
  drive.placed = true;

  $('clock').textContent = lapTime(drive.lapTicks * dt);
  $('recorded').textContent = isStandard() ? `Recorded ${lapTime(recorder.ticks * dt)}` : 'Not recording: reset the car first.';
  $('speed').textContent = `${Math.round(speed * 3.6)} km/h${drive.off ? ', off track' : ''}`;
}

function showTuning() {
  $('tuning').replaceChildren(...Object.entries(TUNABLE).map(([key, [name, min, max]]) => {
    const label = document.createElement('label');
    const value = document.createElement('output');
    const slider = Object.assign(document.createElement('input'), { type: 'range', min, max, step: (max - min) / 100 });
    slider.value = car[key];
    value.textContent = car[key];
    slider.addEventListener('input', () => {
      if (isStandard()) recorder.start(drive.track);
      car[key] = Number(slider.value);
      value.textContent = slider.value;
    });
    label.append(`${name} `, value, slider);
    return label;
  }));
}

addEventListener('keydown', (event) => {
  if (event.target.matches('input, select, button, summary')) return;
  if (event.code === 'KeyR') restart();
  if (keyboard.set(event.code, true)) event.preventDefault();
});
addEventListener('keyup', (event) => keyboard.set(event.code, false));
addEventListener('blur', () => keyboard.release());
// Hand the keys back to the car after a control has been used.
$('standings').addEventListener('change', () => document.activeElement.blur());
$('standings').addEventListener('click', ({ target }) => target.closest('button, summary')?.blur());
$('track').addEventListener('change', openTrack);
$('defaults').addEventListener('click', () => {
  car = { ...game.config.car };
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

$('track').replaceChildren(...Object.entries(game.tracks).map(([id, track]) => new Option(track.meta.display_name ?? id, id)));
showTuning();
openTrack();
stage.renderer.setAnimationLoop(() => {
  draw(clock.getDelta());
  stage.render();
});
