/* The Workshop's backdrop: a slow, endless walk along the pit lane at night, past every team's garages. */

import * as THREE from 'three';
import { copies, mergeBoxes, painted } from './boxes.js';
import { LIVERIES, buildCar } from './car.js';
import { randomFrom } from './random.js';
import { NIGHT_LAYER } from './scene.js';

// x runs along the pit lane, y up and z out of the garages, whose doors are at z = 0. Lengths are in metres.
const BAY_M = 7;
const SPAN_M = BAY_M + 0.02; // Neighbours overlap a little, so that no gap shows between them.
const DEPTH_M = 8;
const DOOR_M = 3.2;
const ROOF_M = 7.5;
const LANE_M = 16;
const WALL_M = 0.3;
const CARS_PER_TEAM = 2;
const LAMPS = 5; // The nearest garages have real lights; the haze hides that the others do not.
const WALK_MPS = 0.6;
const FRAME_S = 1 / 30;
const NIGHT = 0x0b0f18;
const TYRE_COLORS = ['#e8452c', '#ffd23f', '#f4f6f8'];

const bothSides = (build) => [-1, 1].flatMap(build);

/** A mechanic seen from the front, in the team's colours. */
function mechanic(x, z, { body, accent }) {
  return [
    ...bothSides((side) => [
      { size: [0.17, 0.85, 0.2], at: [x + side * 0.11, 0.43, z], color: '#20242c' },
      { size: [0.13, 0.62, 0.18], at: [x + side * 0.31, 1.14, z], color: body },
    ]),
    { size: [0.48, 0.65, 0.26], at: [x, 1.17, z], color: body },
    { size: [0.5, 0.1, 0.28], at: [x, 1.2, z], color: accent },
    { size: [0.27, 0.28, 0.27], at: [x, 1.65, z], color: '#c98f68' },
    { size: [0.31, 0.12, 0.31], at: [x, 1.81, z], color: accent },
  ];
}

/** Everything in one garage that only reflects light. */
function bayBoxes(livery, random) {
  const { body, accent } = livery;
  const middle = -DEPTH_M / 2;
  const cabinet = (side, z) => [
    { size: [0.6, 1, 1.3], at: [side * 2.95, 0.5, z], color: body },
    { size: [0.66, 0.06, 1.36], at: [side * 2.95, 1.03, z], color: '#d5dae0' },
    ...[0.25, 0.5, 0.75].map((y) => ({ size: [0.02, 0.03, 1.1], at: [side * 2.64, y, z], color: '#20242c' })),
  ];
  return [
    { size: [SPAN_M, 0.1, DEPTH_M], at: [0, -0.05, middle], color: '#596270' },
    { size: [2.7, 0.02, 5.8], at: [0, 0.01, -3.4], color: '#39414d' },
    { size: [SPAN_M, DOOR_M, 0.1], at: [0, DOOR_M / 2, -DEPTH_M], color: '#e4e8ec' },
    { size: [SPAN_M, 0.7, 0.04], at: [0, 1.6, -DEPTH_M + 0.08], color: body },
    { size: [SPAN_M, 0.14, 0.05], at: [0, 1.18, -DEPTH_M + 0.09], color: accent },
    { size: [SPAN_M, 0.1, DEPTH_M], at: [0, DOOR_M, middle], color: '#2a303a' },
    ...bothSides((side) => [
      { size: [WALL_M / 2, DOOR_M, DEPTH_M], at: [side * (BAY_M - WALL_M / 2) / 2, DOOR_M / 2, middle], color: '#cfd5db' },
      { size: [0.04, 0.35, DEPTH_M], at: [side * (BAY_M / 2 - WALL_M / 2 - 0.02), 2.2, middle], color: body },
      { size: [WALL_M, DOOR_M, 0.3], at: [side * (SPAN_M - WALL_M) / 2, DOOR_M / 2, 0], color: '#aeb6bf' },
      { size: [0.08, 0.08, 5.6], at: [side * 1.5, 2.72, -3.6], color: '#20242c' },
    ]),
    ...[-2.4, -4, -5.6].flatMap((z) => cabinet(random() < 0.5 ? -1 : 1, z)),
    // The front of the building
    { size: [SPAN_M, 1, 0.3], at: [0, DOOR_M + 0.5, 0.05], color: body },
    { size: [SPAN_M, 0.14, 0.34], at: [0, DOOR_M + 0.1, 0.06], color: accent },
    { size: [SPAN_M, ROOF_M - DOOR_M - 1, 0.3], at: [0, (ROOF_M + DOOR_M + 1) / 2, -0.1], color: '#6f7a88' },
    { size: [SPAN_M, 0.2, 1.6], at: [0, ROOF_M, 0.5], color: '#cfd5db' },
    // The pit lane and this garage's own box
    { size: [SPAN_M, 0.1, LANE_M], at: [0, -0.05, LANE_M / 2], color: '#2b2f37' },
    { size: [SPAN_M, 0.01, 0.12], at: [0, 0.005, 6.4], color: '#f4f6f8' },
    { size: [5.6, 0.01, 0.1], at: [0, 0.005, 5.6], color: accent },
    ...bothSides((side) => [{ size: [0.1, 0.01, 4.6], at: [side * 2.8, 0.005, 3.3], color: accent }]),
    ...mechanic(-2.1 + random() * 0.4, -0.9 - random() * 2, livery),
    ...mechanic(1.7 + random() * 0.4, -1.5 - random() * 3, livery),
  ];
}

/** Everything in one garage that shines by itself: lamps, screens and the windows upstairs. */
function bayLamps({ glow }, random) {
  return [
    ...bothSides((side) => [{ size: [0.12, 0.04, 5.4], at: [side * 1.5, 2.66, -3.6], color: '#f3f8ff' }]),
    ...[-1.6, -5.6].map((z) => ({ size: [3, 0.04, 0.12], at: [0, 2.66, z], color: '#f3f8ff' })),
    ...[-2.1, -0.7, 0.7, 2.1].map((x) => ({ size: [1.1, 0.6, 0.05], at: [x, 2.55, -DEPTH_M + 0.12], color: random() < 0.5 ? '#2f6f9f' : '#1d8a6b' })),
    { size: [SPAN_M, 0.06, 0.05], at: [0, DOOR_M + 1.03, 0.2], color: glow },
    ...[-2.3, 0, 2.3].map((x) => ({ size: [1.9, 1.3, 0.05], at: [x, 5.7, 0.08], color: random() < 0.6 ? '#8a6a3a' : '#1a2230' })),
  ];
}

/** Stacked sets of tyres beside the door, each with its compound's coloured ring. */
function buildTyres(random) {
  const stacks = bothSides((side) => [-0.55, -1.45].map((z) => [side * 2.85, z]));
  const placements = stacks.flatMap(([x, z]) => {
    const tint = new THREE.Color(TYRE_COLORS[Math.floor(random() * TYRE_COLORS.length)]);
    return [0, 1, 2].map((level) => ({ position: [x, 0.21 + level * 0.42, z], turn: 0, tint }));
  });
  const surface = (settings) => new THREE.MeshStandardMaterial({ roughness: 0.9, ...settings });
  return new THREE.Group().add(
    copies(new THREE.CylinderGeometry(0.42, 0.42, 0.4, 14), surface({ color: 0x1b1c20 }), placements.map(({ tint, ...place }) => place)),
    copies(new THREE.CylinderGeometry(0.425, 0.425, 0.07, 14), surface({}), placements),
  );
}

function buildBay(livery, number, onStands, random) {
  const car = buildCar(livery, number);
  car.position.z = -3.4;
  if (onStands) {
    car.position.y = 0.3;
    for (const wheel of car.userData.wheels) wheel.visible = false;
  }
  const stands = [-1.3, 1.3].map((z) => ({ size: [0.7, 0.42, 0.14], at: [0, 0.21, -3.4 + z], color: '#e8452c' }));
  const boxes = [...bayBoxes(livery, random), ...(onStands ? stands : [])];
  return new THREE.Group().add(
    new THREE.Mesh(mergeBoxes(boxes), painted()),
    new THREE.Mesh(mergeBoxes(bayLamps(livery, random)), new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false })),
    buildTyres(random),
    car,
  );
}

/** Return `x` moved by whole lengths of the row to where it is nearest to the camera. */
const wrap = (x, length) => x - length * Math.round(x / length);

const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'low-power' });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.8;

const scene = new THREE.Scene();
scene.background = new THREE.Color(NIGHT);
scene.fog = new THREE.Fog(NIGHT, 14, 29);
const laneLight = new THREE.DirectionalLight(0xbfd0ff, 0.9); // The floodlights behind the camera
laneLight.position.set(-4, 6, 10);
scene.add(new THREE.HemisphereLight(0xaec4ff, 0x39404c, 0.8), laneLight);
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 40);
camera.layers.enable(NIGHT_LAYER); // The cars' coloured light

const random = randomFrom(7);
const teams = LIVERIES.flatMap((livery) => Array(CARS_PER_TEAM).fill(livery));
const bays = teams.map((livery, index) => buildBay(livery, index + 1, index % CARS_PER_TEAM === 1, random));
const lamps = Array.from({ length: LAMPS }, () => new THREE.PointLight(0xf3f8ff, 26, 14));
for (const lamp of lamps) lamp.position.set(0, 2.2, -2.2);
scene.add(...bays, ...lamps);

function draw(seconds) {
  const walked = seconds * WALK_MPS;
  for (const row of [bays, lamps]) row.forEach((item, index) => { item.position.x = wrap(index * BAY_M - walked, row.length * BAY_M); });
  camera.position.set(0, 2.1 + 0.15 * Math.sin(seconds / 5), 9 + 0.7 * Math.sin(seconds / 11));
  camera.lookAt(3 + Math.sin(seconds / 17), 1.5, -2);
  renderer.render(scene, camera);
}

const still = matchMedia('(prefers-reduced-motion: reduce)');
let time = 0;
function fit() {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight, false);
  draw(time);
}
addEventListener('resize', fit);
fit();

// Half the screen's frames are plenty for a slow walk, and leave the computer to the training.
let last = 0;
renderer.setAnimationLoop((now) => {
  const seconds = (now - last) / 1000;
  if (still.matches || seconds < FRAME_S * 0.9) return;
  last = now;
  time += Math.min(seconds, 0.1);
  draw(time);
});
