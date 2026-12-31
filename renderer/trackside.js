/* What stands along the road on every track: grandstands, banners over the road, boards on the walls and braking signs. */

import * as THREE from 'three';
import { copies, mergeBoxes, painted } from './boxes.js';
import { randomFrom } from './random.js';
import { indexAt, sharpestCorners, turnTowards } from './shapes.js';

const WALLS = ['barrier_left', 'barrier_right'];
const CORNERS = 7; // How many of the sharpest corners get stands, boards and braking signs.
const CORNERS_APART_M = 180;

const BAY_M = 14.5; // Stands are rows of bays, so that they follow a bend.
const BAY_RADIUS_M = 9;
const ROWS = 5;
const SEATS = 16;
const STAND_FOOTING_M = 4; // Reaches into the ground, so that no side floats on a slope.
const CROWD = [0xf4c7a1, 0xe10600, 0xfacc15, 0x2563eb, 0xf8fafc, 0xec4899, 0x22c55e];

const SKIN = [0xf4c7a1, 0xc68642, 0x8d5524, 0xffdbac];
const EMPTY_SHARE = 0.35;
const FLAG_SHARE = 0.12;
// Like table football players, fans share a rod: every other seat of a row. Each rod hops to its own beat, in spells.
// `moves` holds that beat, and for a flag how far along the cloth is and how much it sways.
const CHEER = `
  float beat = moves.x;
  float thrill = 0.25 + 0.75 * smoothstep( -0.3, 0.6, sin( clock * 0.5 + beat * 40.0 ) );
  transformed.y += 0.45 * thrill * abs( sin( clock * ( 3.5 + 2.0 * beat ) + beat * 6.28 ) );
  transformed.y += 0.15 * moves.y * sin( clock * 9.0 - moves.y * 4.0 + beat * 6.28 );
  transformed.xz += 0.25 * moves.z * vec2( sin( clock * 3.0 + beat * 6.28 ), cos( clock * 3.0 + beat * 6.28 ) );`;

const BANNER_SPACING_M = 600;
const BANNER_CLEARANCE_M = 7;
const BANNER_HEIGHT_M = 2.2;
const BANNER_COLORS = [['#facc15', '#14213d'], ['#e10600', '#fff7e6'], ['#1d4ed8', '#d9f99d'], ['#ec4899', '#ffffff']];
const SLOGANS = ['SYNAPSE', 'TRAIN IT', 'RACE IT', 'BRAKE LATER', 'BEAT YOUR GHOST'];
const BOARD_PANEL_M = 10;

/** Return the point a given distance outside a barrier, and the direction away from the road there. */
export function beside(track, index, side, distance) {
  const [x, y] = track[side][index];
  const [roadX, roadY] = track.centerline[index];
  const width = Math.hypot(x - roadX, y - roadY);
  const away = [(x - roadX) / width, (y - roadY) / width];
  return { x: x + away[0] * distance, y: y + away[1] * distance, away, width };
}

/**
 * Stand an object of the given radius beside the road, its back to the open land,
 * on whichever of the sides has more room. Return null where none has enough, and at a tunnel.
 */
export function placeBeside(track, index, gap, radius, land, sides = WALLS) {
  if (track.tunnels.some(({ from, to }) => track.s[index] > from - radius && track.s[index] < to + radius)) return null;
  const [spot] = sides.map((side) => {
    const place = beside(track, index, side, gap + radius);
    let nearest = Infinity;
    for (const [x, y] of track.centerline) nearest = Math.min(nearest, Math.hypot(x - place.x, y - place.y));
    return { ...place, room: nearest - place.width - radius };
  }).sort((a, b) => b.room - a.room);
  if (spot.room < -0.1) return null;
  const object = new THREE.Group();
  object.position.set(spot.x, land(spot.x, spot.y), -spot.y);
  object.rotation.y = turnTowards(spot.away);
  return object;
}

/** The wall on the outside of a bend. Nothing there hides the road ahead. */
const outerWall = (track, index) => (track.curvature[index] > 0 ? 'barrier_right' : 'barrier_left');

/** Return the boxes of the fans in one bay. */
function fansIn(place, random) {
  const pick = (colors) => colors[Math.floor(random() * colors.length)];
  const boxes = [];
  place.updateMatrix();
  for (let row = 0; row < ROWS; row++) {
    const beats = [random(), random()];
    for (let seat = 0; seat < SEATS; seat++) {
      if (random() < EMPTY_SHARE) continue;
      const beat = beats[seat % 2];
      const [x, y, z] = [-6.4 + seat * 0.85, 1.85 + row * 0.9, -3.7 + row * 1.6];
      const tall = 0.85 + 0.3 * random();
      const add = (size, at, color, moves = [beat, 0, 0]) => boxes.push({ size, at: [x + at[0], y + at[1], z + at[2]], color, moves, place: place.matrix });
      add([0.5, 0.75 * tall, 0.4], [0, 0.375 * tall, 0], pick(CROWD));
      add([0.32, 0.32, 0.32], [0, 0.93 * tall, 0], pick(SKIN));
      if (random() >= FLAG_SHARE) continue;
      const color = pick(CROWD);
      add([0.05, 1.5, 0.05], [0.3, 1.45, -0.25], 0x94a3b8, [beat, 0, 1]);
      for (const strip of [0, 1, 2]) add([0.35, 0.65, 0.03], [0.5 + 0.35 * strip, 1.88, -0.25], strip === 1 ? 0xffffff : color, [beat, 0.5 + 0.35 * strip, 1]);
    }
  }
  return boxes;
}

/** Build stands along the start straight and outside the sharpest corners, with a crowd in them. */
export function buildGrandstands(track, land) {
  const rows = [
    { from: 15, bays: 9 },
    ...sharpestCorners(track, CORNERS, CORNERS_APART_M).map((i) => (
      { from: track.s[i] - 2 * BAY_M, bays: 5, sides: [outerWall(track, i)] }
    )),
  ];
  const stands = [];
  const middles = []; // Of each row, where its crowd is heard from.
  for (const { from, bays, sides } of rows) {
    const row = [];
    for (let bay = 0; bay < bays; bay++) {
      const place = placeBeside(track, indexAt(track, from + bay * BAY_M), 3, BAY_RADIUS_M, land, sides);
      const clear = place && [...stands.flat(), ...row].every(({ position }) => position.distanceTo(place.position) > BAY_M - 1.5);
      if (clear) row.push(place);
    }
    const middle = (axis) => row.reduce((sum, { position }) => sum + position[axis], 0) / row.length;
    if (!row.length) continue;
    stands.push(row);
    middles.push({ x: middle('x'), y: -middle('z') });
  }

  const boxes = Array.from({ length: ROWS }, (_, row) => {
    const top = 1.6 + row * 0.9;
    const color = row % 2 ? 0x2563eb : 0xe10600;
    return [
      { size: [14, top + STAND_FOOTING_M, 1.6], at: [0, (top - STAND_FOOTING_M) / 2, -4 + row * 1.6], color: 0x475569 },
      { size: [13.6, 0.25, 0.7], at: [0, top + 0.12, -3.7 + row * 1.6], color },
    ];
  }).flat();
  boxes.push({ size: [14, 9.5 + STAND_FOOTING_M, 0.4], at: [0, (9.5 - STAND_FOOTING_M) / 2, 4.2], color: 0x334155 });
  boxes.push({ size: [14.4, 0.4, 9.5], at: [0, 9.6, 0], color: 0xe2e8f0 });
  const bay = mergeBoxes(boxes);
  const concrete = painted();
  const cheering = painted([0.5, 0.45, 0.8]);
  cheering.userData.motion = CHEER;
  const random = randomFrom(7);
  const group = new THREE.Group();
  // Each stand is drawn on its own, so that those out of sight cost nothing.
  for (const row of stands) {
    const crowd = new THREE.Mesh(mergeBoxes(row.flatMap((place) => fansIn(place, random))), cheering);
    crowd.receiveShadow = true;
    group.add(copies(bay, concrete, row.map(({ position, rotation }) => ({ position: position.toArray(), turn: rotation.y }))), crowd);
  }
  return { group, places: stands.flat(), middles };
}

/** Paint words side by side on coloured panels. */
function lettering(words, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width * words.length;
  canvas.height = height;
  const ink = canvas.getContext('2d');
  ink.textAlign = 'center';
  ink.textBaseline = 'middle';
  words.forEach((word, i) => {
    const [paper, text] = BANNER_COLORS[i % BANNER_COLORS.length];
    ink.fillStyle = paper;
    ink.fillRect(i * width, 0, width, height);
    ink.fillStyle = text;
    ink.font = `900 ${Math.round(height * 0.72)}px system-ui, sans-serif`;
    ink.fillText(word, (i + 0.5) * width, height * 0.54, width * 0.9);
  });
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/** Hang a banner over the road in every stretch, where the road is straightest and narrowest. They glow at night. */
export function buildBanners(track, name) {
  const group = new THREE.Group();
  const words = [name.toUpperCase(), ...SLOGANS];
  const steel = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.5, userData: { night: new THREE.Color(0x2a2458) } });
  const width = (i) => Math.hypot(...[0, 1].map((axis) => track.barrier_left[i][axis] - track.barrier_right[i][axis]));
  const count = Math.round(track.L / BANNER_SPACING_M);
  for (let slot = 0; slot < count; slot++) {
    // The start has a gantry of its own.
    const options = Array.from({ length: 40 }, (_, k) => indexAt(track, ((slot + 0.25 + k / 80) * track.L) / count));
    const roofed = (i) => track.tunnels.some(({ from, to }) => track.s[i] > from - 30 && track.s[i] < to + 30);
    const cost = (i) => width(i) + 1500 * Math.abs(track.curvature[i]) + (roofed(i) ? Infinity : 0);
    const index = options.reduce((best, i) => (cost(i) < cost(best) ? i : best));
    if (roofed(index)) continue;
    const feet = WALLS.map((side) => beside(track, index, side, 1));
    const crossesRoad = feet.some((foot) => track.centerline.some(([x, y]) => Math.hypot(x - foot.x, y - foot.y) < foot.width));
    if (crossesRoad) continue;

    const span = Math.hypot(feet[0].x - feet[1].x, feet[0].y - feet[1].y);
    const gantry = new THREE.Group();
    gantry.position.set((feet[0].x + feet[1].x) / 2, track.centerline[index][2], -(feet[0].y + feet[1].y) / 2);
    // Turned so that its front faces the cars arriving.
    gantry.rotation.y = turnTowards([feet[1].y - feet[0].y, feet[0].x - feet[1].x]);
    const top = BANNER_CLEARANCE_M + BANNER_HEIGHT_M;
    for (const side of [-1, 1]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.7, top + 4, 0.7), steel);
      post.position.set((side * span) / 2, (top - 4) / 2, 0);
      post.castShadow = true;
      gantry.add(post);
    }
    const beam = new THREE.Mesh(new THREE.BoxGeometry(span, BANNER_HEIGHT_M, 0.5), steel);
    beam.position.y = BANNER_CLEARANCE_M + BANNER_HEIGHT_M / 2;
    beam.castShadow = true;
    gantry.add(beam);
    const panels = Math.max(1, Math.round(span / 12));
    const text = lettering(Array.from({ length: panels }, (_, i) => words[(slot + i) % words.length]), 512, Math.round((512 * BANNER_HEIGHT_M * panels) / span));
    const cloth = new THREE.MeshBasicMaterial({ map: text, color: 0xe5e5e5 });
    for (const [z, turn] of [[0.26, 0], [-0.26, Math.PI]]) {
      const face = new THREE.Mesh(new THREE.PlaneGeometry(span - 0.8, BANNER_HEIGHT_M - 0.2), cloth);
      face.position.set(0, beam.position.y, z);
      face.rotation.y = turn;
      gantry.add(face);
    }
    group.add(gantry);
  }
  return group;
}

/** Paint a strip of boards on the walls facing the start straight and outside the sharpest corners. */
export function buildWallBoards(track) {
  const positions = [];
  const uvs = [];
  const indices = [];
  const n = track.centerline.length;
  const panels = SLOGANS.length;
  const strip = (side, from, to) => {
    const [first, last] = [indexAt(track, from), indexAt(track, to)];
    const count = (last - first + n) % n;
    let along = 0;
    for (let k = 0; k <= count; k++) {
      const i = (first + k) % n;
      const { x, y } = beside(track, i, side, -0.12);
      const height = track[side][i][2];
      if (k > 0) along += Math.hypot(x - positions.at(-6), -y - positions.at(-4));
      // The road runs left to right along the left wall and right to left along the right one.
      const u = ((side === 'barrier_left' ? 1 : -1) * along) / (BOARD_PANEL_M * panels);
      positions.push(x, height + 0.15, -y, x, height + 1.25, -y);
      uvs.push(u, 0, u, 1);
      const a = positions.length / 3 - 2;
      if (k > 0) indices.push(a - 2, a, a - 1, a - 1, a, a + 1);
    }
  };
  for (const side of WALLS) strip(side, 10, 160);
  for (const i of sharpestCorners(track, CORNERS, CORNERS_APART_M)) strip(outerWall(track, i), track.s[i] - 50, track.s[i] + 50);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const map = lettering(SLOGANS, 384, 42);
  map.wrapS = THREE.RepeatWrapping;
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    map, roughness: 0.6, side: THREE.DoubleSide, userData: { night: new THREE.Color().setRGB(0.55, 0.5, 0.9) },
  }));
}

/** Stand signs 150, 100 and 50 m before the sharpest corners, on the outside. */
export function buildBrakingSigns(track) {
  const group = new THREE.Group();
  const post = new THREE.MeshStandardMaterial({ color: 0x334155 });
  for (const distance of [150, 100, 50]) {
    const canvas = document.createElement('canvas');
    [canvas.width, canvas.height] = [128, 96];
    const ink = canvas.getContext('2d');
    ink.fillStyle = '#ffffff';
    ink.fillRect(0, 0, 128, 96);
    ink.fillStyle = '#111827';
    ink.textAlign = 'center';
    ink.textBaseline = 'middle';
    ink.font = '900 68px system-ui, sans-serif';
    ink.fillText(String(distance), 64, 52, 116);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const face = new THREE.MeshBasicMaterial({ map, color: 0xe5e5e5 });
    for (const corner of sharpestCorners(track, CORNERS, CORNERS_APART_M)) {
      const index = indexAt(track, track.s[corner] - distance);
      const { x, y } = beside(track, index, outerWall(track, corner), 0.6);
      const next = track.centerline[(index + 1) % track.centerline.length];
      const [dx, dy] = [0, 1].map((axis) => next[axis] - track.centerline[index][axis]);
      const sign = new THREE.Group();
      sign.position.set(x, track.centerline[index][2], -y);
      sign.rotation.y = turnTowards([-dx, -dy]);
      const board = new THREE.Mesh(new THREE.PlaneGeometry(2, 1.5), face);
      board.position.set(0, 2.5, 0.1);
      const pole = new THREE.Mesh(new THREE.BoxGeometry(0.15, 3.2, 0.15), post);
      pole.position.y = 1.6;
      sign.add(board, pole);
      group.add(sign);
    }
  }
  return group;
}
