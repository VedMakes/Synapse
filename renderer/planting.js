/* Where trees stand around a track: loose clumps beside the road, low ones inside the lap, forest behind. No rendering. */

import { randomFrom } from './random.js';

const SEED = 11;
const SPACING_M = 9;
const MARGIN_M = 6; // Between the barriers and the nearest tree.
const FOREST_FROM_M = 45; // Outside the lap, trees close up into forest over this range.
const FOREST_FULL_M = 90;
const FOREST_END_M = 260;
const CLUMP_M = 40;
const CLUMP_COVER = 0.3; // Share of the open land that has clumps.
const ROAD_STEP = 3; // Every third centerline point is close enough for placing trees.

const EYE_BACK_M = 9; // The chase camera.
const EYE_UP_M = 3.6;
const LOOK_AHEAD_M = [40, 80, 120, 170, 230, 300];
const SIGHT_CLEARANCE_M = 1.5;

/** Return smooth noise from 0 to 1 that changes over `scale` metres. */
function smoothNoise(random, scale) {
  const size = 64;
  const knots = Float64Array.from({ length: size * size }, random);
  const at = (column, row) => knots[(((row % size) + size) % size) * size + (((column % size) + size) % size)];
  return (x, y) => {
    const [c, r] = [Math.floor(x / scale), Math.floor(y / scale)];
    const [u, v] = [x / scale - c, y / scale - r];
    return (at(c, r) * (1 - u) + at(c + 1, r) * u) * (1 - v) + (at(c, r + 1) * (1 - u) + at(c + 1, r + 1) * u) * v;
  };
}

function isInside(ring, x, y) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [[ax, ay], [bx, by]] = [ring[i], ring[j]];
    if (ay > y !== by > y && x < ax + ((bx - ax) * (y - ay)) / (by - ay)) inside = !inside;
  }
  return inside;
}

/** Return the trees that do not hide the road ahead from a driver anywhere on the lap. */
function clearSightlines(trees, road) {
  const cell = 10;
  const key = (x, y) => `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
  const cells = Map.groupBy(trees, ({ x, y }) => key(x, y));
  const hiding = new Set();
  const n = road.points.length;
  const pointsPerMetre = n / road.length;
  for (let i = 0; i < n; i += ROAD_STEP) {
    const [dx, dy] = road.directions[i];
    const eye = [road.points[i][0] - dx * EYE_BACK_M, road.points[i][1] - dy * EYE_BACK_M, road.height[i] + EYE_UP_M];
    for (const ahead of LOOK_AHEAD_M) {
      const j = (i + Math.round(ahead * pointsPerMetre)) % n;
      const ray = [road.points[j][0] - eye[0], road.points[j][1] - eye[1], road.height[j] - eye[2]];
      const reach = Math.hypot(ray[0], ray[1]);
      for (let along = 0; along < reach; along += cell / 2) {
        const [x, y, z] = eye.map((value, axis) => value + (ray[axis] * along) / reach);
        for (const ox of [-cell, 0, cell]) {
          for (const oy of [-cell, 0, cell]) {
            for (const tree of cells.get(key(x + ox, y + oy)) ?? []) {
              const aside = Math.abs((tree.x - eye[0]) * ray[1] - (tree.y - eye[1]) * ray[0]) / reach;
              if (aside < tree.width / 2 + SIGHT_CLEARANCE_M && tree.ground + tree.height > z) hiding.add(tree);
            }
          }
        }
      }
    }
  }
  return trees.filter((tree) => !hiding.has(tree));
}

/**
 * Plant trees around a track, given the land's height at any point and the circles to keep free as `{ x, y, radius }`.
 * Each tree has a place, its `ground` height, `height`, `width`, a `shade` from 0 to 1 and whether it is `near` the road.
 */
export function plantTrees(track, road, land, taken) {
  const random = randomFrom(SEED);
  const clump = smoothNoise(random, CLUMP_M);
  const verges = road.points.map(([x, y], i) => (
    Math.max(...[track.barrier_left, track.barrier_right].map((wall) => Math.hypot(wall[i][0] - x, wall[i][1] - y)))
  )).filter((_, i) => i % ROAD_STEP === 0);
  const line = road.points.filter((_, i) => i % ROAD_STEP === 0);
  const [lowX, lowY, highX, highY] = [
    ...[0, 1].map((axis) => Math.min(...line.map((point) => point[axis])) - FOREST_END_M),
    ...[0, 1].map((axis) => Math.max(...line.map((point) => point[axis])) + FOREST_END_M),
  ];
  const trees = [];
  for (let row = lowY; row < highY; row += SPACING_M) {
    for (let column = lowX; column < highX; column += SPACING_M) {
      const x = column + random() * SPACING_M;
      const y = row + random() * SPACING_M;
      const [chance, size, shade] = [random(), random(), random()];
      let room = Infinity; // Distance to the nearest barrier.
      for (let i = 0; i < line.length; i++) {
        const dx = line[i][0] - x;
        const dy = line[i][1] - y;
        const distance = Math.sqrt(dx * dx + dy * dy) - verges[i]; // Much faster than Math.hypot here.
        if (distance < room) room = distance;
      }
      if (room < MARGIN_M || room > FOREST_END_M) continue;
      const inside = isInside(line, x, y);
      const forest = inside ? 0 : Math.min(1, Math.max(0, (room - FOREST_FROM_M) / (FOREST_FULL_M - FOREST_FROM_M)));
      const open = clump(x, y) > 1 - CLUMP_COVER ? 0.6 : 0.015;
      if (chance > Math.max(open, 0.85 * forest)) continue;
      if (taken.some((spot) => Math.hypot(spot.x - x, spot.y - y) < spot.radius)) continue;
      const height = inside ? 3 + 3.5 * size : 6 + 5 * size + 5 * forest;
      trees.push({ x, y, ground: land(x, y), height, width: 1.8 + 0.3 * height, shade, near: room < FOREST_FULL_M });
    }
  }
  return clearSightlines(trees, road);
}
