/* Shared Three.js scenery and stage used by every SYNAPSE viewer. */

import * as THREE from 'three';
import { buildClouds } from './clouds.js';
import { buildFloodlights } from './floodlights.js';
import { buildForest } from './forest.js';
import { landscapeOf } from './landscapes.js';
import { clock, lightSurfaces, nightfall } from './lighting.js';
import { plantTrees } from './planting.js';
import { smoothNoise, randomFrom } from './random.js';
import { Road } from './road.js';
import { distanceTo, indexAt, isInside } from './shapes.js';
import { Sharpness } from './sharpness.js';
import { SURROUNDINGS } from './surroundings.js';
import { buildHarbour, buildPalms, buildPools, buildTowers, buildTown, standingBuildings } from './town.js';
import { beside, buildBanners, buildBrakingSigns, buildGrandstands, buildWallBoards, placeBeside } from './trackside.js';
import { buildTunnels, buildingsOnTop, tunnelPools } from './tunnel.js';
import { buildWind } from './wind.js';

// Each surface by day and in the dark: blues and violets, so that the warm floodlights stand out against them.
const PALETTE = {
  road: [0x363b46, 0x2c2a4a],
  wall: [0xf8fafc, 0x8a7fd0],
};

function surface([day, night], settings) {
  return new THREE.MeshStandardMaterial({ color: day, userData: { night: new THREE.Color(night) }, ...settings });
}

/** Shortest-angle linear interpolation for heading (prevents wrapping jumps). */
export function lerpAngle(a, b, t) {
  let diff = b - a;
  diff = diff - Math.round(diff / (2 * Math.PI)) * 2 * Math.PI;
  return a + diff * t;
}

/** Build a closed ribbon mesh between two rings of [x, y, height] points. */
function buildRibbonMesh(polyA, polyB, material, y_offset = 0) {
  const n = polyA.length;
  const positions = [];
  const indices = [];

  for (let i = 0; i < n; i++) {
    positions.push(polyA[i][0], polyA[i][2] + y_offset, -polyA[i][1]);
    positions.push(polyB[i][0], polyB[i][2] + y_offset, -polyB[i][1]);
  }

  for (let i = 0; i < n; i++) {
    const next = (i + 1) % n;
    const a = i * 2;
    const b = i * 2 + 1;
    const c = next * 2;
    const d = next * 2 + 1;
    indices.push(a, c, b);
    indices.push(b, c, d);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  return mesh;
}

/** Build barrier walls that stand on a base level, so they also hold up a road built above the land. */
function buildBarrierWall(poly, base, height) {
  const group = new THREE.Group();
  const n = poly.length;
  const positions = [];
  const indices = [];

  for (let i = 0; i < n; i++) {
    positions.push(poly[i][0], base, -poly[i][1]);
    positions.push(poly[i][0], poly[i][2] + height, -poly[i][1]);
  }

  for (let i = 0; i < n; i++) {
    const next = (i + 1) % n;
    const bl = i * 2;
    const tl = i * 2 + 1;
    const br = next * 2;
    const tr = next * 2 + 1;
    indices.push(bl, br, tl);
    indices.push(tl, br, tr);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const mat = surface(PALETTE.wall, {
    roughness: 0.35,
    metalness: 0.15,
    side: THREE.DoubleSide,
  });

  const wallMesh = new THREE.Mesh(geometry, mat);
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;
  group.add(wallMesh);

  // Top blue safety rail
  const railPoints = poly.map(p => new THREE.Vector3(p[0], p[2] + height + 0.05, -p[1]));
  railPoints.push(railPoints[0].clone());
  const railGeo = new THREE.BufferGeometry().setFromPoints(railPoints);
  const railLine = new THREE.Line(railGeo, new THREE.LineBasicMaterial({ color: 0x0284c7, linewidth: 3 }));
  group.add(railLine);

  return group;
}

/** Build sharp white track edge lines. */
function buildEdgeLine(poly, color = 0xffffff, opacity = 0.95) {
  const points = poly.map(p => new THREE.Vector3(p[0], p[2] + 0.035, -p[1]));
  points.push(points[0].clone());
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const material = new THREE.LineBasicMaterial({
    color: color,
    opacity: opacity,
    transparent: true,
  });
  return new THREE.Line(geometry, material);
}

/** Add points along a smooth curve through a closed ring, so that bends look round up close. */
function smoothRing(ring, steps) {
  const n = ring.length;
  return ring.flatMap((p1, i) => {
    const p0 = ring[(i + n - 1) % n];
    const p2 = ring[(i + 1) % n];
    const p3 = ring[(i + 2) % n];
    return Array.from({ length: steps }, (_, k) => {
      const t = k / steps;
      return p1.map((v, axis) => THREE.MathUtils.lerp(v, p2[axis], t)
        + 0.5 * t * (1 - t) * ((1 - t) * (2 * v - p0[axis] - p2[axis]) + t * (2 * p2[axis] - v - p3[axis])));
    });
  });
}

/** Return the parts of the track that are drawn, as smooth rings of [x, y, height] points. */
function smoothTrack(track, height, steps = 4) {
  const between = (values, end) => values.flatMap((v, i) => (
    Array.from({ length: steps }, (_, k) => THREE.MathUtils.lerp(v, values[i + 1] ?? end, k / steps))
  ));
  const smooth = { L: track.L, s: between(track.s, track.L), curvature: between(track.curvature, track.curvature[0]) };
  for (const name of ['centerline', 'left_boundary', 'right_boundary', 'barrier_left', 'barrier_right']) {
    smooth[name] = smoothRing(track[name].map(([x, y], i) => [x, y, height[i]]), steps);
  }
  return smooth;
}

/** Build red and white curbs along the inside of the corners. */
function buildCurbs(track) {
  const CURB_WIDTH = 0.85;
  const CURB_THRESHOLD = 0.012;
  const STRIPE_LENGTH = 3;
  const colors = [new THREE.Color(0xe10600), new THREE.Color(0xffffff)];
  const positions = [];
  const vertexColors = [];

  track.curvature.forEach((curvature, i) => {
    if (Math.abs(curvature) < CURB_THRESHOLD) return;
    const boundary = curvature > 0 ? track.left_boundary : track.right_boundary;
    const next = (i + 1) % boundary.length;
    // Each curb quad runs along the road edge and reaches onto the road.
    const inward = (index) => {
      const [x, y, z] = boundary[index];
      const [cx, cy] = track.centerline[index];
      const scale = CURB_WIDTH / Math.hypot(cx - x, cy - y);
      return [x + (cx - x) * scale, y + (cy - y) * scale, z];
    };
    const [a, b, c, d] = [boundary[i], boundary[next], inward(next), inward(i)];
    const color = colors[Math.floor(track.s[i] / STRIPE_LENGTH) % 2];
    // Wind both sides the same way round, so that the curbs face up to the light.
    for (const [x, y, z] of curvature > 0 ? [c, b, a, d, c, a] : [a, b, c, a, c, d]) {
      positions.push(x, z + 0.03, -y);
      vertexColors.push(color.r, color.g, color.b);
    }
  });

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(vertexColors, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(positions.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.4, metalness: 0.1, side: THREE.DoubleSide,
  }));
  mesh.receiveShadow = true;
  return mesh;
}

/** Build start / finish checkered grid line and high overhead gantry (100% outside barriers). */
function buildStartFinishStructure(track) {
  const group = new THREE.Group();
  const idx = 0;
  const left = track.left_boundary[idx];
  const right = track.right_boundary[idx];

  const dx = right[0] - left[0];
  const dy = right[1] - left[1];
  const roadWidth = Math.hypot(dx, dy);
  const segments = 12;
  const lineWidth = 2.0;

  const next = 1;
  const tdx = track.centerline[next][0] - track.centerline[idx][0];
  const tdy = track.centerline[next][1] - track.centerline[idx][1];
  const tLen = Math.hypot(tdx, tdy) || 1;
  const fwdX = tdx / tLen;
  const fwdY = tdy / tLen;

  // 1. Checkered Finish Line on Asphalt
  for (let s = 0; s < segments; s++) {
    const t0 = s / segments;
    const t1 = (s + 1) / segments;
    const isWhite = s % 2 === 0;

    const lx0 = left[0] + dx * t0;
    const ly0 = left[1] + dy * t0;
    const lx1 = left[0] + dx * t1;
    const ly1 = left[1] + dy * t1;

    const positions = [
      lx0 - fwdX * lineWidth / 2, 0.035, -(ly0 - fwdY * lineWidth / 2),
      lx1 - fwdX * lineWidth / 2, 0.035, -(ly1 - fwdY * lineWidth / 2),
      lx1 + fwdX * lineWidth / 2, 0.035, -(ly1 + fwdY * lineWidth / 2),
      lx0 + fwdX * lineWidth / 2, 0.035, -(ly0 + fwdY * lineWidth / 2),
    ];

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    geo.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      color: isWhite ? 0xffffff : 0x222630,
      roughness: 0.4,
      metalness: 0.1,
    });
    group.add(new THREE.Mesh(geo, mat));
  }

  // 2. F1 Grid Slot Boxes on the Road (Slot 1 and Slot 2)
  const slotMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const yellowSlotMat = new THREE.MeshBasicMaterial({ color: 0xfacc15 });

  for (const [slotNum, sideOffset] of [[1, -1.35], [2, 1.35]]) {
    const slotX = track.centerline[idx][0] - (slotNum === 2 ? fwdX * 8 : 0);
    const slotY = track.centerline[idx][1] - (slotNum === 2 ? fwdY * 8 : 0);
    const perpX = -fwdY * sideOffset;
    const perpY = fwdX * sideOffset;

    // Painted slot outline box
    const boxGeo = new THREE.PlaneGeometry(2.4, 4.6);
    const boxMesh = new THREE.Mesh(
      boxGeo,
      new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true })
    );
    boxMesh.rotation.x = -Math.PI / 2;
    boxMesh.rotation.z = Math.atan2(fwdX, fwdY);
    boxMesh.position.set(slotX + perpX, 0.032, -(slotY + perpY));
    group.add(boxMesh);
  }

  // 3. Overhead Gantry Structure
  const [pillarLeftPos, pillarRightPos] = ['barrier_left', 'barrier_right'].map((side) => {
    const { x, y } = beside(track, idx, side, 3.5);
    return new THREE.Vector3(x, 0, -y);
  });

  const gantryHeight = 9.5; // High clearance over the entire circuit
  const pillarMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.8, roughness: 0.3 });
  const trussMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.4 });

  // Left Gantry Tower
  const towerLeft = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.7, gantryHeight, 8), pillarMat);
  towerLeft.position.set(pillarLeftPos.x, gantryHeight / 2, pillarLeftPos.z);
  towerLeft.castShadow = true;
  group.add(towerLeft);

  // Right Gantry Tower
  const towerRight = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.7, gantryHeight, 8), pillarMat);
  towerRight.position.set(pillarRightPos.x, gantryHeight / 2, pillarRightPos.z);
  towerRight.castShadow = true;
  group.add(towerRight);

  // Overhead Crossbeam High in the Air
  const span = pillarLeftPos.distanceTo(pillarRightPos);
  const midPos = pillarLeftPos.clone().add(pillarRightPos).multiplyScalar(0.5);
  midPos.y = gantryHeight - 0.5;

  const crossBeam = new THREE.Mesh(new THREE.BoxGeometry(span, 1.2, 1.8), trussMat);
  crossBeam.position.copy(midPos);
  const bridgeAngle = Math.atan2(pillarRightPos.z - pillarLeftPos.z, pillarRightPos.x - pillarLeftPos.x);
  crossBeam.rotation.y = -bridgeAngle;
  crossBeam.castShadow = true;
  group.add(crossBeam);

  // 5 Red Starting Lights Mounted on Crossbeam High Above
  const lightGeo = new THREE.SphereGeometry(0.28, 16, 16);
  const lightMat = new THREE.MeshBasicMaterial({ color: 0xff0022 });
  const lightHousingMat = new THREE.MeshStandardMaterial({ color: 0x0f172a });

  const housing = new THREE.Mesh(new THREE.BoxGeometry(6.5, 0.9, 0.6), lightHousingMat);
  housing.position.set(midPos.x, midPos.y - 0.7, midPos.z);
  housing.rotation.y = -bridgeAngle;
  group.add(housing);

  for (let l = -2; l <= 2; l++) {
    const light = new THREE.Mesh(lightGeo, lightMat);
    light.position.set(midPos.x + Math.cos(-bridgeAngle) * l * 1.2, midPos.y - 0.7, midPos.z - Math.sin(-bridgeAngle) * l * 1.2);
    group.add(light);
  }

  return group;
}

const FLOODLIGHT_SPACING_M = 95;
const CLEARING_M = 14; // Around anything built, free of trees.
const PALM_SPACING_M = 24;
const SEA_BELOW_ROAD_M = 2.5; // Under the lowest point of the road.
const HILL_WEIGHT = 30; // A hill's height counts as much as this many road points, which lie that much closer together.

/** Return places for floodlights evenly around the lap, each aimed at the road beside it. */
function floodlightPlaces(track, land) {
  const count = Math.round(track.L / FLOODLIGHT_SPACING_M);
  const places = Array.from({ length: count }, (_, i) => {
    const index = Math.floor((i * track.centerline.length) / count);
    const [x, y] = track.centerline[index];
    return { foot: placeBeside(track, index, 5, 3, land), target: new THREE.Vector3(x, track.height[index], -y) };
  });
  return places.filter(({ foot }) => foot);
}

const POOL_REACH_M = 120; // Longer than any pool.
const GROUND_CELL_M = 8;
const DUNE_SEED = 5;
const DUNE_M = 45;
const DUNES_FROM_M = 45; // From the middle of the road. Dunes rise gently from there, so that the road ahead stays in view.
const DUNE_SLOPE = 0.08;
const VIEW_RANGE_M = 2000;

/** Return places for palms along both walls, clear of the buildings and of everything in `taken`. */
function palmPlaces(track, reach, land, buildings, taken) {
  const count = Math.round(track.L / PALM_SPACING_M);
  return Array.from({ length: count }, (_, i) => {
    const distance = i * PALM_SPACING_M;
    if (Math.min(distance, track.L - distance) > reach) return null;
    const index = indexAt(track, distance);
    const place = placeBeside(track, index, 1, 0.6, land, [i % 2 ? 'barrier_left' : 'barrier_right']);
    return place && { x: place.position.x, y: -place.position.z, ground: place.position.y, height: 7 + (i % 5) * 0.6, turn: i };
  }).filter((palm) => palm
    && taken.every(({ x, y, radius }) => Math.hypot(x - palm.x, y - palm.y) > radius)
    && buildings.every(({ ring }) => distanceTo(ring, palm.x, palm.y) > 1));
}

/**
 * Return the height of the land at any point: hills that blend the heights of the roads and
 * of the known `hills` around it, kept just under any road close enough to share a ground cell.
 * Land lies above the sea's level, and the sea bed below it.
 */
function landAround(track, road, { hills = [], sea }, seaLevel, dunes) {
  const dune = smoothNoise(randomFrom(DUNE_SEED), DUNE_M);
  const near = Float64Array.from(track.centerline, ([x, y], i) => {
    const verge = Math.max(...[track.barrier_left, track.barrier_right].map((wall) => Math.hypot(wall[i][0] - x, wall[i][1] - y)));
    return (verge + Math.SQRT2 * GROUND_CELL_M) ** 2;
  });
  const xs = Float64Array.from(road.points, ([x]) => x);
  const ys = Float64Array.from(road.points, ([, y]) => y);
  const heights = Float64Array.from(road.height);
  return (x, y) => {
    let total = 0;
    let weights = 0;
    let lowest = Infinity;
    let room = Infinity;
    for (let i = 0; i < heights.length; i++) {
      const dx = xs[i] - x;
      const dy = ys[i] - y;
      const distance = dx * dx + dy * dy;
      if (distance < room) room = distance;
      const weight = 1 / ((distance + 1) * (distance + 1));
      total += weight * heights[i];
      weights += weight;
      if (distance < near[i] && heights[i] < lowest) lowest = heights[i];
    }
    for (const [hillX, hillY, height] of hills) {
      const distance = (hillX - x) ** 2 + (hillY - y) ** 2;
      const weight = HILL_WEIGHT / ((distance + 1) * (distance + 1));
      total += weight * height;
      weights += weight;
    }
    const rise = Math.min(dunes, Math.max(0, DUNE_SLOPE * (Math.sqrt(room) - DUNES_FROM_M)));
    const level = Math.min(total / weights, lowest - 0.3) + rise * dune(x, y);
    if (!sea) return level;
    return isInside(sea, x, y) ? Math.min(level, seaLevel - 3) : Math.max(level, seaLevel + 1);
  };
}

/** Build the land: an even grid around the circuit whose outer cells grow towards the horizon. */
function buildGround(track, land, material) {
  const lines = (axis) => {
    const values = track.centerline.map((point) => point[axis]);
    const [low, high] = [Math.min(...values) - 60, Math.max(...values) + 60];
    const inner = Array.from({ length: Math.ceil((high - low) / GROUND_CELL_M) + 1 }, (_, i) => low + i * GROUND_CELL_M);
    const outer = [];
    for (let step = 2 * GROUND_CELL_M, reach = step; reach < 2 * VIEW_RANGE_M; step *= 2, reach += step) outer.push(reach);
    return [...outer.map((reach) => low - reach).reverse(), ...inner, ...outer.map((reach) => inner.at(-1) + reach)];
  };
  const xs = lines(0);
  const ys = lines(1);
  const positions = ys.flatMap((y) => xs.flatMap((x) => [x, land(x, y), -y]));
  const indices = [];
  for (let row = 0; row + 1 < ys.length; row++) {
    for (let column = 0; column + 1 < xs.length; column++) {
      const a = row * xs.length + column;
      const c = a + xs.length;
      indices.push(a, a + 1, c + 1, a, c + 1, c);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const ground = new THREE.Mesh(geometry, material);
  ground.receiveShadow = true;
  return ground;
}

/** Shift a group that was built on flat ground onto the sloping road, keeping its posts upright. */
function standOnSlope(group, { x, y, height, slope: [climbX, climbY] }) {
  group.matrixAutoUpdate = false;
  group.matrix.set(
    1, 0, 0, 0,
    climbX, 1, -climbY, height - climbX * x - climbY * y,
    0, 0, 1, 0,
    0, 0, 0, 1,
  );
}

/** Build the complete, sunlit 3D track environment. */
/** Return the land with a flat spot dug for each pool, which lies just above it. */
function digPools(land, pools) {
  const margin = Math.SQRT2 * GROUND_CELL_M;
  return (x, y) => {
    const level = land(x, y);
    return pools.reduce((lowest, pool) => (
      Math.hypot(pool.ring[0][0] - x, pool.ring[0][1] - y) < POOL_REACH_M && distanceTo(pool.ring, x, y) < margin
        ? Math.min(lowest, pool.level - 0.3) : lowest), level);
  };
}

export function buildTrackScene(geometry) {
  const id = geometry.meta?.id;
  const around = SURROUNDINGS[id] ?? {};
  const landscape = landscapeOf(id);
  const tunnels = around.tunnels ?? [];
  const trackData = { ...geometry, tunnels };
  const road = new Road(trackData);
  const track = { ...smoothTrack(trackData, road.height), tunnels };
  const group = new THREE.Group();

  const seaLevel = Math.min(...road.height) - SEA_BELOW_ROAD_M;
  const hills = landAround(trackData, road, around, seaLevel, landscape.dunes);
  const pools = (around.pools ?? []).map((ring) => ({ ring, level: Math.min(...ring.map(([x, y]) => hills(x, y))) + 0.3 }));
  const land = digPools(hills, pools);
  group.add(buildGround(trackData, land, surface(landscape.ground, { roughness: 0.9, metalness: 0.05 })));

  // 1. Asphalt Road Surface (Realistic grey racing tarmac)
  const roadMat = surface(PALETTE.road, {
    roughness: 0.72,
    metalness: 0.12,
    side: THREE.DoubleSide,
  });
  group.add(buildRibbonMesh(track.left_boundary, track.right_boundary, roadMat, 0.015));

  // 2. Runoff: mown grass or raked sand between the road and the barriers
  const runoffMat = surface(landscape.runoff, { roughness: 0.95, side: THREE.DoubleSide });
  group.add(buildRibbonMesh(track.barrier_left, track.left_boundary, runoffMat, 0.008));
  group.add(buildRibbonMesh(track.right_boundary, track.barrier_right, runoffMat, 0.008));

  // 3. Crisp Track Boundary Edge Lines
  group.add(buildEdgeLine(track.left_boundary, 0xffffff, 0.95));
  group.add(buildEdgeLine(track.right_boundary, 0xffffff, 0.95));

  // 4. Dashed Centerline
  const centerPoints = track.centerline.map(p => new THREE.Vector3(p[0], p[2] + 0.025, -p[1]));
  centerPoints.push(centerPoints[0].clone());
  const centerGeo = new THREE.BufferGeometry().setFromPoints(centerPoints);
  const centerLine = new THREE.Line(
    centerGeo,
    new THREE.LineDashedMaterial({ color: 0xffffff, opacity: 0.45, transparent: true, dashSize: 3.0, gapSize: 3.5 })
  );
  centerLine.computeLineDistances();
  group.add(centerLine);

  // 5. Clean White/Silver Safety Barrier Walls
  const barrierHeight = 1.35;
  const base = seaLevel - 1;
  group.add(buildBarrierWall(track.barrier_left, base, barrierHeight));
  group.add(buildBarrierWall(track.barrier_right, base, barrierHeight));

  // 6. Vibrant Apex Curbs (Red & White)
  group.add(buildCurbs(track));

  // 7. Start / Finish Gantry (100% outside barriers)
  const start = buildStartFinishStructure(track);
  standOnSlope(start, road.at(...trackData.centerline[0]));
  group.add(start);

  // 8. Stadium Perimeter Lights (100% on the outer perimeter)
  const lights = floodlightPlaces(trackData, land);
  group.add(buildFloodlights(lights, tunnelPools(track, tunnels), NIGHT_LAYER));
  group.add(buildTunnels(track, tunnels));

  // 9. Grandstands, banners, boards and braking signs
  const stands = buildGrandstands(track, land);
  group.userData.stands = stands.middles;
  group.add(stands.group, buildBanners(track, trackData.meta?.display_name ?? 'Synapse'), buildWallBoards(track), buildBrakingSigns(track));

  // 10. The surroundings: buildings, the harbour and trees
  const scenery = new THREE.Group();
  scenery.name = 'scenery';
  const spots = (objects, radius) => objects.map(({ position }) => ({ x: position.x, y: -position.z, radius }));
  const feet = lights.map(({ foot }) => foot);
  const buildings = standingBuildings(around.buildings ?? [], [...spots(feet, 2), ...spots(stands.places, 9)]);
  if (buildings.length) scenery.add(buildTown([...buildings, ...buildingsOnTop(track, tunnels)], land, landscape));
  if (pools.length) group.add(buildPools(pools));
  if (around.towers) scenery.add(buildTowers(around.towers, land));
  if (around.sea) group.add(buildHarbour(around, seaLevel, VIEW_RANGE_M, NIGHT_LAYER));
  if (landscape.palms) {
    scenery.add(buildPalms(palmPlaces(trackData, landscape.palms, land, buildings, [...spots(feet, 3), ...spots(stands.places, 9)])));
  }
  if (id in SURROUNDINGS) {
    const houses = buildings.map(({ ring }) => {
      const [x, y] = [0, 1].map((axis) => ring.reduce((sum, point) => sum + point[axis], 0) / ring.length);
      return { x, y, radius: 3 + Math.max(...ring.map((point) => Math.hypot(point[0] - x, point[1] - y))) };
    });
    const taken = [...spots([...feet, start, ...stands.places], CLEARING_M), ...houses,
      ...(around.towers ?? []).map(([x, y, radius]) => ({ x, y, radius: radius + 3 }))];
    const soil = around.sea ? (x, y) => (isInside(around.sea, x, y) ? null : land(x, y)) : land;
    scenery.add(buildForest(plantTrees(trackData, road, soil, taken, landscape.plants)));
  }
  group.add(scenery);

  return lightSurfaces(group);
}

/** Create the daylight scene, camera and WebGL renderer, sized to the window. */
/** Stand an object on the road at (x, y), facing along the heading and tilted with the slope. */
export function placeOnRoad(object, road, x, y, heading) {
  const { height, slope: [climbX, climbY] } = road.at(x, y);
  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  object.position.set(x, height, -y);
  object.rotation.set(
    -Math.atan(climbX * cos + climbY * sin), heading + Math.PI / 2, Math.atan(climbY * cos - climbX * sin), 'YXZ',
  );
}

/** Free the GPU memory of everything below a node. */
export function disposeScene(root) {
  root.traverse((node) => {
    node.dispose?.(); // Instanced meshes hold their placements themselves.
    node.geometry?.dispose();
    for (const material of [node.material ?? []].flat()) {
      material.map?.dispose();
      material.dispose();
    }
  });
}

// The sun doubles as the moon, so both cast the same shadows.
const SKIES = {
  day: { haze: 0x86c4f0, cloud: 0xffffff, sun: [0xfff8ee, 3.2], bounce: [0x7dd3fc, 1.4], fill: [0xdbeafe, 0.9] },
  night: { haze: 0x1c1745, cloud: 0x4a3f86, sun: [0xb4c0ff, 1.3], bounce: [0x8f9cf5, 1.0], fill: [0xa9b4ff, 0.9] },
};
/** Objects on this layer are drawn only at night. */
export const NIGHT_LAYER = 1;

export function createStage(canvas) {
  const scene = new THREE.Scene();

  // The haze has the colour of the sky and is almost solid at the camera's range, so nothing ends abruptly.
  scene.background = new THREE.Color();
  scene.fog = new THREE.FogExp2(0, 2 / VIEW_RANGE_M);

  const camera = new THREE.PerspectiveCamera(54, window.innerWidth / window.innerHeight, 0.4, VIEW_RANGE_M);
  camera.position.set(0, 60, 0);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setSize(window.innerWidth, window.innerHeight);
  const sharpness = new Sharpness();
  const sharpen = () => renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2) * sharpness.scale);
  sharpen();
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;

  const sunOffset = new THREE.Vector3(140, 220, 100);
  const sun = new THREE.DirectionalLight();
  sun.castShadow = true;
  sun.shadow.mapSize.width = 2048;
  sun.shadow.mapSize.height = 2048;
  sun.shadow.camera.near = 10;
  sun.shadow.camera.far = 500;
  sun.shadow.camera.left = -220;
  sun.shadow.camera.right = 220;
  sun.shadow.camera.top = 220;
  sun.shadow.camera.bottom = -220;
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);
  /** Keep the shadows around a point; moving in steps stops their edges from shimmering. */
  const followSun = ({ x, y, z }) => {
    sun.target.position.set(...[x, y, z].map((value) => Math.round(value / 20) * 20));
    sun.position.copy(sunOffset).add(sun.target.position);
  };
  followSun(scene.position);

  const { clouds, drift } = buildClouds(sunOffset, VIEW_RANGE_M);
  scene.add(clouds);
  const { wind, blow } = buildWind();
  scene.add(wind);

  // The sky's light from above and the grass's from below
  const hemi = new THREE.HemisphereLight(0xffffff, 0x55aa44);
  scene.add(hemi);

  const ambient = new THREE.AmbientLight();
  scene.add(ambient);

  const setNight = (night) => {
    const sky = SKIES[night ? 'night' : 'day'];
    scene.background.set(sky.haze);
    scene.fog.color.set(sky.haze);
    clouds.material.color.set(sky.cloud);
    for (const [light, [color, intensity]] of [[sun, sky.sun], [hemi, sky.bounce], [ambient, sky.fill]]) {
      light.color.set(color);
      light.intensity = intensity;
    }
    nightfall.value = night ? 1 : 0;
    if (night) camera.layers.enable(NIGHT_LAYER);
    else camera.layers.disable(NIGHT_LAYER);
  };
  setNight(false);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });
  const render = () => {
    clock.value = performance.now() / 1000;
    drift(clock.value, camera);
    renderer.render(scene, camera);
  };
  /** Draw every frame, given the seconds since the last one and the time, by the screen's own clock, which is steadier than ours. */
  const animate = (draw) => {
    let last = null;
    renderer.setAnimationLoop((now) => {
      const seconds = (now - (last ?? now)) / 1000;
      last = now;
      if (sharpness.note(seconds)) sharpen();
      draw(seconds, now);
      blow(camera, seconds);
      render();
    });
  };
  return { scene, camera, renderer, followSun, setNight, render, animate };
}
