/* Shared Three.js scenery, car model and stage used by every SYNAPSE viewer. */

import * as THREE from 'three';
import { buildClouds, shadeWithClouds } from './clouds.js';
import { Road } from './road.js';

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
function buildBarrierWall(poly, base, height, baseColor = 0xf1f5f9) {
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

  const mat = new THREE.MeshStandardMaterial({
    color: baseColor,
    roughness: 0.35,
    metalness: 0.15,
    side: THREE.DoubleSide,
  });

  const wallMesh = new THREE.Mesh(geometry, mat);
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;
  group.add(wallMesh);

  // Top blue safety rail
  const railMat = new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.3, metalness: 0.4 });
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
  const smooth = { s: between(track.s, track.L), curvature: between(track.curvature, track.curvature[0]) };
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

/** Return the point a given distance outside a barrier, and the direction away from the road there. */
function beside(track, index, side, distance) {
  const [x, y] = track[side][index];
  const [roadX, roadY] = track.centerline[index];
  const width = Math.hypot(x - roadX, y - roadY);
  const away = [(x - roadX) / width, (y - roadY) / width];
  return { x: x + away[0] * distance, y: y + away[1] * distance, away, width };
}

/**
 * Stand an object of the given radius beside the road, its back to the open land,
 * on the side with more room. Return null where neither side has enough.
 */
function placeBeside(track, index, gap, radius, land) {
  const [spot] = ['barrier_left', 'barrier_right'].map((side) => {
    const place = beside(track, index, side, gap + radius);
    const nearest = Math.min(...track.centerline.map(([x, y]) => Math.hypot(x - place.x, y - place.y)));
    return { ...place, room: nearest - place.width - radius };
  }).sort((a, b) => b.room - a.room);
  if (spot.room < 0) return null;
  const object = new THREE.Group();
  object.position.set(spot.x, land(spot.x, spot.y), -spot.y);
  object.rotation.y = Math.atan2(spot.away[0], -spot.away[1]);
  return object;
}

/** Build floodlight poles spread evenly around the lap. */
function buildStadiumLights(track, land) {
  const group = new THREE.Group();
  const count = 8;
  const poleHeight = 22;
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8, roughness: 0.2 });
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xfffbeb });

  for (let i = 0; i < count; i++) {
    const light = placeBeside(track, Math.floor((i * track.centerline.length) / count), 15, 3, land);
    if (light === null) continue;

    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.6, poleHeight, 8), poleMat);
    pole.position.y = poleHeight / 2;
    pole.castShadow = true;
    const head = new THREE.Mesh(new THREE.BoxGeometry(4.2, 1.4, 2.0), poleMat);
    head.position.y = poleHeight;
    const bulb = new THREE.Mesh(new THREE.BoxGeometry(3.6, 1.0, 0.4), lampMat);
    bulb.position.set(0, poleHeight, -1.0);
    light.add(pole, head, bulb);
    group.add(light);
  }
  return group;
}

/** Build spectator stands facing the road after the start. */
function buildGrandstands(track, land) {
  const group = new THREE.Group();
  const standMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5, metalness: 0.3 });
  const roofMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.3, metalness: 0.5 });
  const seatMats = [0xe10600, 0x2563eb].map((color) => new THREE.MeshStandardMaterial({ color }));
  const footing = 3; // Reaches into the ground, so that no side floats on a slope.

  for (const distance of [20, 80, 140]) {
    const index = track.s.findIndex((s) => s >= distance);
    if (index < 0) break;
    const stand = placeBeside(track, index, 4, 9, land);
    if (stand === null) continue;

    const tier = new THREE.Mesh(new THREE.BoxGeometry(14, 4.5 + footing, 7), standMat);
    tier.position.y = (4.5 - footing) / 2;
    tier.receiveShadow = true;
    const roof = new THREE.Mesh(new THREE.BoxGeometry(15, 0.4, 9), roofMat);
    roof.position.y = 5.5;
    for (const part of [tier, roof]) part.castShadow = true;
    stand.add(tier, roof);
    for (let row = 0; row < 3; row++) {
      const seats = new THREE.Mesh(new THREE.BoxGeometry(13.5, 0.3, 1.2), seatMats[row % 2]);
      seats.position.set(0, 1.5 + row * 0.9, -1.5 + row * 1.5);
      stand.add(seats);
    }
    group.add(stand);
  }
  return group;
}

const GROUND_CELL_M = 8;
const VIEW_RANGE_M = 2000;

/**
 * Return the height of the land at any point: hills that blend the heights of the
 * roads around it, kept just under any road close enough to share a ground cell.
 */
function landAround(track, road) {
  const verge = Math.max(...['barrier_left', 'barrier_right'].flatMap((name) => (
    track[name].map(([x, y], i) => Math.hypot(x - track.centerline[i][0], y - track.centerline[i][1]))
  )));
  const near = (verge + Math.SQRT2 * GROUND_CELL_M) ** 2;
  const xs = Float64Array.from(road.points, ([x]) => x);
  const ys = Float64Array.from(road.points, ([, y]) => y);
  const heights = Float64Array.from(road.height);
  return (x, y) => {
    let total = 0;
    let weights = 0;
    let lowest = Infinity;
    for (let i = 0; i < heights.length; i++) {
      const dx = xs[i] - x;
      const dy = ys[i] - y;
      const distance = dx * dx + dy * dy;
      const weight = 1 / ((distance + 1) * (distance + 1));
      total += weight * heights[i];
      weights += weight;
      if (distance < near && heights[i] < lowest) lowest = heights[i];
    }
    return Math.min(total / weights, lowest - 0.3);
  };
}

/** Build the grass: an even grid around the circuit whose outer cells grow towards the horizon. */
function buildGround(track, land) {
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
  const ground = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x3d8b37, roughness: 0.9, metalness: 0.05 }));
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
export function buildTrackScene(trackData) {
  const road = new Road(trackData);
  const track = smoothTrack(trackData, road.height);
  const group = new THREE.Group();

  const land = landAround(trackData, road);
  group.add(buildGround(trackData, land));

  // 1. Asphalt Road Surface (Realistic grey racing tarmac)
  const roadMat = new THREE.MeshStandardMaterial({
    color: 0x363b46,
    roughness: 0.72,
    metalness: 0.12,
    side: THREE.DoubleSide,
  });
  group.add(buildRibbonMesh(track.left_boundary, track.right_boundary, roadMat, 0.015));

  // 2. Runoff Areas:
  // Sandy Golden Gravel Traps & F1 Royal Blue Runoff
  const gravelMat = new THREE.MeshStandardMaterial({
    color: 0xd9b372,
    roughness: 0.95,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const blueRunoffMat = new THREE.MeshStandardMaterial({
    color: 0x1e3a8a,
    roughness: 0.75,
    metalness: 0.1,
    side: THREE.DoubleSide,
  });

  // Assign gravel to outer runoff, blue strip to inner runoff
  group.add(buildRibbonMesh(track.barrier_left, track.left_boundary, blueRunoffMat, 0.008));
  group.add(buildRibbonMesh(track.right_boundary, track.barrier_right, gravelMat, 0.008));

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
  const base = Math.min(...road.height) - 1;
  group.add(buildBarrierWall(track.barrier_left, base, barrierHeight, 0xf8fafc));
  group.add(buildBarrierWall(track.barrier_right, base, barrierHeight, 0xf8fafc));

  // 6. Vibrant Apex Curbs (Red & White)
  group.add(buildCurbs(track));

  // 7. Start / Finish Gantry (100% outside barriers)
  const start = buildStartFinishStructure(track);
  standOnSlope(start, road.at(...trackData.centerline[0]));
  group.add(start);

  // 8. Stadium Perimeter Lights (100% on the outer perimeter)
  group.add(buildStadiumLights(track, land));

  // 9. Spectator Grandstands
  group.add(buildGrandstands(track, land));

  return shadeWithClouds(group);
}

// ============================================================
// PHASE 3: High-Detail F1 Vehicle Models & Overlap Wireframe
// ============================================================

/** Build an F1 car model with clearcoat livery, Pirelli tires, and holographic overlap wireframe. */
export function buildF1CarModel(liveryColor, accentColor, carNumber = '1') {
  const carGroup = new THREE.Group();
  const L = 4.8;
  const W = 2.0;

  const chassisGroup = new THREE.Group();
  carGroup.add(chassisGroup);

  const bodyMaterials = [];
  const edgeMaterials = [];
  const wireMaterials = [];

  // Low metalness: the scene has no environment map for metal to reflect.
  function makeBodyMat(color, roughness = 0.35, metalness = 0.15) {
    const m = new THREE.MeshPhysicalMaterial({
      color,
      roughness,
      metalness,
      clearcoat: 0.9,
      clearcoatRoughness: 0.1,
      transparent: true,
      opacity: 1.0,
    });
    bodyMaterials.push(m);
    return m;
  }

  const liveryMat = makeBodyMat(liveryColor);
  const carbonMat = makeBodyMat(0x0f172a);
  const accentMat = makeBodyMat(accentColor);
  const haloMat = makeBodyMat(0x1e293b);
  const visorMat = makeBodyMat(0x05070a, 0.05);

  const tireMat = new THREE.MeshStandardMaterial({ color: 0x171717, roughness: 0.85, metalness: 0.05 });
  const sidewallMat = new THREE.MeshBasicMaterial({ color: 0xfacc15 }); // Pirelli Yellow Soft stripe
  const rimMat = new THREE.MeshStandardMaterial({ color: liveryColor, roughness: 0.35, metalness: 0.15 });

  function addChassisComponent(geo, mat, pos, rot = null) {
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.copy(pos);
    if (rot) mesh.rotation.copy(rot);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    chassisGroup.add(mesh);

    // Glowing Edge Outlines for Overlap
    const edgeGeo = new THREE.EdgesGeometry(geo);
    const edgeMat = new THREE.LineBasicMaterial({
      color: liveryColor,
      transparent: true,
      opacity: 0.0,
      linewidth: 2,
    });
    edgeMaterials.push(edgeMat);
    const edgeLine = new THREE.LineSegments(edgeGeo, edgeMat);
    edgeLine.position.copy(pos);
    if (rot) edgeLine.rotation.copy(rot);
    chassisGroup.add(edgeLine);

    // Wireframe Matrix for X-Ray Mode
    const wireMat = new THREE.MeshBasicMaterial({
      color: liveryColor,
      wireframe: true,
      transparent: true,
      opacity: 0.0,
    });
    wireMaterials.push(wireMat);
    const wireMesh = new THREE.Mesh(geo, wireMat);
    wireMesh.position.copy(pos);
    if (rot) wireMesh.rotation.copy(rot);
    chassisGroup.add(wireMesh);

    return mesh;
  }

  // 1. Aerodynamic Nose Cone (Tapers forward to +Z)
  const noseShape = new THREE.Shape();
  noseShape.moveTo(-0.28, 0);
  noseShape.lineTo(0.28, 0);
  noseShape.lineTo(0.12, L * 0.44);
  noseShape.lineTo(-0.12, L * 0.44);
  noseShape.closePath();
  const noseExtrude = { depth: 0.32, bevelEnabled: true, bevelThickness: 0.04, bevelSize: 0.04 };
  const noseGeo = new THREE.ExtrudeGeometry(noseShape, noseExtrude);
  noseGeo.rotateX(-Math.PI / 2);
  addChassisComponent(noseGeo, liveryMat, new THREE.Vector3(0, 0.16, 0));

  // Nose tip camera / carbon nose cone
  const noseTip = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.15, 0.3), carbonMat);
  noseTip.position.set(0, 0.22, L * 0.44 + 0.1);
  chassisGroup.add(noseTip);

  // 2. Cockpit Tub & Monocoque
  const tubGeo = new THREE.BoxGeometry(0.78, 0.48, L * 0.44);
  addChassisComponent(tubGeo, carbonMat, new THREE.Vector3(0, 0.36, -L * 0.02));

  // 3. Sculpted Sidepods with dark intake vents
  const sidepodGeo = new THREE.BoxGeometry(0.42, 0.42, L * 0.42);
  addChassisComponent(sidepodGeo, liveryMat, new THREE.Vector3(-0.55, 0.34, -L * 0.06));
  addChassisComponent(sidepodGeo, liveryMat, new THREE.Vector3(0.55, 0.34, -L * 0.06));

  const intakeGeo = new THREE.PlaneGeometry(0.36, 0.34);
  const intakeMat = new THREE.MeshBasicMaterial({ color: 0x090d16 });
  const leftIntake = new THREE.Mesh(intakeGeo, intakeMat);
  leftIntake.position.set(-0.55, 0.34, -L * 0.06 + L * 0.21 + 0.01);
  chassisGroup.add(leftIntake);

  const rightIntake = new THREE.Mesh(intakeGeo, intakeMat);
  rightIntake.position.set(0.55, 0.34, -L * 0.06 + L * 0.21 + 0.01);
  chassisGroup.add(rightIntake);

  // 4. Engine Airbox & Shark Fin
  const airbox = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.35, 0.6), carbonMat);
  airbox.position.set(0, 0.72, -0.2);
  chassisGroup.add(airbox);

  const finShape = new THREE.Shape();
  finShape.moveTo(0, 0);
  finShape.lineTo(0, L * 0.34);
  finShape.lineTo(0.38, 0);
  finShape.closePath();
  const finGeo = new THREE.ExtrudeGeometry(finShape, { depth: 0.04, bevelEnabled: false });
  finGeo.rotateY(Math.PI / 2);
  addChassisComponent(finGeo, accentMat, new THREE.Vector3(0.02, 0.58, -L * 0.4));

  // 5. Cockpit Halo & Driver Helmet
  const haloGeo = new THREE.TorusGeometry(0.25, 0.04, 8, 16, Math.PI);
  const haloEuler = new THREE.Euler(Math.PI / 2, 0, 0);
  addChassisComponent(haloGeo, haloMat, new THREE.Vector3(0, 0.65, 0.15), haloEuler);

  const helmetGeo = new THREE.SphereGeometry(0.15, 16, 16);
  addChassisComponent(helmetGeo, accentMat, new THREE.Vector3(0, 0.56, 0.1));

  const visorGeo = new THREE.BoxGeometry(0.2, 0.07, 0.1);
  addChassisComponent(visorGeo, visorMat, new THREE.Vector3(0, 0.56, 0.2));

  // 6. Front Wing Assembly (Multi-tier with endplates at +Z)
  const fwMainGeo = new THREE.BoxGeometry(W * 0.94, 0.07, 0.42);
  addChassisComponent(fwMainGeo, carbonMat, new THREE.Vector3(0, 0.12, L * 0.46));

  const fwFlapGeo = new THREE.BoxGeometry(W * 0.9, 0.05, 0.22);
  addChassisComponent(fwFlapGeo, accentMat, new THREE.Vector3(0, 0.17, L * 0.44));

  for (const side of [-1, 1]) {
    const epGeo = new THREE.BoxGeometry(0.04, 0.26, 0.48);
    addChassisComponent(epGeo, liveryMat, new THREE.Vector3(side * (W * 0.47), 0.2, L * 0.46));
  }

  // 7. Rear Wing Assembly (DRS Flap and vertical endplates at -Z)
  const rwMainGeo = new THREE.BoxGeometry(W * 0.74, 0.06, 0.34);
  addChassisComponent(rwMainGeo, carbonMat, new THREE.Vector3(0, 0.78, -L * 0.44));

  const rwFlapGeo = new THREE.BoxGeometry(W * 0.72, 0.05, 0.2);
  addChassisComponent(rwFlapGeo, liveryMat, new THREE.Vector3(0, 0.85, -L * 0.46));

  for (const side of [-1, 1]) {
    const rwEpGeo = new THREE.BoxGeometry(0.04, 0.48, 0.44);
    addChassisComponent(rwEpGeo, carbonMat, new THREE.Vector3(side * (W * 0.37), 0.7, -L * 0.44));
  }

  // 8. Pulsing Red Rain Safety LED
  const ledGeo = new THREE.BoxGeometry(0.14, 0.12, 0.05);
  const ledMat = new THREE.MeshBasicMaterial({ color: 0xff0033 });
  const rainLed = new THREE.Mesh(ledGeo, ledMat);
  rainLed.position.set(0, 0.4, -L * 0.48);
  chassisGroup.add(rainLed);

  // 9. Wheels & Suspension with Pirelli Sidewall Stripe
  const wheelRadius = 0.34;
  const wheelWidth = 0.3;
  const wheelGeo = new THREE.CylinderGeometry(wheelRadius, wheelRadius, wheelWidth, 24);
  wheelGeo.rotateZ(Math.PI / 2);

  const sidewallGeo = new THREE.RingGeometry(wheelRadius * 0.65, wheelRadius * 0.82, 24);
  const rimGeo = new THREE.CylinderGeometry(wheelRadius * 0.55, wheelRadius * 0.55, wheelWidth * 1.02, 16);
  rimGeo.rotateZ(Math.PI / 2);

  const wheelPositions = [
    { x: -W * 0.48, z: L * 0.32, isFront: true },
    { x: W * 0.48, z: L * 0.32, isFront: true },
    { x: -W * 0.48, z: -L * 0.32, isFront: false },
    { x: W * 0.48, z: -L * 0.32, isFront: false },
  ];

  carGroup.userData.wheels = [];
  carGroup.userData.frontWheels = [];
  carGroup.userData.chassis = chassisGroup;
  carGroup.userData.rainLed = rainLed;
  carGroup.userData.bodyMaterials = bodyMaterials;
  carGroup.userData.edgeMaterials = edgeMaterials;
  carGroup.userData.wireMaterials = wireMaterials;

  const wheelsParent = new THREE.Group();
  carGroup.add(wheelsParent);

  for (const wp of wheelPositions) {
    const wheelAnchor = new THREE.Group();
    wheelAnchor.position.set(wp.x, wheelRadius, wp.z);

    const wheelMesh = new THREE.Mesh(wheelGeo, tireMat);
    wheelMesh.castShadow = true;

    // Pirelli yellow/red sidewall rings on outer tire face
    const sideDir = Math.sign(wp.x);
    const sidewall = new THREE.Mesh(sidewallGeo, sidewallMat);
    sidewall.position.set(sideDir * (wheelWidth * 0.51), 0, 0);
    sidewall.rotation.y = sideDir * Math.PI / 2;
    wheelMesh.add(sidewall);

    // Rim
    const rimMesh = new THREE.Mesh(rimGeo, rimMat);
    wheelMesh.add(rimMesh);

    wheelAnchor.add(wheelMesh);
    wheelsParent.add(wheelAnchor);

    carGroup.userData.wheels.push(wheelMesh);
    if (wp.isFront) {
      carGroup.userData.frontWheels.push(wheelAnchor);
    }
  }

  // 10. Soft Elliptical Ground Drop Shadow
  const shadowGeo = new THREE.PlaneGeometry(W * 1.25, L * 1.15);
  const shadowMat = new THREE.MeshBasicMaterial({
    color: 0x000000,
    opacity: 0.35,
    transparent: true,
    depthWrite: false,
  });
  const shadow = new THREE.Mesh(shadowGeo, shadowMat);
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.025;
  carGroup.add(shadow);

  return shadeWithClouds(carGroup);
}

/** Create the daylight scene, camera and WebGL renderer, sized to the window. */
const WHEEL_RADIUS_M = 0.34;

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

export const CAR_COLORS = ['#ffd23f', '#e4572e', '#2e86ab', '#f4f6f8'];
const LANE_M = 1.3;

/** Ghosts share one path, so return the state moved sideways to draw car `index` of `count` beside the others. */
export function inLane(car, index, count) {
  const lane = (index - (count - 1) / 2) * LANE_M;
  return { ...car, x: car.x - Math.sin(car.heading) * lane, y: car.y + Math.cos(car.heading) * lane };
}

/** Place a car model at a simulated position and roll its wheels for the elapsed time. */
export function poseCar(model, { x, y, heading, speed, steer }, seconds, road) {
  placeOnRoad(model, road, x, y, heading);
  for (const wheel of model.userData.frontWheels) wheel.rotation.y = steer * 0.7;
  for (const wheel of model.userData.wheels) wheel.rotation.x += (speed / WHEEL_RADIUS_M) * seconds;
}

/** Free the GPU memory of everything below a node. */
export function disposeScene(root) {
  root.traverse((node) => {
    node.geometry?.dispose();
    for (const material of [node.material ?? []].flat()) {
      material.map?.dispose();
      material.dispose();
    }
  });
}

export function createStage(canvas) {
  const scene = new THREE.Scene();

  // The haze has the colour of the sky and is almost solid at the camera's range, so nothing ends abruptly.
  scene.background = new THREE.Color(0x86c4f0);
  scene.fog = new THREE.FogExp2(0x86c4f0, 2 / VIEW_RANGE_M);

  const camera = new THREE.PerspectiveCamera(54, window.innerWidth / window.innerHeight, 0.4, VIEW_RANGE_M);
  camera.position.set(0, 60, 0);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;

  // High-intensity warm sunlight
  const sunOffset = new THREE.Vector3(140, 220, 100);
  const sun = new THREE.DirectionalLight(0xfff8ee, 3.2);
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

  // Hemisphere Light (Sky blue above, warm green grass bounce below)
  const hemi = new THREE.HemisphereLight(0x7dd3fc, 0x55aa44, 1.4);
  scene.add(hemi);

  // Ambient daylight fill
  const ambient = new THREE.AmbientLight(0xdbeafe, 0.9);
  scene.add(ambient);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });
  const render = () => {
    drift(performance.now() / 1000, camera);
    renderer.render(scene, camera);
  };
  return { scene, camera, renderer, followSun, render };
}
