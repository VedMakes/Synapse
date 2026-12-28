/* Buildings on their real outlines, and a harbour with yachts, from surroundings.js. */

import * as THREE from 'three';
import { copies, mergeBoxes, painted } from './boxes.js';
import { randomFrom } from './random.js';
import { distanceTo } from './shapes.js';

const STOREY_M = 3.2;
const WINDOWS = 8; // Windows and storeys on one repeat of the wall's pattern.
const LIT_SHARE = 0.3;
const FOOTING_M = 2;

const pairs = (values) => Array.from({ length: values.length / 2 }, (_, i) => [values[2 * i], values[2 * i + 1]]);

/** Return the outlines as `{ height, ring }`, without those standing where `{ x, y, radius }` is taken. */
export function standingBuildings(entries, taken) {
  return entries.map(([height, ...ring]) => ({ height, ring: pairs(ring) }))
    .filter(({ ring }) => taken.every(({ x, y, radius }) => distanceTo(ring, x, y) > radius));
}

/** Raise outlines into blocks between two heights each. Return the shapes of all walls and of all roofs. */
function raise(blocks, storey) {
  const walls = { position: [], color: [], uv: [] };
  const roofs = { position: [], color: [] };
  for (const { ring, bottom, top, wall, roof } of blocks) {
    const perimeter = ring.reduce((sum, [x, y], i) => sum + Math.hypot(x - ring[(i + 1) % ring.length][0], y - ring[(i + 1) % ring.length][1]), 0);
    let along = Math.round(perimeter) % WINDOWS; // Starts the pattern of windows somewhere else on every building.
    ring.forEach(([ax, ay], i) => {
      const [bx, by] = ring[(i + 1) % ring.length];
      const length = Math.hypot(bx - ax, by - ay);
      // Whole windows only, so that none is cut at a corner.
      const next = along + Math.max(1, Math.round(length / storey));
      const [u0, u1] = [along / WINDOWS, next / WINDOWS];
      const [v0, v1] = [(bottom - top) / (storey * WINDOWS), 0];
      walls.position.push(ax, bottom, -ay, bx, bottom, -by, bx, top, -by, ax, bottom, -ay, bx, top, -by, ax, top, -ay);
      walls.uv.push(u0, v0, u1, v0, u1, v1, u0, v0, u1, v1, u0, v1);
      for (let k = 0; k < 6; k++) walls.color.push(wall.r, wall.g, wall.b);
      along = next;
    });
    for (const face of THREE.ShapeUtils.triangulateShape(ring.map(([x, y]) => new THREE.Vector2(x, y)), [])) {
      for (const i of face) {
        roofs.position.push(ring[i][0], top, -ring[i][1]);
        roofs.color.push(roof.r, roof.g, roof.b);
      }
    }
  }
  return [walls, roofs].map(({ position, color, uv }) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
    if (uv) geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geometry.computeVertexNormals();
    return geometry;
  });
}

/** Paint a wall's windows: by day dark glass on white, and at night only the lit ones. */
function windowPatterns() {
  const random = randomFrom(4);
  const cell = 32;
  const [day, night] = ['#ffffff', '#000000'].map((color) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = cell * WINDOWS;
    const ink = canvas.getContext('2d');
    ink.fillStyle = color;
    ink.fillRect(0, 0, canvas.width, canvas.height);
    return ink;
  });
  for (let i = 0; i < WINDOWS * WINDOWS; i++) {
    const [x, y] = [(i % WINDOWS) * cell, Math.floor(i / WINDOWS) * cell];
    day.fillStyle = '#5b7286';
    day.fillRect(x + 10, y + 8, 12, 16);
    day.fillStyle = '#d9d3c7'; // A balcony.
    day.fillRect(x + 7, y + 24, 18, 3);
    if (random() > LIT_SHARE) continue;
    night.fillStyle = ['#ffd38a', '#ffb65c', '#ffe9c4'][Math.floor(random() * 3)];
    night.fillRect(x + 10, y + 8, 12, 16);
  }
  return [day, night].map((ink) => {
    const texture = new THREE.CanvasTexture(ink.canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.anisotropy = 4;
    return texture;
  });
}

const cast = (mesh) => Object.assign(mesh, { castShadow: true, receiveShadow: true });

/** Build houses `{ height, ring }` in the landscape's colours, on the land or on a `floor` of their own. */
export function buildTown(buildings, land, landscape) {
  const [plaster, tiles] = [landscape.walls, landscape.roofs].map((colors) => colors.map((color) => new THREE.Color(color)));
  const random = randomFrom(9);
  const pick = (colors) => colors[Math.floor(random() * colors.length)];
  const blocks = buildings.map(({ height, ring, floor }) => {
    const paint = { wall: pick(plaster), roof: pick(tiles) };
    if (floor !== undefined) return { ring, bottom: floor, top: floor + height, ...paint };
    const ground = ring.map(([x, y]) => land(x, y));
    const lowest = Math.min(...ground);
    return { ring, bottom: lowest - FOOTING_M, top: lowest + height, ...paint };
  });
  const [walls, roofs] = raise(blocks, STOREY_M);
  const [map, emissiveMap] = windowPatterns();
  const night = new THREE.Color().setRGB(0.3, 0.27, 0.62);
  const group = new THREE.Group();
  group.add(
    cast(new THREE.Mesh(walls, new THREE.MeshStandardMaterial({
      vertexColors: true, map, emissiveMap, emissive: 0xffffff, emissiveIntensity: 1.3, roughness: 0.9, userData: { night },
    }))),
    cast(new THREE.Mesh(roofs, painted([0.3, 0.27, 0.62]))),
  );
  return group;
}

const TOWER_FLOOR_M = 4;
const TOWER_STONE = 0xf3e7cd;
const TOWER_GLASS = 0x37566b;

/** Build round towers `[x, y, radius, height]`: glass floors between stone rings, under a wide crown. */
export function buildTowers(towers, land) {
  const group = new THREE.Group();
  const stone = new THREE.MeshStandardMaterial({ color: TOWER_STONE, roughness: 0.85, userData: { night: new THREE.Color(0x8d7bb0) } });
  const glass = new THREE.MeshStandardMaterial({ color: TOWER_GLASS, roughness: 0.3, emissive: 0xffc46b, userData: { night: new THREE.Color(0xffc46b) } });
  for (const [x, y, radius, height] of towers) {
    const ground = land(x, y);
    const disc = (width, bottom, top, material) => {
      const shape = new THREE.CylinderGeometry(radius * width, radius * width, top - bottom, 20);
      const mesh = cast(new THREE.Mesh(shape, material));
      mesh.position.set(x, ground + (bottom + top) / 2, -y);
      group.add(mesh);
    };
    const crown = height - 2 * TOWER_FLOOR_M;
    disc(0.62, -FOOTING_M, crown, glass);
    for (let floor = 0; floor < crown; floor += TOWER_FLOOR_M) disc(0.7, floor - (floor ? 0 : FOOTING_M), floor + 1.5, stone);
    disc(1, crown, crown + 1.2, stone);
    disc(0.9, crown + 1.2, crown + 4, glass);
    disc(1, crown + 4, crown + 5.2, stone);
    disc(0.3, crown + 5.2, height, stone);
  }
  return group;
}

const YACHT = [
  { size: [1, 0.12, 0.24], at: [0, 0.04, 0], color: 0xffffff },
  { size: [0.14, 0.1, 0.14], at: [0.55, 0.05, 0], color: 0xffffff },
  { size: [0.96, 0.03, 0.245], at: [0, 0.01, 0], color: 0x1e3a5f },
  { size: [0.55, 0.08, 0.18], at: [-0.1, 0.14, 0], color: 0xf1f5f9 },
  { size: [0.5, 0.035, 0.185], at: [-0.09, 0.145, 0], color: 0x1f2937 },
  { size: [0.3, 0.06, 0.14], at: [-0.14, 0.21, 0], color: 0xffffff },
];
const CABIN_LIGHT = [{ size: [0.51, 0.036, 0.19], at: [-0.09, 0.145, 0], color: 0xffd38a }];

/** Build the sea at a level, with piers and yachts. Its lights shine only on the night's layer. */
export function buildHarbour({ piers, yachts }, level, range, nightLayer) {
  const water = new THREE.MeshStandardMaterial({ color: 0x1f8fc4, roughness: 0.35, metalness: 0.1, userData: { night: new THREE.Color(0x14205a) } });
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(4 * range, 4 * range).rotateX(-Math.PI / 2), water);
  sea.position.y = level;
  sea.receiveShadow = true;
  const stone = new THREE.Color(0xd6cfc0);
  const blocks = piers.map((ring) => {
    const counterclockwise = THREE.ShapeUtils.area(ring.map(([x, y]) => ({ x, y }))) > 0;
    return { ring: counterclockwise ? ring : ring.toReversed(), bottom: level - 2, top: level + 1, wall: stone, roof: stone };
  });
  const places = yachts.map(([x, y, turn, length]) => ({ position: [x, level, -y], turn, scale: [length, length, length] }));
  const lights = copies(mergeBoxes(CABIN_LIGHT), new THREE.MeshBasicMaterial({ vertexColors: true }), places);
  lights.layers.set(nightLayer);
  lights.castShadow = false;
  const group = new THREE.Group();
  group.add(sea, ...raise(blocks, STOREY_M).map((shape) => cast(new THREE.Mesh(shape, painted()))), copies(mergeBoxes(YACHT), painted([0.5, 0.48, 0.95]), places), lights);
  return group;
}

/** Build swimming pools `{ ring, level }` sunk into the ground. */
export function buildPools(pools) {
  const [stone, water] = [0xf1ead9, 0x35c9e0].map((color) => new THREE.Color(color));
  const blocks = pools.map(({ ring, level }) => ({ ring, bottom: level - FOOTING_M, top: level, wall: stone, roof: water }));
  return new THREE.Group().add(...raise(blocks, STOREY_M).map((shape) => cast(new THREE.Mesh(shape, painted([0.5, 0.6, 1.1])))));
}

/** Build palms at the given `{ x, y, ground, height }` places. */
export function buildPalms(palms) {
  const boxes = [{ size: [0.05, 1, 0.05], at: [0, 0.45, 0], color: 0x9a7650 }, { size: [0.14, 0.09, 0.14], at: [0, 0.97, 0], color: 0x3f8f45 }];
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const leaf = (reach, y, length, color) => ({ size: [x ? length : 0.09, 0.035, z ? length : 0.09], at: [x * reach, y, z * reach], color });
    boxes.push(leaf(0.16, 0.99, 0.22, 0x46a04c), leaf(0.34, 0.93, 0.18, 0x3a8a42));
  }
  return copies(mergeBoxes(boxes), painted([0.4, 0.55, 1.1]), palms.map(({ x, y, ground, height, turn }) => (
    { position: [x, ground, -y], turn, scale: [height, height, height] }
  )));
}
