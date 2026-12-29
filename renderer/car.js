/* The toy F1 car every SYNAPSE viewer draws, and the liveries painted on it. */

import * as THREE from 'three';
import { lightSurfaces } from './lighting.js';
import { overlapDepth } from './physics.js';
import { NIGHT_LAYER, placeOnRoad } from './scene.js';
import { buildSparks } from './sparks.js';

const LENGTH_M = 4.8;
const WIDTH_M = 2;
const AXLE_M = 1.4;
const WHEEL_RADIUS_M = 0.44;
const LANE_M = 1.3;
const FADE_DEPTH_M = 0.5; // Bodies that overlap this deep are fully faded.
const FADED_OPACITY = 0.35;
const PAINT_PX_PER_M = 128;
const GLOW_PX_PER_M = 64;
const GLOW_REACH_M = 1;
const GLOW_BELOW_M = 0.5; // Higher parts, such as the rear wing, do not shape the light.
const GLOW_LAYERS = [{ spread: 0.22, blur: 0.8, strength: 0.4 }, { spread: 0.1, blur: 0.14, strength: 0.75 }];

// A livery is a picture of the car from above, in metres: x runs from left to right, y from nose to tail.
const PATTERNS = {
  stripe: (ctx) => {
    ctx.fillRect(-0.13, 0, 0.26, LENGTH_M);
    for (const x of [-0.74, 0.62]) ctx.fillRect(x, 0, 0.12, LENGTH_M);
  },
  split: (ctx) => polygon(ctx, [[-1, 3.1], [1, 1.9], [1, LENGTH_M], [-1, LENGTH_M]]),
  chevron: (ctx) => {
    for (const y of [0.9, 1.9, 2.9]) polygon(ctx, [[-1, y + 1], [0, y], [1, y + 1], [1, y + 1.45], [0, y + 0.45], [-1, y + 1.45]]);
  },
  bands: (ctx) => {
    for (const y of [0, 1.15, 2.1, 3.05]) ctx.fillRect(-1, y, WIDTH_M, 0.4);
  },
};

/** One livery per starting place. `glow` lights the road at night and marks the car in lists. */
export const LIVERIES = [
  { body: '#ffc91f', accent: '#1f2f6b', glow: '#ffb700', pattern: 'stripe' },
  { body: '#e8452c', accent: '#fff3dc', glow: '#ff2a12', pattern: 'split' },
  { body: '#1f7fd1', accent: '#c8f135', glow: '#1590ff', pattern: 'chevron' },
  { body: '#f4f6f8', accent: '#d6247f', glow: '#ff2ba6', pattern: 'bands' },
];

function polygon(ctx, points) {
  ctx.beginPath();
  for (const point of points) ctx.lineTo(...point);
  ctx.fill();
}

function paintLivery({ body, accent, pattern }, number) {
  const canvas = document.createElement('canvas');
  canvas.width = WIDTH_M * PAINT_PX_PER_M;
  canvas.height = LENGTH_M * PAINT_PX_PER_M;
  const ctx = canvas.getContext('2d');
  ctx.scale(PAINT_PX_PER_M, PAINT_PX_PER_M);
  ctx.translate(WIDTH_M / 2, 0);
  ctx.fillStyle = body;
  ctx.fillRect(-WIDTH_M / 2, 0, WIDTH_M, LENGTH_M);
  ctx.fillStyle = accent;
  PATTERNS[pattern](ctx);

  // The rear wing is the largest flat surface, so it carries the number.
  ctx.fillRect(-WIDTH_M / 2, LENGTH_M - 0.6, WIDTH_M, 0.6);
  ctx.fillStyle = body;
  ctx.font = '900 0.58px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(number, 0, LENGTH_M - 0.28);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/** A solid with bevelled edges through [z, half width, bottom, top] sections, listed from tail to nose. */
function loft(sections, x = 0) {
  const rings = sections.map(([z, half, bottom, top]) => {
    const bevel = 0.3 * Math.min(half, (top - bottom) / 2);
    return [
      [half - bevel, bottom], [half, bottom + bevel], [half, top - bevel], [half - bevel, top],
      [bevel - half, top], [-half, top - bevel], [-half, bottom + bevel], [bevel - half, bottom],
    ].map(([across, y]) => [x + across, y, z]);
  });
  const sides = rings[0].length;
  const triangles = [];
  for (let i = 1; i < sides - 1; i++) {
    const [tail, nose] = [rings[0], rings.at(-1)];
    triangles.push(tail[0], tail[i + 1], tail[i], nose[0], nose[i], nose[i + 1]);
  }
  for (let r = 0; r + 1 < rings.length; r++) {
    for (let i = 0; i < sides; i++) {
      const j = (i + 1) % sides;
      const [a, b, c, d] = [rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i]];
      triangles.push(a, b, c, a, c, d);
    }
  }
  return new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(triangles.flat(), 3));
}

const box = (x, y, z, width, height, length) => loft([
  [z - length / 2, width / 2, y - height / 2, y + height / 2], [z + length / 2, width / 2, y - height / 2, y + height / 2],
], x);
const bothSides = (build) => [-1, 1].map(build);

/** Join shapes into one that is drawn in a single call, with the livery projected onto it from above. */
function join(shapes) {
  const points = shapes.flatMap((shape) => [...(shape.index ? shape.toNonIndexed() : shape).attributes.position.array]);
  const uv = [];
  for (let i = 0; i < points.length; i += 3) uv.push(0.5 - points[i] / WIDTH_M, 0.5 + points[i + 2] / LENGTH_M);
  const joined = new THREE.BufferGeometry();
  joined.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  joined.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  joined.computeVertexNormals();
  return joined;
}

function bodyShapes() {
  return {
    paint: [
      loft([[-1.8, 0.2, 0.26, 0.56], [-1, 0.36, 0.16, 0.7], [0, 0.44, 0.14, 0.7], [0.9, 0.36, 0.16, 0.62], [2, 0.2, 0.2, 0.42], [2.3, 0.15, 0.2, 0.34]]),
      ...bothSides((side) => loft([[-1.1, 0.14, 0.16, 0.36], [-0.4, 0.27, 0.14, 0.58], [0.6, 0.29, 0.14, 0.62]], side * 0.6)),
      loft([[-1.75, 0.05, 0.5, 0.72], [-0.5, 0.2, 0.5, 1.1], [-0.2, 0.19, 0.6, 1.12]]),
      box(0, 0.17, 2.15, 1.96, 0.08, 0.46),
      ...bothSides((side) => box(side * 0.95, 0.26, 2.15, 0.08, 0.3, 0.5)),
      box(0, 1.06, -2.1, 1.7, 0.09, 0.56),
      ...bothSides((side) => box(side * 0.86, 0.9, -2.1, 0.08, 0.46, 0.6)),
    ],
    dark: [
      box(0, 0.12, -0.2, 1.7, 0.08, 2),
      box(0, 0.7, 0.22, 0.56, 0.06, 0.8),
      box(0, 0.92, -0.2, 0.26, 0.24, 0.04),
      ...bothSides((side) => box(side * 0.6, 0.4, 0.6, 0.42, 0.28, 0.04)),
      ...bothSides((side) => box(side * 0.2, 0.75, -1.88, 0.06, 0.56, 0.3)),
      ...[-AXLE_M, AXLE_M].map((z) => box(0, WHEEL_RADIUS_M, z, 1.5, 0.08, 0.16)),
      new THREE.TorusGeometry(0.3, 0.045, 6, 10, Math.PI).rotateX(Math.PI / 2).translate(0, 0.98, 0.3),
      box(0, 0.82, 0.6, 0.07, 0.34, 0.08),
      ...bothSides((side) => box(side * 0.29, 0.98, 0.04, 0.08, 0.09, 0.56)),
      box(0, 0.93, 0.37, 0.34, 0.1, 0.14), // Visor
    ],
    helmet: [new THREE.IcosahedronGeometry(0.23, 1).translate(0, 0.91, 0.2)],
  };
}

/** The outline of a model's low parts seen from above: x runs to the car's left, y to its nose, in metres. */
function footprint(model) {
  const path = new Path2D();
  model.updateMatrixWorld(true);
  model.traverse((node) => {
    if (!node.isMesh) return;
    const { position } = (node.geometry.index ? node.geometry.toNonIndexed() : node.geometry).attributes;
    for (let i = 0; i < position.count; i += 3) {
      const [a, b, c] = [0, 1, 2].map((k) => new THREE.Vector3().fromBufferAttribute(position, i + k).applyMatrix4(node.matrixWorld));
      if (Math.min(a.y, b.y, c.y) > GLOW_BELOW_M) continue;
      // Triangles must turn the same way, or overlapping ones would cancel out.
      const turn = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
      const [first, ...rest] = turn > 0 ? [a, b, c] : [a, c, b];
      path.moveTo(first.x, first.z);
      for (const point of rest) path.lineTo(point.x, point.z);
      path.closePath();
    }
  });
  return path;
}

/** Coloured light in the shape of a car's underside, drawn on the road: far cheaper than a real light per car. */
function buildUnderglow(model, color) {
  const [width, length] = [WIDTH_M + 2 * GLOW_REACH_M, LENGTH_M + 2 * GLOW_REACH_M];
  const canvas = Object.assign(document.createElement('canvas'), { width: width * GLOW_PX_PER_M, height: length * GLOW_PX_PER_M });
  const ctx = canvas.getContext('2d');
  // Draw outside the picture and keep only the shadow, which every browser can blur.
  ctx.shadowOffsetX = 2 * canvas.width;
  ctx.setTransform(GLOW_PX_PER_M, 0, 0, GLOW_PX_PER_M, -1.5 * canvas.width, canvas.height / 2);
  ctx.lineJoin = 'round';
  const shape = footprint(model);
  for (const { spread, blur, strength } of GLOW_LAYERS) {
    ctx.shadowColor = `rgba(255, 255, 255, ${strength})`;
    ctx.shadowBlur = blur * GLOW_PX_PER_M;
    ctx.lineWidth = 2 * spread;
    ctx.stroke(shape);
    ctx.fill(shape);
  }
  const glow = new THREE.Mesh(
    new THREE.PlaneGeometry(width, length).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({
      color, map: new THREE.CanvasTexture(canvas), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    }),
  );
  glow.position.y = 0.06;
  glow.layers.set(NIGHT_LAYER);
  return glow;
}

/** Build a car with its nose along +z. Its `userData` holds the parts that viewers animate. */
export function buildCar(livery, number) {
  const matte = (settings) => new THREE.MeshStandardMaterial({ roughness: 0.6, flatShading: true, transparent: true, ...settings });
  const materials = {
    paint: matte({ map: paintLivery(livery, number) }),
    dark: matte({ color: 0x22262e }),
    helmet: matte({ color: livery.accent }),
    tyre: matte({ color: 0x1b1c20, roughness: 0.9 }),
    rim: matte({ color: livery.accent }),
  };
  const outline = new THREE.LineBasicMaterial({ color: livery.body, transparent: true, opacity: 0 });
  const solid = (shape, material) => {
    const mesh = new THREE.Mesh(shape, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  };

  const chassis = new THREE.Group();
  for (const [name, shapes] of Object.entries(bodyShapes())) {
    const shape = join(shapes);
    chassis.add(solid(shape, materials[name]), new THREE.LineSegments(new THREE.EdgesGeometry(shape), outline));
  }
  const rainLight = new THREE.Mesh(box(0, 0.4, -1.82, 0.2, 0.14, 0.06), new THREE.MeshBasicMaterial({ color: 0xff0033 }));
  chassis.add(rainLight);

  const car = new THREE.Group().add(chassis);
  const wheels = [];
  const frontWheels = [];
  for (const [z, width] of [[AXLE_M, 0.4], [-AXLE_M, 0.5]]) {
    for (const side of [-1, 1]) {
      const cylinder = (radius, length, sides) => new THREE.CylinderGeometry(radius, radius, length, sides).rotateZ(Math.PI / 2);
      const wheel = solid(cylinder(WHEEL_RADIUS_M, width, 16), materials.tyre);
      wheel.add(solid(cylinder(WHEEL_RADIUS_M * 0.58, width + 0.03, 5), materials.rim));
      const mount = new THREE.Group().add(wheel);
      mount.position.set(side * (WIDTH_M - width) / 2, WHEEL_RADIUS_M, z);
      car.add(mount);
      wheels.push(wheel);
      if (z > 0) frontWheels.push(mount);
    }
  }
  const { sparks, scrape } = buildSparks();
  car.add(buildUnderglow(car, livery.glow), sparks);
  car.userData = { scrape, chassis, wheels, frontWheels, rainLight, outline, materials: Object.values(materials) };
  return lightSurfaces(car);
}

/** Return the lane of car `index` when `count` cars drive side by side in the middle of the road. */
export const abreast = (index, count) => index - (count - 1) / 2;

/** Ghosts share one path, so return the state moved `lane` lanes to the left to draw it beside the others. */
export function inLane(car, lane) {
  const left = lane * LANE_M;
  return { ...car, x: car.x - Math.sin(car.heading) * left, y: car.y + Math.cos(car.heading) * left };
}

/** Return how far to fade a car that overlaps another: from 0 (apart) to 1. */
export const overlapFade = (a, b) => Math.min(1, overlapDepth(a, b, LENGTH_M, WIDTH_M) / FADE_DEPTH_M);

/** Make a car translucent, with a glowing outline: `amount` runs from 0 (solid) to 1. */
export function fadeCar(model, amount) {
  for (const material of model.userData.materials) material.opacity = 1 - amount * (1 - FADED_OPACITY);
  model.userData.outline.opacity = amount;
  // Drawn after the solid cars, so that they show through.
  model.traverse((node) => { node.renderOrder = Number(amount > 0); });
}

/** Place a car model at a simulated position and roll its wheels for the elapsed time. */
export function poseCar(model, { x, y, heading, speed, steer }, seconds, road) {
  placeOnRoad(model, road, x, y, heading);
  for (const wheel of model.userData.frontWheels) wheel.rotation.y = steer * 0.7;
  for (const wheel of model.userData.wheels) wheel.rotation.x += (speed / WHEEL_RADIUS_M) * seconds;
  model.userData.scrape(speed, seconds);
}
