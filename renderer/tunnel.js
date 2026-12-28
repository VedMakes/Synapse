/* Roofs over the road: a wall on the land side, pillars with a view on the open side, and lamps along the ceiling. */

import * as THREE from 'three';
import { copies, mergeBoxes, painted } from './boxes.js';
import { indexAt, turnTowards } from './shapes.js';
import { beside } from './trackside.js';

const CEILING_M = 7.5; // Leaves room for the chase cameras.
const SLAB_M = 1.3;
const FASCIA_M = 1; // How far the roof's edge hangs down on the open side.
const [INNER_M, OUTER_M] = [0.3, 1.8]; // The wall's faces, measured from the barrier. Buildings start further out.
const FOOTING_M = 4;
const PILLAR_SPACING_M = 9;
const LAMP_SPACING_M = 9;
const POOL_SPACING_M = 45;
const BLOCK_M = 18; // Short enough that the road hardly climbs along one.
const STOREY_M = 3.2;

const opposite = (side) => (side === 'barrier_left' ? 'barrier_right' : 'barrier_left');
const steps = (from, to, spacing) => Array.from({ length: Math.floor((to - from) / spacing) }, (_, i) => from + (i + 0.5) * spacing);

/** The wall and roof as seen by an arriving car: `[side, distance outside the barrier, height, colour of the face to the next corner, whether the lamps light it]`. */
function profile(open) {
  const land = opposite(open);
  const roof = CEILING_M + SLAB_M;
  return [
    [land, INNER_M, -FOOTING_M, 0xd9ab78, true], [land, INNER_M, CEILING_M, 0x7d6450, true],
    [open, INNER_M, CEILING_M, 0xd6cfc0], [open, INNER_M, CEILING_M - FASCIA_M, 0xd6cfc0],
    [open, OUTER_M, CEILING_M - FASCIA_M, 0xf1ead9], [open, OUTER_M, roof, 0xcfc4ae],
    [land, OUTER_M, roof, 0xe8dfcc], [land, OUTER_M, -FOOTING_M, 0xe8dfcc],
  ];
}

function buildShell(track, { from, to, open }) {
  const corners = profile(open);
  const [first, last] = [indexAt(track, from), indexAt(track, to)];
  const rings = Array.from({ length: last - first + 1 }, (_, k) => corners.map(([side, out, height]) => {
    const { x, y } = beside(track, first + k, side, out);
    return [x, track.centerline[first + k][2] + height, -y];
  }));
  const [shaded, lit] = [0, 1].map(() => ({ position: [], color: [] }));
  const face = (points, paint, isLit) => {
    const { position, color } = isLit ? lit : shaded;
    const { r, g, b } = new THREE.Color(paint);
    for (const point of points) { position.push(...point); color.push(r, g, b); }
  };
  for (let k = 1; k < rings.length; k++) {
    corners.forEach(([, , , paint, isLit], c) => {
      const next = (c + 1) % corners.length;
      const [a, b, d, e] = [rings[k - 1][c], rings[k - 1][next], rings[k][c], rings[k][next]];
      face([a, b, d, d, b, e], paint, isLit);
    });
  }
  const flat = corners.map(([side, out, height]) => new THREE.Vector2((side === 'barrier_left' ? -1 : 1) * (20 + out), height));
  for (const ring of [rings[0], rings.at(-1)]) {
    for (const triangle of THREE.ShapeUtils.triangulateShape(flat, [])) face(triangle.map((i) => ring[i]), 0xf1ead9);
  }
  const mesh = ({ position, color }, material) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
    geometry.computeVertexNormals();
    material.side = THREE.DoubleSide;
    return Object.assign(new THREE.Mesh(geometry, material), { castShadow: true, receiveShadow: true });
  };
  return new THREE.Group().add(mesh(shaded, painted()), mesh(lit, new THREE.MeshBasicMaterial({ vertexColors: true })));
}

/** Build the tunnels `{ from, to, open }`, in metres along the lap, with `open` the side that has pillars. */
export function buildTunnels(track, tunnels) {
  const group = new THREE.Group();
  for (const tunnel of tunnels) {
    const place = (distance, side, out, height) => {
      const index = indexAt(track, distance);
      const { x, y, away } = beside(track, index, side, out);
      return { position: [x, track.centerline[index][2] + height, -y], turn: turnTowards(away) };
    };
    const { from, to, open } = tunnel;
    const pillar = mergeBoxes([{ size: [1.1, CEILING_M + FOOTING_M, OUTER_M - INNER_M], at: [0, (CEILING_M - FOOTING_M) / 2, 0], color: 0xe8dfcc }]);
    const lamp = mergeBoxes([{ size: [4, 0.12, 0.5], at: [0, 0, 0], color: 0xffd9a0 }]);
    const lamps = copies(lamp, new THREE.MeshBasicMaterial({ vertexColors: true }), steps(from, to, LAMP_SPACING_M)
      .flatMap((distance) => [open, opposite(open)].map((side) => place(distance, side, -5, CEILING_M - 0.1))));
    lamps.castShadow = false;
    group.add(
      buildShell(track, tunnel), lamps,
      copies(pillar, painted(), steps(from, to, PILLAR_SPACING_M).map((distance) => place(distance, open, (INNER_M + OUTER_M) / 2, 0))),
    );
  }
  return group;
}

/** Return the points on the road where the tunnels' lamps make a pool of light. */
export function tunnelPools(track, tunnels) {
  return tunnels.flatMap(({ from, to }) => steps(from, to, POOL_SPACING_M).map((distance) => {
    const [x, y, height] = track.centerline[indexAt(track, distance)];
    return new THREE.Vector3(x, height, -y);
  }));
}

/** Return the hotel on top of the tunnels as buildings `{ height, ring, floor }`, tallest in the middle. */
export function buildingsOnTop(track, tunnels) {
  return tunnels.flatMap(({ from, to }) => steps(from, to, BLOCK_M).map((middle, i) => {
    const [first, last] = [middle - BLOCK_M / 2, middle + BLOCK_M / 2].map((distance) => indexAt(track, distance));
    const indices = Array.from({ length: last - first + 1 }, (_, k) => first + k);
    const edge = (side) => indices.map((index) => beside(track, index, side, OUTER_M - 0.5)).map(({ x, y }) => [x, y]);
    const storeys = 1 + (i % 2) + Math.round(4 * Math.sin((Math.PI * (middle - from)) / (to - from)));
    return {
      height: storeys * STOREY_M,
      ring: [...edge('barrier_right'), ...edge('barrier_left').reverse()],
      floor: Math.max(...indices.map((index) => track.centerline[index][2])) + CEILING_M + 0.1,
    };
  }));
}
