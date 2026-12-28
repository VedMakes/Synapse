/* Blocky trees, scrub and rocks, drawn as copies of a few shapes in square patches so that only the patches in view cost anything. */

import * as THREE from 'three';
import { copies, mergeBoxes, painted } from './boxes.js';

const PATCH_M = 160;
const FOOTING = 0.08; // Share of the height that reaches into the ground, so that no tree floats on a slope.

/** Return stacked boxes as one shape, 1 high and 1 wide. Each is [bottom, top, width, colour]. */
const stack = (boxes) => mergeBoxes(boxes.map(([bottom, top, width, color]) => (
  { size: [width, top - bottom, width], at: [0, (bottom + top) / 2, 0], color }
)));

const PINE_FAR = [[-FOOTING, 0.58, 1, 0x2c6b35], [0.58, 1, 0.55, 0x3b8540]];
const SCRUB = [[-FOOTING, 0.6, 1, 0x7d8646], [0.6, 1, 0.6, 0x949a55]];
const ROCK = [[-FOOTING, 0.55, 1, 0xb98d5e], [0.55, 0.85, 0.66, 0xcba06e]];

/** Every plant's boxes near the road and far from it, and what moonlight leaves of its colours. */
const SHAPES = {
  pine: {
    near: [
      [-FOOTING, 0.2, 0.2, 0x6b4a2f],
      [0.16, 0.48, 1, 0x2c6b35],
      [0.48, 0.77, 0.7, 0x37803d],
      [0.77, 1, 0.38, 0x459347],
    ],
    far: PINE_FAR,
    night: [0.6, 0.75, 1.5],
  },
  scrub: { near: SCRUB, far: SCRUB, night: [0.45, 0.5, 1] },
  rock: { near: ROCK, far: ROCK, night: [0.42, 0.4, 0.85] },
};

export function buildForest(trees) {
  const shapes = Object.fromEntries([...new Set(trees.map(({ shape }) => shape))].map((name) => {
    const { near, far, night } = SHAPES[name];
    return [name, { near: stack(near), far: stack(far), material: painted(night) }];
  }));
  const forest = new THREE.Group();
  const patches = Map.groupBy(trees, (tree) => [tree.shape, tree.near, Math.floor(tree.x / PATCH_M), Math.floor(tree.y / PATCH_M)].join());
  for (const patch of patches.values()) {
    const { near, far, material } = shapes[patch[0].shape];
    const mesh = copies(patch[0].near ? near : far, material, patch.map(({ x, y, ground, height, width, shade }) => ({
      position: [x, ground, -y],
      turn: shade * Math.PI,
      scale: [width, height, width],
      tint: new THREE.Color().setRGB(0.75 + 0.5 * shade, 0.8 + 0.35 * shade, 0.8),
    })));
    mesh.castShadow = patch[0].near;
    mesh.receiveShadow = patch[0].near;
    forest.add(mesh);
  }
  return forest;
}
