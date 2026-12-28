/* How the country around each circuit looks. No rendering. */

const PASTEL_WALLS = [0xf6e7c8, 0xf3c9a5, 0xe9a886, 0xf7f1e3, 0xeed9a0, 0xe6b8a2];
const TILED_ROOFS = [0xb8573a, 0xc96f4a, 0xa94f3a, 0xd8cdbb];

/**
 * `ground` and `runoff` are colours by day and at night. `plants` names shapes from forest.js, their
 * `height` and `width` as [least, extra], and how much of the open land they `cover`; `forest` closes
 * them up behind the road. Dunes rise to `dunes` metres. Palms line the road up to `palms` metres from the start.
 */
const FOREST = {
  ground: [0x3d8b37, 0x17505c],
  runoff: [0x6fae45, 0x2b7a78],
  walls: PASTEL_WALLS,
  roofs: TILED_ROOFS,
  plants: { shapes: ['pine'], height: [4.5, 5], width: [2.7, 0.3], cover: 0.3, forest: true },
  dunes: 0,
  palms: 0,
};

const RIVIERA = {
  ...FOREST,
  ground: [0xb9ae98, 0x3a3566],
  plants: { ...FOREST.plants, forest: false },
  palms: Infinity,
};

const DESERT = {
  ground: [0xcf9f62, 0x54406e],
  runoff: [0xe0b06c, 0x7a5a80],
  walls: [0xe8d3a8, 0xdcbf8e, 0xf1e4c6, 0xd2ae7c],
  roofs: [0xf0e2c4, 0xd9c49c, 0xc9ab7c],
  plants: { shapes: ['scrub', 'rock', 'scrub'], height: [0.7, 1.3], width: [0.9, 1.1], cover: 0.35, forest: false },
  dunes: 11,
  palms: 420,
};

const LANDSCAPES = { bahrain: DESERT, monaco: RIVIERA, spa: FOREST };

export const landscapeOf = (trackId) => LANDSCAPES[trackId] ?? FOREST;
