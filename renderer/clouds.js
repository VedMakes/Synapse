/* Blocky clouds drifting over the track, and the shadows they cast. One repeating pattern makes both. */

import * as THREE from 'three';

const SEED = 7;
const CELLS = 64; // Along each side of the repeating pattern.
const CELL_M = 20;
const TILE_M = CELLS * CELL_M;
const COVER = 0.28; // Share of the sky under cloud.
const HEIGHT_M = 200;
const THICKNESS_M = 9;
const DRIFT_MPS = 6;
const SHADE = 0.55; // Share of the sunlight a cloud blocks.

/** Return a repeatable random number generator (mulberry32). */
function randomFrom(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** Return CELLS x CELLS flags, 1 under cloud, that repeat seamlessly in both directions. */
function cloudPattern() {
  const random = randomFrom(SEED);
  const values = new Float64Array(CELLS * CELLS);
  for (const [knots, weight] of [[8, 1], [16, 0.6], [32, 0.3]]) {
    const grid = Array.from({ length: knots * knots }, random);
    const at = (row, column) => grid[(row % knots) * knots + (column % knots)];
    const spacing = CELLS / knots;
    for (let row = 0; row < CELLS; row++) {
      for (let column = 0; column < CELLS; column++) {
        const [r, c] = [Math.floor(row / spacing), Math.floor(column / spacing)];
        const [v, u] = [row / spacing - r, column / spacing - c];
        const near = at(r, c) * (1 - u) + at(r, c + 1) * u;
        const far = at(r + 1, c) * (1 - u) + at(r + 1, c + 1) * u;
        values[row * CELLS + column] += weight * (near * (1 - v) + far * v);
      }
    }
  }
  const threshold = values.slice().sort()[Math.floor((1 - COVER) * values.length)];
  return Uint8Array.from(values, (value) => (value >= threshold ? 1 : 0));
}

// Each side of a block: the neighbour that hides it, its brightness and its corners.
const SIDES = [
  { dx: 0, dz: 0, light: 1.0, corners: [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]] },
  { dx: 0, dz: 0, light: 0.84, corners: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]] },
  { dx: 1, dz: 0, light: 0.95, corners: [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]] },
  { dx: -1, dz: 0, light: 0.9, corners: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]] },
  { dx: 0, dz: 1, light: 0.95, corners: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]] },
  { dx: 0, dz: -1, light: 0.9, corners: [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]] },
];

function cloudGeometry(pattern) {
  const cloudy = (row, column) => pattern[((row + CELLS) % CELLS) * CELLS + ((column + CELLS) % CELLS)];
  const positions = [];
  const colors = [];
  const indices = [];
  for (let row = 0; row < CELLS; row++) {
    for (let column = 0; column < CELLS; column++) {
      if (!cloudy(row, column)) continue;
      for (const { dx, dz, light, corners } of SIDES) {
        if ((dx || dz) && cloudy(row + dz, column + dx)) continue;
        const first = positions.length / 3;
        for (const [x, y, z] of corners) {
          positions.push((column + x) * CELL_M, y * THICKNESS_M, (row + z) * CELL_M);
          colors.push(light, light, light);
        }
        indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  return geometry;
}

const pattern = cloudPattern();
const shadow = {
  cloudMap: { value: new THREE.DataTexture(pattern.map((cloud) => cloud * 255), CELLS, CELLS, THREE.RedFormat) },
  cloudOffset: { value: new THREE.Vector2() },
  cloudSun: { value: new THREE.Vector3(0, 1, 0) },
};
shadow.cloudMap.value.wrapS = THREE.RepeatWrapping;
shadow.cloudMap.value.wrapT = THREE.RepeatWrapping;
shadow.cloudMap.value.needsUpdate = true;

/** Let cloud shadows fall on every lit part of an object. */
export function shadeWithClouds(object) {
  const lookup = `
    getDirectionalLightInfo( directionalLight, directLight );
    vec2 cloudPoint = cloudWorld.xz + cloudSun.xz * ( ( ${HEIGHT_M.toFixed(1)} - cloudWorld.y ) / cloudSun.y );
    directLight.color *= 1.0 - ${SHADE.toFixed(2)} * texture2D( cloudMap, ( cloudPoint - cloudOffset ) / ${TILE_M.toFixed(1)} ).r;`;
  const lights = THREE.ShaderChunk.lights_fragment_begin.replace('getDirectionalLightInfo( directionalLight, directLight );', lookup);
  object.traverse((node) => {
    for (const material of [node.material ?? []].flat()) {
      if (!material.isMeshStandardMaterial) continue;
      material.onBeforeCompile = (shader) => {
        Object.assign(shader.uniforms, shadow);
        shader.vertexShader = `varying vec3 cloudWorld;\n${shader.vertexShader}`.replace(
          '#include <project_vertex>', '#include <project_vertex>\ncloudWorld = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;',
        );
        shader.fragmentShader = `varying vec3 cloudWorld;\nuniform sampler2D cloudMap;\nuniform vec2 cloudOffset;\nuniform vec3 cloudSun;\n${
          shader.fragmentShader.replace('#include <lights_fragment_begin>', lights)}`;
      };
    }
  });
  return object;
}

/** Build a cloud layer that reaches the given range in every direction. Call its ``drift`` before drawing each frame. */
export function buildClouds(sunDirection, range) {
  const around = Math.ceil(range / TILE_M);
  const across = 2 * around + 1;
  shadow.cloudSun.value.copy(sunDirection);
  const clouds = new THREE.InstancedMesh(
    cloudGeometry(pattern),
    new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.88, toneMapped: false }),
    across ** 2,
  );
  for (let i = 0; i < clouds.count; i++) {
    const [column, row] = [(i % across) - around, Math.floor(i / across) - around];
    clouds.setMatrixAt(i, new THREE.Matrix4().makeTranslation(column * TILE_M, 0, row * TILE_M));
  }
  clouds.frustumCulled = false;

  /** Move the clouds with the wind, keeping the middle tile over the camera. */
  const drift = (seconds, camera) => {
    const wind = (seconds * DRIFT_MPS) % TILE_M;
    shadow.cloudOffset.value.set(wind, 0);
    const tile = (position, offset) => Math.floor((position - offset) / TILE_M) * TILE_M + offset;
    clouds.position.set(tile(camera.position.x, wind), HEIGHT_M, tile(camera.position.z, 0));
    clouds.visible = camera.position.y < HEIGHT_M; // An overhead camera needs to see the track.
  };
  return { clouds, drift };
}
