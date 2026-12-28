/* Floodlights around the lap. One map of their light, seen from above, stands in for a real light per lamp. */

import * as THREE from 'three';

const POLE_M = 22;
const POOL_RADIUS_M = 58;
const BEAM_RADIUS_M = 11;
const HALO_M = 26;
const LAMP = 0xffc27a; // Warm amber, opposite the blue of the night.
const BRIGHTNESS = 5;
const MAP_SIZE = 512;

const uniforms = {
  floodMap: { value: null },
  floodArea: { value: new THREE.Vector4(0, 0, 1, 1) }, // Corner x and z, then size.
  floodColor: { value: new THREE.Color(LAMP).multiplyScalar(BRIGHTNESS) },
};

/** How strongly the floodlights reach a point in the world, from 0 to 1, for the shared surface shader. */
export const floodlight = {
  uniforms,
  glsl: `
    uniform sampler2D floodMap;
    uniform vec4 floodArea;
    uniform vec3 floodColor;
    float floodAt( vec3 point ) { return texture2D( floodMap, ( point.xz - floodArea.xy ) / floodArea.zw ).r; }`,
};

/** Draw a soft pool of light around each target, seen from above. */
function mapPools(targets) {
  const box = new THREE.Box3().setFromPoints(targets).expandByScalar(POOL_RADIUS_M + 10);
  const size = box.getSize(new THREE.Vector3());
  const light = new Uint8Array(MAP_SIZE * MAP_SIZE);
  const [cellX, cellZ] = [size.x / MAP_SIZE, size.z / MAP_SIZE];
  for (const { x, z } of targets) {
    const [column, row] = [(x - box.min.x) / cellX, (z - box.min.z) / cellZ];
    const [reachX, reachZ] = [POOL_RADIUS_M / cellX, POOL_RADIUS_M / cellZ];
    for (let r = Math.ceil(row - reachZ); r < row + reachZ; r++) {
      for (let c = Math.ceil(column - reachX); c < column + reachX; c++) {
        const near = Math.max(0, 1 - ((c + 0.5 - column) / reachX) ** 2 - ((r + 0.5 - row) / reachZ) ** 2);
        const cell = r * MAP_SIZE + c;
        light[cell] = Math.min(255, light[cell] + 255 * near ** 2);
      }
    }
  }
  uniforms.floodMap.value?.dispose();
  uniforms.floodMap.value = new THREE.DataTexture(light, MAP_SIZE, MAP_SIZE, THREE.RedFormat);
  uniforms.floodMap.value.magFilter = THREE.LinearFilter;
  uniforms.floodMap.value.minFilter = THREE.LinearFilter;
  uniforms.floodMap.value.needsUpdate = true;
  uniforms.floodArea.value.set(box.min.x, box.min.z, size.x, size.z);
}

/** Return a picture of light that fades out from its middle. */
function haloTexture() {
  const canvas = Object.assign(document.createElement('canvas'), { width: 64, height: 64 });
  const ctx = canvas.getContext('2d');
  const fade = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  for (const [stop, strength] of [[0, 1], [0.08, 0.75], [0.25, 0.22], [1, 0]]) fade.addColorStop(stop, `rgba(255, 255, 255, ${strength})`);
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(canvas);
}

/** Return a beam one unit long, hanging from its tip and fading out towards its foot. */
function beamGeometry() {
  const beam = new THREE.CylinderGeometry(0.12, 1, 1, 20, 1, true).translate(0, -0.5, 0);
  const colors = Array.from({ length: beam.attributes.position.count }, (_, i) => Array(3).fill(beam.attributes.position.getY(i) > -0.5 ? 1 : 0));
  return beam.setAttribute('color', new THREE.Float32BufferAttribute(colors.flat(), 3));
}

/**
 * Build the floodlights. Each has a `foot` whose -z side faces the road, and a `target` on the road.
 * Lamps elsewhere light the road around `otherTargets`. The glow and the beams go on the given layer, so that they are drawn only at night.
 */
export function buildFloodlights(places, otherTargets, nightLayer) {
  mapPools([...places.map(({ target }) => target), ...otherTargets]);
  const pole = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8, roughness: 0.2 });
  const glowing = { color: LAMP, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false };
  const repeat = (geometry, material, matrixAt) => {
    const mesh = new THREE.InstancedMesh(geometry, material, places.length);
    places.forEach((place, i) => mesh.setMatrixAt(i, matrixAt(place)));
    return mesh;
  };
  const standing = ({ foot }) => foot.matrix;
  const lampAt = ({ foot }) => new THREE.Vector3(0, POLE_M, -1).applyMatrix4(foot.matrix);
  for (const { foot } of places) foot.updateMatrix();

  const poles = repeat(new THREE.CylinderGeometry(0.35, 0.6, POLE_M, 8).translate(0, POLE_M / 2, 0), pole, standing);
  poles.castShadow = true;
  const beams = repeat(beamGeometry(), new THREE.MeshBasicMaterial({ ...glowing, vertexColors: true, opacity: 0.13 }), (place) => {
    const lamp = lampAt(place);
    const ray = place.target.clone().sub(lamp);
    const turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), ray.clone().normalize());
    return new THREE.Matrix4().compose(lamp, turn, new THREE.Vector3(BEAM_RADIUS_M, ray.length(), BEAM_RADIUS_M));
  });
  const halos = new THREE.Points(
    new THREE.BufferGeometry().setFromPoints(places.map(lampAt)),
    new THREE.PointsMaterial({ ...glowing, map: haloTexture(), size: HALO_M }),
  );
  for (const glow of [beams, halos]) glow.layers.set(nightLayer);
  return new THREE.Group().add(
    poles,
    repeat(new THREE.BoxGeometry(4.2, 1.4, 2).translate(0, POLE_M, 0), pole, standing),
    repeat(new THREE.BoxGeometry(3.6, 1, 0.4).translate(0, POLE_M, -1), new THREE.MeshBasicMaterial({ color: 0xfffbeb }), standing),
    beams, halos,
  );
}
