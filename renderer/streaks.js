/* Many thin streaks that always turn their flat side to the camera, moved by the graphics card alone. */

import * as THREE from 'three';
import { randomFrom } from './random.js';

/** Whether the player asked their computer for less motion, which hides every streak. */
export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

/**
 * Build `count` streaks of `width` metres. `path` is GLSL that runs for each streak: from its three random numbers
 * `chance` (0 to 1) it sets `middle` and `along`, the streak's centre and length seen from the camera, and its `colour`.
 */
export function buildStreaks({ count, width, uniforms, path }) {
  const geometry = new THREE.InstancedBufferGeometry().copy(new THREE.PlaneGeometry());
  geometry.instanceCount = count;
  const chances = Float32Array.from({ length: 3 * count }, randomFrom(7));
  geometry.setAttribute('chance', new THREE.InstancedBufferAttribute(chances, 3));
  const streaks = new THREE.Mesh(geometry, new THREE.ShaderMaterial({
    uniforms,
    vertexShader: `
      attribute vec3 chance;
      ${Object.entries(uniforms).map(([name, { value }]) => `uniform ${value.isVector3 ? 'vec3' : 'float'} ${name};`).join('\n')}
      varying vec2 corner;
      varying vec4 colour;
      void main() {
        vec3 middle, along;
        ${path}
        vec3 place = middle + along * position.x;
        place += normalize( cross( along, place ) + 1e-6 ) * position.y * ${width.toFixed(3)};
        corner = position.xy * 2.0;
        gl_Position = projectionMatrix * vec4( place, 1.0 );
      }`,
    fragmentShader: `
      varying vec2 corner;
      varying vec4 colour;
      void main() {
        vec2 soft = 1.0 - corner * corner;
        gl_FragColor = vec4( colour.rgb, colour.a * soft.x * soft.y );
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  }));
  streaks.frustumCulled = false; // Only the graphics card knows where they are.
  return streaks;
}
