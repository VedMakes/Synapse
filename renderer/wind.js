/* Streaks of air that hang still in the world, so they rush past a moving camera, longer and clearer the faster it goes. */

import * as THREE from 'three';
import { nightfall } from './lighting.js';
import { buildStreaks, reducedMotion } from './streaks.js';

const SETTLE_PER_S = 10;
const CUT_MPS = 200; // Faster than any car: the camera has cut to another place.

// The streaks repeat in a box around the camera, fading out before its sides. The middle, where the car is, stays clear.
const PATH = `
  const float BOX = 30.0;
  const float EXPOSURE_S = 0.06;
  vec3 offset = mod( chance * BOX - cameraPosition, BOX ) - 0.5 * BOX;
  float aside = length( cross( offset, normalize( velocity + 1e-6 ) ) );
  middle = mat3( viewMatrix ) * offset;
  along = mat3( viewMatrix ) * velocity * EXPOSURE_S;
  colour = vec4( vec3( 1.0 ), smoothstep( 2.0, 6.0, aside ) * ( 1.0 - smoothstep( 0.3, 0.5, length( offset ) / BOX ) )
    * smoothstep( 15.0, 60.0, length( velocity ) ) * mix( 0.9, 0.45, nightfall ) );`;

/** Return the streaks, and `blow(camera, seconds)` to call after the camera has moved for a frame. */
export function buildWind() {
  const velocity = new THREE.Vector3();
  const wind = buildStreaks({ count: 300, width: 0.03, uniforms: { velocity: { value: velocity }, nightfall }, path: PATH });
  const last = new THREE.Vector3();

  const blow = ({ position }, seconds) => {
    wind.visible = !reducedMotion.matches;
    if (seconds <= 0) return;
    const now = position.clone().sub(last).divideScalar(seconds);
    last.copy(position);
    if (now.length() > CUT_MPS) velocity.set(0, 0, 0);
    else velocity.lerp(now, 1 - Math.exp(-SETTLE_PER_S * seconds));
  };
  return { wind, blow };
}
