/* Sparks from under a car whose floor scrapes the road, as downforce presses it down near top speed. */

import { buildStreaks, reducedMotion } from './streaks.js';

// A spark is thrown up behind the car, falls back to the road and cools from white to red.
// It exists only if the floor touched the road when it flew off, which happens in bursts, more often the faster the car.
const PATH = `
  const float LIFE_S = 0.7;
  float age = LIFE_S * fract( time / LIFE_S + chance.x );
  float born = time - age;
  float bump = ( sin( born * 7.3 ) + sin( born * 17.9 + 1.0 ) + sin( born * 41.0 ) ) / 3.0;
  float scrape = smoothstep( 48.0, 60.0, speed );
  float side = fract( chance.x * 37.0 ) - 0.5;
  vec3 flight = vec3( 3.5 * side, 1.0 + 5.5 * chance.y * chance.y, -speed * mix( 0.2, 0.75, chance.z ) );
  vec3 spot = vec3( 0.9 * side, 0.08, -1.7 ) + flight * age;
  spot.y = max( 0.05, spot.y - 4.9 * age * age );
  middle = ( modelViewMatrix * vec4( spot, 1.0 ) ).xyz;
  along = mat3( modelViewMatrix ) * ( flight - vec3( 0.0, 9.8 * age, 0.0 ) ) * 0.022;
  float cooling = age / LIFE_S;
  colour = vec4( mix( vec3( 1.0, 0.93, 0.6 ), vec3( 1.0, 0.3, 0.04 ), smoothstep( 0.1, 0.7, cooling ) ),
    step( 1.0 - 1.1 * scrape, bump ) * step( 0.001, scrape ) * ( 1.0 - cooling * cooling ) );`;

/** Return sparks for a car with its nose along +z, and `scrape(speed, seconds)` to call for every frame. */
export function buildSparks() {
  const uniforms = { time: { value: 0 }, speed: { value: 0 } };
  const sparks = buildStreaks({ count: 280, width: 0.05, uniforms, path: PATH });
  const scrape = (speed, seconds) => {
    sparks.visible = !reducedMotion.matches;
    uniforms.speed.value = speed;
    uniforms.time.value += seconds;
  };
  return { sparks, scrape };
}
