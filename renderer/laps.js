/* Recorded laps, replayed as ghosts. */

import { lerpCar } from './playback.js';

/** Return a driver's recorded state at a time since the start; it stays at the last one afterwards. */
export function lapAt({ tick_hz: tickHz, fields }, { frames }, seconds) {
  const at = Math.min(seconds * tickHz, frames.length - 1);
  const state = (index) => Object.fromEntries(fields.map((name, i) => [name, frames[index][i]]));
  return lerpCar(state(Math.floor(at)), state(Math.ceil(at)), at % 1);
}
