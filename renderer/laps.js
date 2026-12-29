/* Recorded laps, replayed as ghosts. */

import { Progress, lerpCar } from './playback.js';

/** Return a driver's recorded state at a time since the start; it stays at the last one afterwards. */
export function lapAt({ tick_hz: tickHz, fields }, { frames }, seconds) {
  const at = Math.min(seconds * tickHz, frames.length - 1);
  const state = (index) => Object.fromEntries(fields.map((name, i) => [name, frames[index][i]]));
  return lerpCar(state(Math.floor(at)), state(Math.ceil(at)), at % 1);
}

/** Return how far along the road a recorded lap was at every frame. */
export function distancesAlong(road, frames) {
  const progress = new Progress(road);
  return frames.map(([x, y]) => progress.update('car', x, y));
}

/** Return when a recorded lap first reached a distance. The end of the lap has its own time. */
export function timeAtDistance(distances, distance, tickHz, lapTimeS) {
  const after = distances.findIndex((value) => value >= distance);
  if (after === 0) return 0;
  if (after === -1) return lapTimeS;
  const [a, b] = [distances[after - 1], distances[after]];
  return (after - 1 + (distance - a) / (b - a)) / tickHz;
}
