/* How a car gets along on a track, whoever drives it. */

import { carAt, cornersOff, hitsBarrier, stepCar } from './physics.js';

/** Return a resting car on the centerline at its nearest point to (x, y). */
function placeCar(road, x, y) {
  const nearest = road.at(x, y);
  return carAt(nearest.x, nearest.y, nearest.heading);
}

/** Return a resting car on the start line. */
export const startOf = ({ track, road }) => placeCar(road, ...track.centerline[0]);

/**
 * Drive for one tick. Return the new `state`, how many corners are off the road, and in `crash` the state in
 * which the car hit a wall, or null. After a crash it stands on the road again.
 */
export function drive({ track, road, car, dt, state, cornersOff: before }, action) {
  const { slope } = road.at(state.x, state.y);
  let next = stepCar(state, action, car, dt, before > 0, slope);
  const crash = hitsBarrier(track, next, car) ? next : null;
  if (crash !== null) next = placeCar(road, next.x, next.y);
  return { state: next, cornersOff: cornersOff(track, next, car), crash };
}
