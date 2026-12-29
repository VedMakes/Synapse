/* What a model is told about its car and the road: the browser's copy of racing_event/observation.py. */

import { clamp } from './physics.js';

const EPSILON = 1e-9;
const MAX_YAW_RATE = 5;
const CURVATURE_SCALE = 100;

/** Return how many numbers a model is given. */
export const senseCount = ({ ray_angles_deg: rays, lookahead_distances_m: bends }) => 10 + rays.length + bends.length;

/** Return the distance to the road's edge along each sensor, in metres. */
export function edgeDistances(track, sensors, { x, y, heading }) {
  const reach = sensors.ray_max_range_m;
  const rays = sensors.ray_angles_deg.map((degrees) => {
    const angle = heading + (degrees * Math.PI) / 180;
    return { x: Math.cos(angle), y: Math.sin(angle), distance: reach };
  });
  for (const edge of [track.left_boundary, track.right_boundary]) {
    edge.forEach(([ax, ay], i) => {
      const [bx, by] = edge[(i + 1) % edge.length];
      const [dx, dy, toX, toY] = [bx - ax, by - ay, ax - x, ay - y];
      if (Math.hypot(toX, toY) > reach + Math.hypot(dx, dy)) return;
      for (const ray of rays) {
        const scale = 1 / (ray.x * dy - ray.y * dx);
        const distance = (toX * dy - toY * dx) * scale;
        const along = (toX * ray.y - toY * ray.x) * scale;
        if (distance >= -EPSILON && along >= -EPSILON && along <= 1 + EPSILON) ray.distance = Math.min(ray.distance, Math.max(0, distance));
      }
    });
  }
  return rays.map(({ distance }) => distance);
}

/** Return how sharply the road bends at each distance ahead of `s`, from -1 (right) to 1 (left). */
export function bendsAhead(track, road, sensors, s) {
  return sensors.lookahead_distances_m.map((ahead) => clamp(road.along(s + ahead)(track.curvature) * CURVATURE_SCALE, -1, 1));
}

/** Return a model's inputs, in the order it was trained with. `last` is its previous [steering, pedal]. */
export function sense(track, road, { car, sensors }, state, last) {
  const place = road.at(state.x, state.y);
  const here = road.along(place.s);
  const [left, right] = [here(track.half_width_left), here(track.half_width_right)];
  const turned = state.heading - place.heading;
  const share = (value) => clamp(value / car.max_speed_mps, -1, 1);
  return Float32Array.from([
    clamp(share(state.speed), 0, 1),
    share(state.speed),
    share(state.lateral_velocity),
    clamp(state.yaw_rate / MAX_YAW_RATE, -1, 1),
    clamp(place.offset / (place.offset > 0 ? left : right), -1, 1),
    Math.atan2(Math.sin(turned), Math.cos(turned)) / Math.PI,
    ...last,
    state.steering_angle / car.max_steering_rad,
    ...edgeDistances(track, sensors, state).map((distance) => distance / sensors.ray_max_range_m),
    ...bendsAhead(track, road, sensors, place.s),
    clamp(Math.min(left, right) / (5 * car.width_m), 0, 1),
  ]);
}
