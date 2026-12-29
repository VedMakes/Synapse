/* Car physics and track edges for a car driven in the browser.
 *
 * A copy of step_car in racing_event/physics.py and of the edge rules in
 * racing_event/track.py. Change both together: tests/physics.test.cjs checks
 * that they agree. `car` is the "car" section of config/simulation.json.
 */

const MAX_SUBSTEP_S = 1 / 240;
const MIN_SLIP_SPEED_MPS = 3;
const TRACTION_SHARE = 0.8;
const FRONT_GRIP_SHARE = 0.47;
const FRONT_BRAKE_SHARE = 0.55;
const GRAVITY_MPS2 = 9.81;
const YAW_DAMPING_PER_S = 1.3;
const EDGE_EPS_M = 1e-9;

export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export const peakGrip = (car, speed) => car.peak_lateral_accel_mps2 + car.downforce_mps2_per_mps2 * speed ** 2;

export const carAt = (x, y, heading) => ({
  x, y, heading, speed: 0, lateral_velocity: 0, yaw_rate: 0, steering_angle: 0,
});

/** Advance one car by one tick and return its new state. */
export function stepCar(state, [steeringInput, pedalInput], car, dt, onGrass, slope = [0, 0]) {
  let { x, y, heading, speed: forward, lateral_velocity: sideways, yaw_rate: yawRate, steering_angle: steering } = state;
  const steeringCommand = clamp(steeringInput, -1, 1);
  const pedal = clamp(pedalInput, -1, 1);
  const surfaceGrip = onGrass ? car.runoff_grip_factor : 1;
  const surfaceDrag = onGrass ? car.runoff_drag_per_s : 0;
  const pull = -GRAVITY_MPS2 / Math.sqrt(1 + slope[0] ** 2 + slope[1] ** 2);
  const pullX = pull * slope[0];
  const pullY = pull * slope[1];
  const axle = 0.5 * car.wheelbase_m;
  const curve = 2 - (2 / Math.PI) * Math.asin(car.slide_grip_factor);
  const stiffness = Math.tan((0.5 * Math.PI) / curve) / car.peak_slip_rad;

  const steps = Math.ceil(dt / MAX_SUBSTEP_S - 1e-9);
  const h = dt / steps;
  for (let i = 0; i < steps; i++) {
    const turn = car.steering_rate_rad_s * h;
    steering += clamp(steeringCommand * car.max_steering_rad - steering, -turn, turn);

    const grip = surfaceGrip * peakGrip(car, forward);
    const frontGrip = FRONT_GRIP_SHARE * grip;
    const rearGrip = (1 - FRONT_GRIP_SHARE) * grip;
    const drive = Math.max(0, pedal) * car.max_accel_mps2 * Math.max(0, 1 - forward / car.max_speed_mps);
    const braking = Math.max(0, -pedal) * car.max_brake_mps2 * Math.min(1, forward);
    const frontPush = -Math.min(FRONT_BRAKE_SHARE * braking, TRACTION_SHARE * frontGrip);
    const rearPush = clamp(
      drive - (1 - FRONT_BRAKE_SHARE) * braking, -TRACTION_SHARE * rearGrip, TRACTION_SHARE * rearGrip,
    );

    const slipSpeed = Math.max(forward, MIN_SLIP_SPEED_MPS);
    const frontSlip = Math.atan((sideways + axle * yawRate - forward * Math.tan(steering)) / slipSpeed);
    const rearSlip = Math.atan((sideways - axle * yawRate) / slipSpeed);
    const side = (axleGrip, push, slip) => (
      -Math.sqrt(axleGrip ** 2 - push ** 2) * Math.sin(curve * Math.atan(stiffness * slip))
    );
    const frontSide = side(frontGrip, frontPush, frontSlip);
    const rearSide = side(rearGrip, rearPush, rearSlip);

    const cos = Math.cos(steering);
    const sin = Math.sin(steering);
    const pullForward = pullX * Math.cos(heading) + pullY * Math.sin(heading);
    const pullSideways = pullY * Math.cos(heading) - pullX * Math.sin(heading);
    const resistance = car.drag_mps2_per_mps2 * forward + surfaceDrag;
    const frontAcross = frontPush * sin + frontSide * cos;
    const forwardAccel = frontPush * cos - frontSide * sin + rearPush - resistance * forward
      + sideways * yawRate + pullForward;
    const sidewaysAccel = frontAcross + rearSide - surfaceDrag * sideways - forward * yawRate + pullSideways;
    const yawAccel = (frontAcross - rearSide) / axle - YAW_DAMPING_PER_S * yawRate;

    forward = clamp(forward + forwardAccel * h, 0, car.max_speed_mps);
    sideways += sidewaysAccel * h;
    yawRate += yawAccel * h;
    heading += yawRate * h;
    x += (forward * Math.cos(heading) - sideways * Math.sin(heading)) * h;
    y += (forward * Math.sin(heading) + sideways * Math.cos(heading)) * h;
  }
  return { x, y, heading, speed: forward, lateral_velocity: sideways, yaw_rate: yawRate, steering_angle: steering };
}

/** Return whether a point lies in the band between two rings. */
function isBetween(rings, x, y) {
  let enclosed = false;
  for (const ring of rings) {
    for (let i = 0; i < ring.length; i++) {
      const [ax, ay] = ring[i];
      const [bx, by] = ring[(i + 1) % ring.length];
      if ((ay > y) !== (by > y) && ((bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0) === (by > ay)) enclosed = !enclosed;
    }
  }
  return enclosed;
}

/** Return whether the car's outline touches a ring. */
function touches(ring, { x, y, heading }, length, width) {
  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  const halfLength = 0.5 * length + EDGE_EPS_M;
  const halfWidth = 0.5 * width + EDGE_EPS_M;
  return ring.some(([ax, ay], i) => {
    const [bx, by] = ring[(i + 1) % ring.length];
    const middleX = 0.5 * (ax + bx) - x;
    const middleY = 0.5 * (ay + by) - y;
    const along = middleX * cos + middleY * sin;
    const across = middleY * cos - middleX * sin;
    const halfAlong = 0.5 * ((bx - ax) * cos + (by - ay) * sin);
    const halfAcross = 0.5 * ((by - ay) * cos - (bx - ax) * sin);
    const reachAlong = Math.abs(halfAlong);
    const reachAcross = Math.abs(halfAcross);
    return Math.abs(along) <= halfLength + reachAlong && Math.abs(across) <= halfWidth + reachAcross
      && Math.abs(along * halfAcross - across * halfAlong) <= halfLength * reachAcross + halfWidth * reachAlong;
  });
}

/** Count the car's corners beyond the white lines: one is enough to feel the grass, all four are off track. */
export function cornersOff(track, { x, y, heading }, car) {
  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  return [[1, 1], [1, -1], [-1, -1], [-1, 1]].filter(([front, left]) => {
    const along = 0.5 * front * car.length_m;
    const across = 0.5 * left * car.width_m;
    return !isBetween([track.left_boundary, track.right_boundary], x + along * cos - across * sin, y + along * sin + across * cos);
  }).length;
}

/** How fast the rear wheels move sideways, in m/s. */
export const rearSlide = (state, car) => state.lateral_velocity - 0.5 * car.wheelbase_m * state.yaw_rate;

export function hitsBarrier(track, state, car) {
  const walls = [track.barrier_left, track.barrier_right];
  return walls.some((wall) => touches(wall, state, car.length_m, car.width_m)) || !isBetween(walls, state.x, state.y);
}

/** Return how deep two cars' bodies overlap, in metres: the shortest move that would part them, or 0. */
export function overlapDepth(a, b, length, width) {
  const [dx, dy] = [b.x - a.x, b.y - a.y];
  // Two rectangles are apart if they are apart along one of their sides.
  const depths = [a.heading, a.heading + Math.PI / 2, b.heading, b.heading + Math.PI / 2].map((axis) => {
    const reach = ({ heading }) => (
      (length * Math.abs(Math.cos(heading - axis)) + width * Math.abs(Math.sin(heading - axis))) / 2
    );
    return reach(a) + reach(b) - Math.abs(dx * Math.cos(axis) + dy * Math.sin(axis));
  });
  return Math.max(0, Math.min(...depths));
}
