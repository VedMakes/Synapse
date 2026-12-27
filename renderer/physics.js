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
export function stepCar(state, [steeringInput, pedalInput], car, dt, offTrack, slope = [0, 0]) {
  let { x, y, heading, speed: forward, lateral_velocity: sideways, yaw_rate: yawRate, steering_angle: steering } = state;
  const steeringCommand = clamp(steeringInput, -1, 1);
  const pedal = clamp(pedalInput, -1, 1);
  const surfaceGrip = offTrack ? car.runoff_grip_factor : 1;
  const surfaceDrag = offTrack ? car.runoff_drag_per_s : 0;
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

/** Return whether the car touches either ring or has its centre outside the band between them. */
function leaves(rings, { x, y, heading }, length, width) {
  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  const halfLength = 0.5 * length + EDGE_EPS_M;
  const halfWidth = 0.5 * width + EDGE_EPS_M;
  let enclosed = false;
  for (const ring of rings) {
    for (let i = 0; i < ring.length; i++) {
      const [ax, ay] = ring[i];
      const [bx, by] = ring[(i + 1) % ring.length];
      const dx = bx - ax;
      const dy = by - ay;
      if ((ay > y) !== (by > y) && (dx * (y - ay) - dy * (x - ax) > 0) === (dy > 0)) enclosed = !enclosed;

      const middleX = 0.5 * (ax + bx) - x;
      const middleY = 0.5 * (ay + by) - y;
      const along = middleX * cos + middleY * sin;
      const across = middleY * cos - middleX * sin;
      const halfAlong = 0.5 * (dx * cos + dy * sin);
      const halfAcross = 0.5 * (dy * cos - dx * sin);
      const reachAlong = Math.abs(halfAlong);
      const reachAcross = Math.abs(halfAcross);
      if (Math.abs(along) <= halfLength + reachAlong && Math.abs(across) <= halfWidth + reachAcross
        && Math.abs(along * halfAcross - across * halfAlong) <= halfLength * reachAcross + halfWidth * reachAlong) {
        return true;
      }
    }
  }
  return !enclosed;
}

export const isOffTrack = (track, state, car) => (
  leaves([track.left_boundary, track.right_boundary], state, car.length_m, car.width_m)
);
export const hitsBarrier = (track, state, car) => (
  leaves([track.barrier_left, track.barrier_right], state, car.length_m, car.width_m)
);
