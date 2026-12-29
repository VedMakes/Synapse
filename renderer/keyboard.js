/* Turns held keys into smooth pedals and steering. The car itself is the one models drive. */

import { clamp, peakGrip } from './physics.js';

const STEERING_PER_S = 5;
const PEDAL_PER_S = 6;
const CORNER_BRAKING = 0.45; // Share of the grip spent on braking while turning, so most is left for the turn.
const MIN_SPEED_MPS = 1;
const SELF_ALIGN = 0.6; // How far the wheels turn into a slide by themselves, as real ones do.

const BINDINGS = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
  ArrowUp: 'throttle', KeyW: 'throttle', ArrowDown: 'brake', KeyS: 'brake', Space: 'brake',
};

const approach = (value, target, step) => value + clamp(target - value, -step, step);

export class Keyboard {
  constructor() {
    this.held = new Set();
    this.release();
  }

  /** Record a key and return whether it is a driving key. */
  set(code, down) {
    if (!(code in BINDINGS)) return false;
    if (down) this.held.add(code);
    else this.held.delete(code);
    return true;
  }

  release() {
    this.held.clear();
    this.rest();
  }

  /** Let go of the wheel and pedals, though keys may still be held. */
  rest() {
    this.steering = 0;
    this.pedal = 0;
  }

  /** Return the next [steering, pedal] action for a car in this state. */
  action(state, { car, dt }) {
    const active = new Set([...this.held].map((code) => BINDINGS[code]));
    const turn = active.has('left') - active.has('right');
    // A held key keeps the front tyres at their best angle to the road moving under them, never beyond it.
    const speed = Math.max(state.speed, MIN_SPEED_MPS);
    const frontTravel = Math.atan2(state.lateral_velocity + 0.5 * car.wheelbase_m * state.yaw_rate, speed);
    const slide = Math.atan2(state.lateral_velocity, speed);
    const angle = turn ? frontTravel + turn * car.peak_slip_rad : SELF_ALIGN * slide;
    this.steering = approach(this.steering, clamp(angle / car.max_steering_rad, -1, 1), STEERING_PER_S * dt);
    // A key is all or nothing, so ease the brake in a turn as a foot would.
    const brake = turn ? Math.min(1, CORNER_BRAKING * peakGrip(car, state.speed) / car.max_brake_mps2) : 1;
    const pedal = active.has('brake') ? -brake : Number(active.has('throttle'));
    this.pedal = approach(this.pedal, pedal, PEDAL_PER_S * dt);
    return [this.steering, this.pedal];
  }
}
