/* A trained model at the wheel. It takes the keyboard's place in the player's car. */

import { clamp } from './physics.js';
import { sense } from './senses.js';

export class Autopilot {
  /** `policy` turns a model's inputs into [steering, pedal]. `config` is the simulation's. */
  constructor(policy, config) {
    Object.assign(this, { policy, config });
    this.rest();
  }

  /** Let go of the wheel and pedals. */
  rest() {
    this.steering = 0;
    this.pedal = 0;
  }

  /** Return the next [steering, pedal] action for a car in this state. */
  action(state, { track, road }) {
    const inputs = sense(track, road, this.config, state, [this.steering, this.pedal]);
    [this.steering, this.pedal] = this.policy(inputs).map((value) => clamp(value || 0, -1, 1));
    return [this.steering, this.pedal];
  }
}
