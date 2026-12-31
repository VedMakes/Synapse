/* A trained model in a car of its own, simulated in this page. */

import { drive, startOf } from './driving.js';
import { FRAME_FIELDS, Lap, frameOf } from './laps.js';

export class Opponent {
  /** `driver` answers a state with an action. The car is the standard one of the simulation's `config`. */
  constructor(name, driver, config) {
    Object.assign(this, { name, driver, car: config.car, dt: 1 / config.tick_hz });
    this.format = { tick_hz: config.tick_hz, fields: FRAME_FIELDS };
  }

  /** Line up on a track, with a new `lap` that goes on for as long as the car drives. */
  start(track, road) {
    Object.assign(this, { track, road, cornersOff: 0, lap: new Lap(road, this.format) });
    this.state = startOf(this);
    this.driver.rest();
  }

  tick() {
    this.lap.push(frameOf(this.state, FRAME_FIELDS));
    const { state, cornersOff, crash } = drive(this, this.driver.action(this.state, this));
    Object.assign(this, { state, cornersOff });
    if (crash !== null) this.driver.rest();
  }
}
