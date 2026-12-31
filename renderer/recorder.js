/* Records what the player did in every state of a lap, as a lesson for a model. */

const STATE = ['x', 'y', 'heading', 'speed', 'lateral_velocity', 'yaw_rate', 'steering_angle'];

export class Recorder {
  constructor(track) {
    this.run = { track_hash: track.meta.content_hash, crashed: false, samples: [] };
  }

  /** Add the state the player saw and the [steering, pedal] they answered with. */
  add(state, action) {
    this.run.samples.push([...STATE.map((name) => state[name]), ...action]);
  }

  /** Mark the lap as one that hit a wall. */
  crash() {
    this.run.crashed = true;
  }

  get crashed() {
    return this.run.crashed;
  }

  /** Return the recording, for the given simulation settings. */
  export(config) {
    return { fields: [...STATE, 'steering', 'pedal'], tick_hz: config.tick_hz, car: config.car, runs: [this.run] };
  }
}
