/* Records what the player did in every state, as lessons for a model. */

const STATE = ['x', 'y', 'heading', 'speed', 'lateral_velocity', 'yaw_rate', 'steering_angle'];

export class Recorder {
  constructor() {
    this.runs = [];
    this.saved = true;
  }

  /** Begin an unbroken stretch of driving on a track. */
  start(track) {
    if (this.runs.at(-1)?.samples.length === 0) this.runs.pop();
    this.runs.push({ track_hash: track.meta.content_hash, crashed: false, samples: [] });
  }

  /** Add the state the player saw and the [steering, pedal] they answered with. */
  add(state, action) {
    this.runs.at(-1).samples.push([...STATE.map((name) => state[name]), ...action]);
    this.saved = false;
  }

  /** Mark the current run as one that ended in a wall. */
  crash() {
    this.runs.at(-1).crashed = true;
  }

  /** Whether the current run has hit a wall. */
  get crashed() {
    return this.runs.at(-1).crashed;
  }

  get ticks() {
    return this.runs.reduce((total, { samples }) => total + samples.length, 0);
  }

  /** Return everything recorded so far, for the given simulation settings. */
  export(config) {
    this.saved = true;
    return { fields: [...STATE, 'steering', 'pedal'], tick_hz: config.tick_hz, car: config.car, runs: this.runs };
  }
}
