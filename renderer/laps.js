/* Laps as lists of states, one per tick: recorded ones, and ones that are still being driven. */

import { Progress, lerpCar } from './playback.js';

const MAX_PROJECTION_S = 1; // A car that has sent nothing for longer than this stays where it is.

/** Return a driver's recorded state at a time since the start; it stays at the last one afterwards. */
export function lapAt({ tick_hz: tickHz, fields }, { frames }, seconds) {
  const at = Math.min(seconds * tickHz, frames.length - 1);
  const state = (index) => Object.fromEntries(fields.map((name, i) => [name, frames[index][i]]));
  return lerpCar(state(Math.floor(at)), state(Math.ceil(at)), at % 1);
}

/** Return where a car gets to in `seconds` if it keeps its speed and keeps turning by `turn` radians a second. */
function project(car, turn, seconds) {
  const heading = car.heading + turn * seconds;
  const travel = car.heading + 0.5 * turn * seconds;
  const distance = car.speed * seconds;
  return { ...car, heading, x: car.x + distance * Math.cos(travel), y: car.y + distance * Math.sin(travel) };
}

export class Lap {
  /**
   * `format` holds the `tick_hz` and `fields` of the frames. States of a car driven elsewhere arrive late:
   * they are shown `delay` seconds after they were driven, projected forward to the present.
   */
  constructor(road, format, { frames = [], lap_time_s: time = null, delay = 0 } = {}) {
    Object.assign(this, { format, time, delay, frames: [], distances: [], progress: new Progress(road), out: false });
    for (const frame of frames) this.push(frame);
  }

  /** Add the state of the next tick. */
  push(frame) {
    const [x, y] = ['x', 'y'].map((name) => frame[this.format.fields.indexOf(name)]);
    this.frames.push(frame);
    this.distances.push(this.progress.update('car', x, y));
  }

  /** Return the car at a time since the start, or null when it is not on the track. */
  at(seconds) {
    if (this.out || this.frames.length === 0 || (this.time !== null && seconds >= this.time)) return null;
    const step = 1 / this.format.tick_hz;
    const known = Math.max(0, Math.min(seconds - this.delay, (this.frames.length - 1) * step));
    const car = lapAt(this.format, this, known);
    const ahead = Math.min(seconds - known, MAX_PROJECTION_S);
    if (this.time !== null && this.delay === 0) return car;
    const { heading } = lapAt(this.format, this, Math.max(0, known - step));
    const turned = Math.atan2(Math.sin(car.heading - heading), Math.cos(car.heading - heading));
    return project(car, turned / step, ahead);
  }

  /** Return when the car first got as far as `distance`, or null if it has not yet. The end of the lap has its own time. */
  timeAt(distance) {
    const after = this.distances.findIndex((value) => value >= distance);
    if (after === 0) return 0;
    if (after === -1) return this.time;
    const [a, b] = [this.distances[after - 1], this.distances[after]];
    return (after - 1 + (distance - a) / (b - a)) / this.format.tick_hz;
  }

  /** Return the seconds from another car to this one at the place of the one behind; below 0 when this one is ahead. */
  gapTo(other) {
    if (this.out) return Infinity;
    if (this.frames.length === 0 || other.frames.length === 0) return 0;
    if (this.time !== null && other.time !== null) return this.time - other.time;
    const now = (lap) => lap.time ?? (lap.frames.length - 1) / lap.format.tick_hz;
    const there = this.timeAt(other.distances.at(-1));
    return there === null ? now(this) - other.timeAt(this.distances.at(-1)) : there - now(other);
  }
}
