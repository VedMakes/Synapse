/* Laps as lists of states, one per tick: recorded ones, and ones that are still being driven. */

import { Progress, lerpCar } from './playback.js';

/** What a lap keeps of every state. The game server passes the same on. */
export const FRAME_FIELDS = ['x', 'y', 'heading', 'speed', 'steer'];

const MAX_PROJECTION_S = 1; // A car that has sent nothing for longer than this stays where it is.
const TREND_S = 0.1; // How far back a car's turning, sliding and braking are measured...
const TREND_LASTS_S = 0.25; // ...and how long its speed is expected to keep changing like that.
const GLIDE_S = 0.1; // How quickly a wrongly guessed car moves to its right place.

/** Return a driver's recorded state at a time since the start; it stays at the last one afterwards. */
export function lapAt({ tick_hz: tickHz, fields }, { frames }, seconds) {
  const at = Math.min(seconds * tickHz, frames.length - 1);
  const state = (index) => Object.fromEntries(fields.map((name, i) => [name, frames[index][i]]));
  return lerpCar(state(Math.floor(at)), state(Math.ceil(at)), at % 1);
}

/** Return a car's state as a frame with these `fields`. */
export function frameOf(state, fields) {
  const values = { ...state, steer: state.steering_angle };
  return fields.map((name) => Number(values[name].toFixed(3)));
}

const angleBetween = (from, to) => Math.atan2(Math.sin(to - from), Math.cos(to - from));

/** Return where a car gets to in `ahead` seconds if it goes on as it did in the `span` seconds since `before`. */
function project(before, car, span, ahead) {
  if (span <= 0 || ahead <= 0) return car;
  const turned = angleBetween(before.heading, car.heading);
  const moved = Math.atan2(car.y - before.y, car.x - before.x);
  // A sliding car does not go where it points. A standing one has no direction.
  const slide = Math.hypot(car.x - before.x, car.y - before.y) > span ? angleBetween(before.heading + turned / 2, moved) : 0;
  const lasts = Math.min(ahead, TREND_LASTS_S);
  const gained = Math.max(-car.speed, ((car.speed - before.speed) / span) * lasts);
  const distance = car.speed * ahead + gained * (ahead - lasts / 2);
  const heading = car.heading + (turned / span) * ahead;
  const travel = (car.heading + heading) / 2 + slide;
  return {
    ...car, heading, speed: car.speed + gained,
    x: car.x + distance * Math.cos(travel), y: car.y + distance * Math.sin(travel),
  };
}

export class Lap {
  /** `format` holds the `tick_hz` and `fields` of the frames. */
  constructor(road, format, { frames = [], lap_time_s: time = null } = {}) {
    Object.assign(this, { format, time, frames: [], distances: [], progress: new Progress(road), out: false });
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
    return this.place(seconds);
  }

  place(seconds) {
    return lapAt(this.format, this, seconds);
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

/**
 * The lap of a car driven elsewhere. Its states arrive late, so it is shown where it should be by now. When newer
 * states prove that wrong, the car glides to its right place instead of jumping there.
 */
export class LiveLap extends Lap {
  constructor(road, format) {
    super(road, format);
    Object.assign(this, { used: 0, shown: 0, error: { x: 0, y: 0, heading: 0 } });
  }

  /** Return where the car should be, going by its first `count` states. */
  guess(count, seconds) {
    const known = Math.max(0, Math.min(seconds, (count - 1) / this.format.tick_hz));
    const earlier = Math.max(0, known - TREND_S);
    const state = (time) => lapAt(this.format, this, time);
    return project(state(earlier), state(known), known - earlier, Math.min(seconds - known, MAX_PROJECTION_S));
  }

  place(seconds) {
    const { error, frames: { length }, used, shown } = this;
    const car = this.guess(length, seconds);
    if (used > 0 && used < length) {
      const wrong = this.guess(used, seconds);
      error.x += wrong.x - car.x;
      error.y += wrong.y - car.y;
      error.heading += angleBetween(car.heading, wrong.heading);
    }
    const left = Math.exp(-Math.max(0, seconds - shown) / GLIDE_S);
    for (const name of Object.keys(error)) error[name] *= left;
    Object.assign(this, { used: length, shown: seconds });
    return { ...car, x: car.x + error.x, y: car.y + error.y, heading: car.heading + error.heading };
  }
}
