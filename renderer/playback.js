/* Smooth playback of a live race stream. No rendering, no simulation. */

import { parseLiveMessage } from './live_source.js';
import { Road } from './road.js';

/** How far the picture trails the newest state: jitter buffer and countdown. */
export const DELAY_S = 3;

export const lerp = (a, b, t) => a + (b - a) * t;
export const lerpAngle = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;

/** Blend two states of one car. */
export const lerpCar = (a, b, t) => ({
  ...a,
  x: lerp(a.x, b.x, t),
  y: lerp(a.y, b.y, t),
  heading: lerpAngle(a.heading, b.heading, t),
  speed: lerp(a.speed, b.speed, t),
  steer: lerp(a.steer, b.steer, t),
});

export const lapTime = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, '0')}`;

/** Distance each car has covered along the road since its first position. */
export class Progress {
  constructor(road) {
    this.road = road;
    this.cars = new Map();
  }

  update(id, x, y) {
    const { s } = this.road.at(x, y);
    const car = this.cars.get(id) ?? { s, total: 0 };
    let step = s - car.s;
    step -= Math.round(step / this.road.length) * this.road.length;
    this.cars.set(id, { s, total: car.total + step });
    return car.total + step;
  }
}

/** Half of all races run at night. The run's id decides, so everyone watching sees the same sky. */
export function isNight(runId) {
  const sum = [...runId].reduce((total, character) => total + character.charCodeAt(0), 0);
  return sum % 2 === 1;
}

export class Playback {
  constructor(hello) {
    this.cursor = parseLiveMessage(hello);
    this.hello = this.cursor.message;
    this.road = new Road(this.hello.track);
    this.progress = new Progress(this.road);
    this.states = [];
    this.time = null;
    this.ended = false;
  }

  /** Accept the next raw message of this run. */
  push(raw) {
    const parsed = parseLiveMessage(raw, this.cursor);
    this.cursor = parsed;
    if (parsed.kind === 'synapse.live.end') {
      this.ended = true;
      return;
    }
    const state = parsed.message;
    for (const car of state.cars) car.distance = this.progress.update(car.participant_id, car.x, car.y);
    this.states.push(state);
    this.time ??= state.sim_time_s - DELAY_S;
  }

  get finished() {
    return this.ended && (this.time === null || this.time >= this.states.at(-1).sim_time_s);
  }

  /** Move the picture forward and return the cars at that moment. */
  advance(seconds) {
    if (this.time === null) return null;
    const newest = this.states.at(-1).sim_time_s;
    // Skip ahead after a pause (a hidden tab); wait when the stream stalls.
    this.time = Math.min(newest, Math.max(this.time + seconds, this.ended ? -Infinity : newest - 2 * DELAY_S));
    while (this.states.length > 1 && this.states[1].sim_time_s <= this.time) this.states.shift();
    const [a, b = a] = this.states;
    const span = b.sim_time_s - a.sim_time_s;
    const t = span > 0 ? Math.max(0, (this.time - a.sim_time_s) / span) : 0;
    return a.cars.map((car, i) => ({
      ...lerpCar(car, b.cars[i], t), distance: lerp(car.distance, b.cars[i].distance, t),
    }));
  }
}
