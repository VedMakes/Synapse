/* Smooth playback of a live race stream. No rendering, no simulation. */

import { parseLiveMessage } from './live_source.js';

/** How far the picture trails the newest state: jitter buffer and countdown. */
export const DELAY_S = 3;

export const lerp = (a, b, t) => a + (b - a) * t;
export const lerpAngle = (a, b, t) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * t;

export const lapTime = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, '0')}`;

/** Distance along a closed centerline, accumulated from each car's first position. */
export class Progress {
  constructor(centerline) {
    this.points = centerline;
    this.at = [0];
    for (let i = 1; i <= centerline.length; i++) {
      const [ax, ay] = centerline[i - 1];
      const [bx, by] = centerline[i % centerline.length];
      this.at.push(this.at[i - 1] + Math.hypot(bx - ax, by - ay));
    }
    this.length = this.at.at(-1);
    this.cars = new Map();
  }

  update(id, x, y) {
    let nearest = 0;
    let best = Infinity;
    this.points.forEach(([px, py], i) => {
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < best) { best = d; nearest = i; }
    });
    const car = this.cars.get(id) ?? { s: this.at[nearest], total: 0 };
    let step = this.at[nearest] - car.s;
    step -= Math.round(step / this.length) * this.length;
    this.cars.set(id, { s: this.at[nearest], total: car.total + step });
    return car.total + step;
  }
}

export class Playback {
  constructor(hello) {
    this.cursor = parseLiveMessage(hello);
    this.hello = this.cursor.message;
    this.progress = new Progress(this.hello.track.centerline);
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
    return a.cars.map((car, i) => {
      const next = b.cars[i];
      return {
        ...car,
        x: lerp(car.x, next.x, t),
        y: lerp(car.y, next.y, t),
        heading: lerpAngle(car.heading, next.heading, t),
        speed: lerp(car.speed, next.speed, t),
        steer: lerp(car.steer, next.steer, t),
        distance: lerp(car.distance, next.distance, t),
      };
    });
  }
}
