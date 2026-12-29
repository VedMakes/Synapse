/* Blending between recorded or received states, and what a race's screen needs to know. No rendering. */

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
