/* A film crew for spectators: cuts between trackside cameras and cameras that ride along with a car. */

import { clamp } from './physics.js';
import { heightUnderRoof, indexAt } from './shapes.js';

const RIDE_S = 5.5;
const LEADS_S = [3.2, 2.4, 1.6]; // How long before the car a trackside camera stands, the best first.
const STAY = 1.7; // A trackside shot lasts this many times the lead, so it also shows the car leave.
const SLOW_MPS = 20;
const FROM_WALL_M = 1.2;
const TRACKSIDE_M = 2.2;
const HIGHEST_M = 12;
const CAR_M = 0.6; // Up to the part of a car that should be seen.
const FRAME_M = 11; // Height of the picture at the car, which a trackside camera zooms to keep.
const DEGREES = 180 / Math.PI;

// In metres from the car, as [left, up, ahead]. The camera drifts between two spots and looks at `aim`.
const RIDES = [
  { from: [-2.5, 1.1, 7], to: [2.5, 1.1, 7], aim: [0, 0.7, 0] },
  { from: [-14, 24, -18], to: [14, 24, -18], aim: [0, 0, 6], high: true },
  { from: [2.6, 0.8, -3.6], to: [2.2, 1.1, -2.8], aim: [0, 0.7, 9] },
  { from: [-6, 1.2, 3], to: [-6, 1.2, -3], aim: [0, 0.6, 0] },
];
const CHASE = { from: [0, 4.2, -11], to: [0, 4.2, -11], aim: [0, 1.2, 0], always: true };

/** Whether nothing of the closed lines `walls` is between two points. */
export function sees(walls, [ax, ay], [bx, by]) {
  const side = (px, py, qx, qy, x, y) => (qx - px) * (y - py) - (qy - py) * (x - px) > 0;
  return walls.every((wall) => wall.every(([px, py], i) => {
    const [qx, qy] = wall[(i + 1) % wall.length];
    return side(ax, ay, bx, by, px, py) === side(ax, ay, bx, by, qx, qy)
      || side(px, py, qx, qy, ax, ay) === side(px, py, qx, qy, bx, by);
  }));
}

/**
 * Return how high above the ground at `to` a camera must be to see a car all the way from `from`, over any crest.
 * Both are distances along the lap.
 */
export function heightOverCrests(track, from, to) {
  const ground = (s) => track.height[indexAt(track, s)];
  const step = track.L / track.centerline.length;
  let needed = TRACKSIDE_M;
  for (let car = from; car < to; car += 5 * step) {
    const eye = ground(car) + CAR_M;
    for (let s = car + step; s < to; s += step) {
      needed = Math.max(needed, eye + (ground(s) - eye) * ((to - car) / (s - car)) - ground(to));
    }
  }
  return needed;
}

/** Return a spot `{ x, y, height, seconds }` beside the road that a car at `s` will pass in full view, or null. */
export function tracksideSpot(track, tunnels, s, speed, random = Math.random) {
  const walls = [track.barrier_left, track.barrier_right];
  if (random() < 0.5) walls.reverse();
  for (const lead of LEADS_S) {
    const ahead = lead * Math.max(speed, SLOW_MPS);
    const index = indexAt(track, s + ahead);
    const [roadX, roadY] = track.centerline[index];
    const height = heightOverCrests(track, s, s + ahead);
    if (height > heightUnderRoof(HIGHEST_M, tunnels, track.s[index])) continue;
    for (const wall of walls) {
      const [x, y] = wall[index];
      const inwards = FROM_WALL_M / Math.hypot(roadX - x, roadY - y);
      const spot = [x + (roadX - x) * inwards, y + (roadY - y) * inwards];
      const inView = [0, 0.35, 0.7, 1].every((part) => sees(walls, spot, track.centerline[indexAt(track, s + part * ahead)]));
      if (inView) return { x: spot[0], y: spot[1], height: track.height[index] + height, seconds: STAY * lead };
    }
  }
  return null;
}

export class Director {
  constructor(camera, track, road, tunnels) {
    Object.assign(this, { camera, track, road, tunnels, walls: [track.barrier_left, track.barrier_right], fov: camera.fov, rides: 0 });
    this.cut();
  }

  /** Whether the camera stands beside the track. */
  get still() {
    return this.shot?.spot !== undefined;
  }

  /** End the shot. */
  cut() {
    this.shot = null;
  }

  /** Give the camera back as it was. */
  leave() {
    this.cut();
    this.zoom(this.fov);
  }

  zoom(fov) {
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  /** Point the camera at the car for this shot. Return whether the car is in view. */
  frame({ spot, ride }, model) {
    const { camera } = this;
    const { position } = model;
    if (spot) {
      camera.position.set(spot.x, spot.height, -spot.y);
      camera.lookAt(position.x, position.y + 0.8, position.z);
      this.zoom(clamp(2 * Math.atan(FRAME_M / 2 / camera.position.distanceTo(position)) * DEGREES, 8, this.fov));
    } else {
      const drift = this.time / RIDE_S;
      model.localToWorld(camera.position.fromArray(ride.from.map((value, i) => value + (ride.to[i] - value) * drift)));
      camera.lookAt(model.localToWorld(position.clone().fromArray(ride.aim)));
      this.zoom(this.fov);
      if (ride.always) return true;
      const height = ride.from[1];
      if (ride.high) return heightUnderRoof(height, this.tunnels, this.road.at(position.x, -position.z).s) === height;
    }
    return sees(this.walls, [camera.position.x, -camera.position.z], [position.x, -position.z]);
  }

  /** Film a car, and cut to another shot when this one is over or loses the car. */
  film(model, speed, seconds) {
    this.time += seconds;
    if (this.shot !== null && this.time < this.shot.seconds && this.frame(this.shot, model)) return;
    const spot = this.still ? null : tracksideSpot(this.track, this.tunnels, this.road.at(model.position.x, -model.position.z).s, speed);
    const rides = RIDES.map((_, i) => ({ ride: RIDES[(this.rides + i) % RIDES.length], seconds: RIDE_S }));
    this.time = 0;
    this.shot = [...(spot ? [{ spot, seconds: spot.seconds }] : []), ...rides, { ride: CHASE, seconds: RIDE_S }]
      .find((shot) => this.frame(shot, model));
    if (!this.still) this.rides = RIDES.indexOf(this.shot.ride) + 1;
  }
}
