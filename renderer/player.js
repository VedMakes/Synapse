/* The player's car: driven from the keyboard or by a model, simulated in this page, seen and heard. */

import * as THREE from 'three';
import { LIVERIES, buildCar, poseCar } from './car.js';
import { Chase } from './chase.js';
import { Director } from './cinema.js';
import { Gearbox } from './engine.js';
import { inTunnel } from './hearing.js';
import { Dashboard } from './hud.js';
import { Keyboard } from './keyboard.js';
import { $, notify } from './page.js';
import { carAt, cornersOff, hitsBarrier, rearSlide, stepCar } from './physics.js';
import { Progress, lerp, lerpAngle } from './playback.js';
import { Road } from './road.js';
import { buildTrackScene, createStage, disposeScene, placeOnRoad } from './scene.js';
import { Sight } from './sight.js';
import { Speakers } from './sound.js';
import { SURROUNDINGS } from './surroundings.js';

const SKID_MARKS = 1500;
const SKID_SLIP_MPS = 2.5;

/** Put a resting car on the centerline at its nearest point to (x, y). */
function placeCar(road, x, y) {
  const nearest = road.at(x, y);
  return carAt(nearest.x, nearest.y, nearest.heading);
}

/** Return a camera as somebody who listens beside the track. */
function cameraEars(camera) {
  const facing = camera.getWorldDirection(new THREE.Vector3());
  const { position } = camera;
  return { x: position.x, y: -position.z, heading: Math.atan2(-facing.z, facing.x), speed: 0 };
}

export class Player {
  /**
   * `config` is the simulation's. `on` reacts to the drive: `tick(state, action)` before every step,
   * `wall()` after a crash, and `lap(seconds)` after every lap.
   */
  constructor(config, on) {
    this.car = { ...config.car };
    this.dt = 1 / config.tick_hz;
    this.on = on;
    this.stage = createStage($('view'));
    this.fov = this.stage.camera.fov;
    this.chase = new Chase(this.stage.camera, 9);
    this.keyboard = new Keyboard();
    this.driver = this.keyboard;
    this.cinematic = false;
    this.speakers = new Speakers();
    this.dashboard = new Dashboard();
    this.model = buildCar(LIVERIES[0], 1);
    this.skids = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(0.3, 0.9).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.45, depthWrite: false }),
      SKID_MARKS,
    );
    this.skids.frustumCulled = false;
    this.sight = null; // What a model that drives is told.
    this.stage.scene.add(this.model, this.skids);
    this.scenery = null;
    this.closeTrack();
  }

  setNight(night) {
    this.night = night;
    this.stage.setNight(night);
  }

  /** Build a track, by day or by night, and put the car on its start line. */
  openTrack(track) {
    this.closeTrack();
    this.track = track;
    this.road = new Road(track);
    this.tunnels = SURROUNDINGS[track.meta.id]?.tunnels ?? [];
    this.scenery = buildTrackScene(track);
    this.stage.scene.add(this.scenery);
    this.setNight(Math.random() < 0.5);
    this.model.visible = true;
    this.director = new Director(this.stage.camera, track, this.road, this.tunnels);
    this.showView();
    this.restart();
  }

  /** Leave the track, and leave the stage to others. */
  closeTrack() {
    if (this.scenery !== null) {
      this.stage.scene.remove(this.scenery);
      disposeScene(this.scenery);
      this.scenery = null;
    }
    this.model.visible = false;
    if (this.sight !== null) this.sight.visible = false;
    this.skids.count = 0;
    this.dashboard.node.hidden = true;
    this.dashboard.controls.node.hidden = true;
    document.body.classList.remove('cinematic');
    this.speakers.scape?.silence();
    this.stage.camera.fov = this.fov;
    this.stage.camera.updateProjectionMatrix();
  }

  /** Hand the car to the keyboard or to a model. */
  setDriver(driver) {
    this.driver = driver;
    driver.rest();
    if (!this.automatic) this.cinematic = false;
    this.sight?.remove();
    this.sight = this.automatic ? new Sight(this.stage.scene, this.model, driver.config.sensors) : null;
    if (this.scenery !== null) this.showView();
  }

  /** Whether a model drives. */
  get automatic() {
    return this.driver !== this.keyboard;
  }

  /** Switch between following the car and filming it. Whoever drives needs the first. */
  toggleCinematic() {
    if (!this.automatic || this.scenery === null) return;
    this.cinematic = !this.cinematic;
    this.showView();
  }

  showView() {
    const { automatic, cinematic } = this;
    document.body.classList.toggle('cinematic', cinematic);
    this.dashboard.node.hidden = cinematic;
    this.dashboard.controls.node.hidden = !automatic;
    if (automatic) this.sight.visible = !cinematic;
    this.director.leave();
    this.chase.reset();
  }

  restart() {
    this.state = placeCar(this.road, ...this.track.centerline[0]);
    this.previous = this.state;
    this.progress = new Progress(this.road);
    this.distance = this.progress.update('me', this.state.x, this.state.y);
    this.gearbox = new Gearbox();
    Object.assign(this, { ticks: 0, incidents: [], laps: 0, lapStart: 0, pending: 0, cornersOff: 0, marks: 0 });
    this.skids.count = 0;
    this.chase.reset();
    this.director.cut();
    this.driver.rest();
  }

  /** The time since the start at the moment the picture shows, between the last two ticks. */
  get time() {
    return Math.max(0, (this.ticks - 1) * this.dt + this.pending);
  }

  get lapSeconds() {
    return (this.ticks - this.lapStart) * this.dt;
  }

  advance(seconds) {
    this.pending += seconds;
    while (this.pending >= this.dt) {
      this.pending -= this.dt;
      this.tick();
    }
  }

  tick() {
    const { track, road, state, car, dt } = this;
    this.previous = state;
    const action = this.driver.action(state, this);
    this.on.tick?.(state, action);
    this.state = stepCar(state, action, car, dt, this.cornersOff > 0, road.at(state.x, state.y).slope);
    this.ticks += 1;
    if (hitsBarrier(track, this.state, car)) {
      notify('Into the wall!');
      this.speakers.scape?.thud(this.state.speed);
      this.note('wall');
      this.state = placeCar(road, this.state.x, this.state.y);
      this.previous = this.state;
      this.driver.rest();
      this.on.wall?.();
    }
    const off = cornersOff(track, this.state, car);
    if (off === 4 && this.cornersOff < 4) this.note('off');
    this.cornersOff = off;
    this.leaveSkids();

    this.distance = this.progress.update('me', this.state.x, this.state.y);
    const laps = Math.floor(this.distance / road.length);
    if (laps > this.laps) {
      this.laps = laps;
      const seconds = this.lapSeconds;
      this.lapStart = this.ticks;
      this.on.lap?.(seconds);
    }
  }

  /** Remember where something went wrong, for the map after the race. */
  note(kind) {
    this.incidents.push({ kind, x: this.state.x, y: this.state.y, tick: this.ticks });
  }

  leaveSkids() {
    const { car, skids, state: { x, y, heading, speed, lateral_velocity: sideways } } = this;
    const axle = 0.5 * car.wheelbase_m;
    if (Math.abs(rearSlide(this.state, car)) < SKID_SLIP_MPS) return;
    const placement = new THREE.Object3D();
    for (const side of [-0.8, 0.8]) {
      placeOnRoad(
        placement, this.road,
        x - axle * Math.cos(heading) - side * Math.sin(heading),
        y - axle * Math.sin(heading) + side * Math.cos(heading),
        heading + Math.atan2(sideways, speed),
      );
      placement.position.y += 0.05;
      placement.updateMatrix();
      skids.setMatrixAt(this.marks % SKID_MARKS, placement.matrix);
      this.marks += 1;
    }
    skids.count = Math.min(this.marks, SKID_MARKS);
    skids.instanceMatrix.needsUpdate = true;
  }

  /** Where the car is in the picture, between the last two ticks. */
  get pose() {
    const { previous: a, state: b } = this;
    const t = this.pending / this.dt;
    return {
      x: lerp(a.x, b.x, t),
      y: lerp(a.y, b.y, t),
      heading: lerpAngle(a.heading, b.heading, t),
      speed: lerp(a.speed, b.speed, t),
      steer: lerp(a.steering_angle, b.steering_angle, t),
      sideways: lerp(a.lateral_velocity, b.lateral_velocity, t),
    };
  }

  /** Show the car, follow it with the camera and play its sound among the `rivals`. */
  draw(seconds, rivals = []) {
    const { model, stage, pose } = this;
    const { x, y, heading, speed } = pose;
    poseCar(model, pose, seconds, this.road);
    if (this.sight?.visible) this.sight.update(this.track, this.road, pose);
    if (this.cinematic) this.director.film(model, speed, seconds);
    else this.followCar(pose, seconds);
    stage.followSun(model.position);

    const { gearbox } = this;
    const engine = gearbox.update(speed, this.driver.pedal, seconds);
    this.dashboard.update({ speed, gear: gearbox.gear, rpm: engine.rpm, offTrack: this.cornersOff === 4 });
    this.dashboard.controls.update(this.driver);
    const sound = { x, y, heading, speed, engine };
    const ears = this.cinematic && this.director.still
      ? { listener: cameraEars(stage.camera), rivals: [{ ...sound, voice: 1 }, ...rivals] }
      : { car: { ...sound, slide: rearSlide(this.state, this.car), rough: this.cornersOff / 4 }, rivals };
    this.speakers.scape?.update({
      ...ears,
      stands: this.scenery.userData.stands,
      indoors: inTunnel(this.tunnels, this.road.at(x, y).s),
    });
  }

  /** Move the camera behind the car. */
  followCar({ x, y, heading, speed, sideways }, seconds) {
    const { model, stage } = this;
    // Look where the car is going, so a slide shows the car's side.
    const travel = heading + 0.6 * Math.atan2(sideways, Math.max(speed, 5));
    const { slope: [climbX, climbY] } = this.road.at(x, y);
    const climb = climbX * Math.cos(travel) + climbY * Math.sin(travel);
    const behind = new THREE.Vector3(-Math.cos(travel) * 9, 3.6 - 9 * climb, Math.sin(travel) * 9).add(model.position);
    this.chase.follow(behind, seconds);
    stage.camera.lookAt(model.position.x, model.position.y + 1.3, model.position.z);
    stage.camera.fov = this.fov + 0.35 * speed;
    stage.camera.updateProjectionMatrix();
  }

  /** Drive with the keyboard. `shortcuts` maps more key codes to what they do on this page. */
  listen(shortcuts) {
    const actions = {
      KeyN: () => this.setNight(!this.night),
      KeyT: () => {
        const surroundings = this.scenery?.getObjectByName('scenery');
        if (!surroundings) return;
        surroundings.visible = !surroundings.visible;
      },
      KeyC: () => this.toggleCinematic(),
      KeyM: () => notify(this.speakers.toggle() ? 'Sound off' : 'Sound on'),
      ...shortcuts,
    };
    addEventListener('keydown', (event) => {
      if (event.target.matches('input, select, button, summary')) return;
      if (!event.repeat) actions[event.code]?.();
      if (this.keyboard.set(event.code, true)) event.preventDefault();
    });
    addEventListener('keyup', (event) => this.keyboard.set(event.code, false));
    addEventListener('blur', () => this.keyboard.release());
    // Hand the keys back to the car after a control has been used.
    addEventListener('change', () => document.activeElement.blur());
    addEventListener('click', ({ target }) => target.closest('button, summary')?.blur());
  }
}
