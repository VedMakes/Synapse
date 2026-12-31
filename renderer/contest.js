/* A race of the player's car against rivals: one lap from a standing start, everybody a ghost to the others. */

import * as THREE from 'three';
import { LIVERIES, buildCar, fadeCar, inLane, overlapFade, poseCar } from './car.js';
import { Gearbox } from './engine.js';
import { StartLights, Tower, numberRows, towerRow } from './hud.js';
import { Lap, frameOf } from './laps.js';
import { $ } from './page.js';
import { lapTime } from './playback.js';
import { disposeScene } from './scene.js';
import { trackMap } from './trackmap.js';

export const COUNTDOWN_S = 2.5;
const LEVEL_S = 0.05; // Cars closer than this keep their places.
const GRID_LANES = [-2, 2, -4, 4]; // The rivals start beside the player, who has the middle.
const SPREAD_S = 6; // Then they take this long to reach the line they really drove.
const COASTING_MPS2 = -1; // A rival that slows down more than this is off the throttle.
const VOICES = [0.94, 1.05, 1.1];

const lights = new StartLights();

/** Rivals ahead of the player have a minus: they were there earlier. */
const signed = (gap, digits) => `${gap < 0 ? '−' : '+'}${Math.abs(gap).toFixed(digits)}`;

export class Contest {
  /**
   * Race on the player's open track. `format` is that of recorded laps. A rival has a `name` and a `lap`;
   * a `shadow` is the player's own earlier lap, which makes no sound and is never solid or ranked.
   */
  constructor(player, format, rivals) {
    Object.assign(this, { player, format });
    this.rivals = rivals.map(({ name, lap, shadow = false }, i) => {
      const livery = LIVERIES[shadow ? 0 : i + 1];
      const row = towerRow(livery, name);
      row.classList.toggle('unranked', shadow);
      return { name, lap, shadow, livery, row, model: buildCar(livery, shadow ? 1 : i + 2) };
    });
    this.group = new THREE.Group();
    for (const { model } of this.rivals) this.group.add(model);
    player.stage.scene.add(this.group);
  }

  /** Line up for a start in `countdown` seconds. */
  restart(countdown = COUNTDOWN_S) {
    const { player } = this;
    this.countdown = countdown;
    this.mine = new Lap(player.road, this.format);
    for (const rival of this.rivals) Object.assign(rival, { gearbox: new Gearbox(), speed: 0 });
    this.who = player.automatic ? 'Your model' : 'You';
    this.row = towerRow(LIVERIES[0], this.who);
    this.row.classList.add('followed');
    this.tower = new Tower($('standing-list'), [this.row, ...this.rivals.map(({ row }) => row)], LEVEL_S);
    lights.hide();
    player.restart();
  }

  /** Show the running order instead of the results. */
  hideResults() {
    $('standings').hidden = false;
    $('panel').hidden = true;
  }

  leave() {
    lights.hide();
    this.player.stage.scene.remove(this.group);
    disposeScene(this.group);
  }

  get racing() {
    return this.mine.time === null && !this.mine.out;
  }

  /** Note the player's state at a tick, and return it as a frame. */
  record(state) {
    const frame = frameOf(state, this.format.fields);
    this.mine.push(frame);
    return frame;
  }

  /** The player has crossed the line. */
  finish(seconds) {
    this.record(this.player.state);
    this.mine.time = seconds;
    this.showResults();
  }

  /** Everyone's time. Those still driving have none yet. */
  showResults() {
    const { mine } = this;
    const entrants = [{ lap: mine, livery: LIVERIES[0], name: this.who, row: this.row }, ...this.rivals];
    const last = ({ lap }) => (lap.out ? Infinity : lap.time ?? Number.MAX_VALUE);
    const rows = entrants.sort((a, b) => last(a) - last(b)).map(({ lap, livery, name, row: { className } }) => {
      const row = towerRow(livery, name);
      row.className = className;
      let detail = 'Driving';
      if (lap.out) detail = 'Out';
      else if (lap.time !== null) detail = lap === mine || mine.out ? lapTime(lap.time) : signed(lap.time - mine.time, 2);
      row.querySelector('.detail').textContent = detail;
      return row;
    });
    numberRows(rows);
    const beatenBy = this.rivals.filter(({ lap, shadow }) => !shadow && lap.time !== null && !lap.out && lap.time < mine.time).length;
    $('panel-title').textContent = beatenBy === 0 ? `${this.who} won!` : `${this.who} finished P${beatenBy + 1}`;
    if (mine.out) $('panel-title').textContent = `${this.who} did not finish`;
    $('results').replaceChildren(...rows);
    this.showMap();
    $('standings').hidden = true;
    $('panel').hidden = false;
  }

  /** Show where the player was slower or faster than the best of the others. */
  showMap() {
    const { mine, player, rivals } = this;
    const [best] = rivals.filter(({ lap, shadow }) => !shadow && !lap.out && lap.time !== null)
      .sort((a, b) => a.lap.time - b.lap.time);
    const incidents = player.incidents.filter(({ tick }) => tick <= mine.frames.length);
    $('map').replaceChildren(...trackMap(player.road, mine, best, incidents));
  }

  /** Hold the cars until the lights go out, and return how much of `seconds` is left to drive. */
  countDown(seconds) {
    if (this.countdown <= 0) return seconds;
    this.countdown -= seconds;
    if (this.countdown <= COUNTDOWN_S) {
      const lit = lights.update(this.countdown / COUNTDOWN_S);
      if (lit !== null) this.player.speakers.scape?.beep(lit > 0 ? 440 : 880);
    }
    return Math.max(0, -this.countdown);
  }

  /** Place the rivals for this moment of the race, and return how the audible ones sound. */
  drawRivals(seconds) {
    const { time, pose, road } = this.player;
    const spread = Math.max(0, 1 - time / SPREAD_S);
    const heard = [];
    this.rivals.forEach((rival, i) => {
      const { lap, model, shadow } = rival;
      // Before its first state arrives, a rival waits on the start line.
      const state = lap.frames.length === 0 && !lap.out ? this.onTheLine() : lap.at(time);
      model.visible = state !== null;
      if (state === null) return;
      const car = inLane(state, GRID_LANES[i] * spread);
      poseCar(model, car, seconds, road);
      fadeCar(model, shadow ? 1 : overlapFade(car, pose));
      if (shadow) return;
      const pedal = car.speed - rival.speed < COASTING_MPS2 * seconds ? 0 : 1;
      rival.speed = car.speed;
      heard.push({ ...car, voice: VOICES[i], engine: rival.gearbox.update(car.speed, pedal, seconds) });
    });
    return heard;
  }

  onTheLine() {
    const { x, y, heading } = this.player.road.at(...this.player.track.centerline[0]);
    return { x, y, heading, speed: 0, steer: 0 };
  }

  /** List everyone by the time between them and the player. */
  showGaps() {
    const gaps = this.rivals.map(({ lap }) => lap.gapTo(this.mine));
    this.rivals.forEach(({ row }, i) => {
      row.querySelector('.detail').textContent = gaps[i] === Infinity ? 'Out' : signed(gaps[i], 1);
    });
    this.tower.update([0, ...gaps]);
    this.tower.showPlace($('place'), 0);
    $('clock').textContent = lapTime(this.player.lapSeconds);
  }

  draw(seconds) {
    const { player } = this;
    player.advance(this.countDown(seconds));
    player.draw(seconds, this.drawRivals(seconds));
    if (this.racing) this.showGaps();
  }
}
