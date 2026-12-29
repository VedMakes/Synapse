/* What the race pages show over the picture: a timing tower, start lights and a dashboard. */

import { REDLINE_RPM } from './engine.js';
import { element } from './page.js';

const LIGHTS = 5;
const MOVE_MS = 450;
const GAINED = '#1fae5a';
const LOST = '#c8322b';

/** Animate an element, unless the player has asked their system for less motion. */
function animate(node, keyframes, options) {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return null;
  return node.animate(keyframes, { duration: MOVE_MS, easing: 'cubic-bezier(0.2, 0.9, 0.3, 1.15)', ...options });
}

/** Change a text with a bump, so that the change is noticed. */
function bump(node, text) {
  if (node.textContent === text) return;
  node.textContent = text;
  animate(node, [{ transform: 'scale(1.45)' }, { transform: 'none' }]);
}

/**
 * Return `order`, a list of indices, sorted by their `values`, smallest first. Neighbours only swap when their
 * values differ by more than `margin`, so cars side by side do not flicker.
 */
export function settle(order, values, margin) {
  const settled = [...order];
  for (let end = settled.length; end > 1; end--) {
    for (let i = 1; i < end; i++) {
      const [a, b] = [settled[i - 1], settled[i]];
      if (values[a] > values[b] + margin) [settled[i - 1], settled[i]] = [b, a];
    }
  }
  return settled;
}

/** Return the cells of one car's line: place, colour, name and a detail to fill in. */
export function towerCells(livery, name) {
  const colour = element('span', 'colour', '');
  colour.style.background = livery.glow;
  return [element('span', 'place', ''), colour, element('span', 'name', name), element('span', 'detail', '')];
}

/** Return a line for a list of cars. */
export function towerRow(livery, name) {
  const row = document.createElement('li');
  row.append(...towerCells(livery, name));
  return row;
}

/** Number the lines from first to last, without the ones that only keep company. */
export function numberRows(rows) {
  let place = 0;
  for (const row of rows) row.querySelector('.place').textContent = row.classList.contains('unranked') ? '' : (place += 1);
}

/** The running order. Lines slide to their new places and flash when they gain or lose one. */
export class Tower {
  /** Show `rows` in `list`. Cars whose values are within `margin` count as level. */
  constructor(list, rows, margin) {
    Object.assign(this, { list, rows, margin, order: rows.map((_, index) => index), moves: new Map() });
    this.show();
  }

  show() {
    const rows = this.order.map((index) => this.rows[index]);
    this.list.replaceChildren(...rows);
    numberRows(rows);
  }

  /** Reorder the cars by their values, smallest first. */
  update(values) {
    const before = this.order;
    this.order = settle(before, values, this.margin);
    if (this.order.every((index, place) => index === before[place])) return;
    const tops = this.rows.map((row) => row.getBoundingClientRect().top);
    this.show();
    this.rows.forEach((row, index) => {
      const gained = before.indexOf(index) - this.order.indexOf(index);
      if (gained === 0) return;
      this.moves.get(row)?.cancel();
      const from = tops[index] - row.getBoundingClientRect().top;
      this.moves.set(row, animate(row, [{ transform: `translateY(${from}px)` }, { transform: 'none' }]));
      animate(row, { backgroundColor: [gained > 0 ? GAINED : LOST, 'transparent'] }, { duration: 1200, easing: 'ease-in' });
    });
  }

  /** Show the place of one car in large. */
  showPlace(node, index) {
    bump(node, `P${this.rows[index].querySelector('.place').textContent}`);
  }
}

/** Five red lights that come on one by one. When they go out, the race is on. */
export class StartLights {
  constructor() {
    this.lamps = Array.from({ length: LIGHTS }, () => element('i', '', ''));
    this.node = element('div', 'lights', '');
    this.node.append(...this.lamps);
    this.go = element('p', 'go', 'GO!');
    this.go.hidden = true;
    document.body.append(this.node, this.go);
    this.hide();
  }

  hide() {
    this.lit = null;
    this.node.hidden = true;
  }

  /** Show how much of the wait is left, from 1 to 0. Return the number of lights when it changes, or else null. */
  update(left) {
    const lit = left > 0 ? Math.min(LIGHTS, Math.floor((1 - left) * LIGHTS) + 1) : 0;
    if (lit === this.lit) return null;
    const started = lit === 0 && this.lit !== null;
    this.lit = lit;
    this.node.hidden = lit === 0;
    this.lamps.forEach((lamp, i) => lamp.classList.toggle('on', i < lit));
    if (started) {
      this.go.hidden = false;
      setTimeout(() => { this.go.hidden = true; }, 900);
    }
    return lit;
  }
}

/** How a model steers and uses its pedals. */
class Controls {
  constructor() {
    this.bars = {};
    this.node = element('div', 'controls', '');
    for (const name of ['Steering', 'Throttle', 'Brake']) {
      const bar = element('span', `bar ${name.toLowerCase()}`, '');
      this.bars[name] = bar;
      this.node.append(element('span', '', name), bar);
    }
    this.node.append(element('p', '', 'Lines: distance to the edge. Dots: bends it knows of.'));
  }

  update({ steering, pedal }) {
    this.bars.Steering.style.setProperty('--from', Math.min(0.5, 0.5 - steering / 2));
    this.bars.Steering.style.setProperty('--to', Math.max(0.5, 0.5 - steering / 2)); // Left is positive.
    this.bars.Throttle.style.setProperty('--to', Math.max(0, pedal));
    this.bars.Brake.style.setProperty('--to', Math.max(0, -pedal));
  }
}

/** Speed, gear and revs, and the controls when a model has them. */
export class Dashboard {
  constructor() {
    this.gear = element('span', 'gear', '');
    this.speed = element('span', 'speed', '');
    this.revs = element('div', 'revs', '');
    this.warning = element('p', 'warning', 'Off track');
    this.node = element('div', 'dashboard', '');
    this.controls = new Controls();
    this.controls.node.hidden = true;
    this.node.append(this.warning, this.controls.node, this.revs, this.gear, this.speed, element('span', 'unit', 'km/h'));
    document.body.append(this.node);
  }

  update({ speed, gear, rpm, offTrack }) {
    bump(this.gear, String(gear));
    this.speed.textContent = Math.round(speed * 3.6);
    this.revs.style.setProperty('--revs', rpm / REDLINE_RPM);
    this.warning.hidden = !offTrack;
  }
}
