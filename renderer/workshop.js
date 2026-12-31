/* The Workshop: a garage of drivers, a screen to design one, and a screen to watch it learn. */

import { MAX_SENSORS, SNAP, STYLES, WISHES, describeSensor, freeName, newSensor, parseAngles, sliderOf, styleOf, turnSensor, weightOf } from './design.js';
import { $, element, notify } from './page.js';
import { MEASURES, chartPoints, describeLap, describeSavedLap, describeTraining, fitTrack, isTraining, millions, problemIn, ticks } from './training.js';

const GAME_ORIGIN = 'http://localhost:8770';
const GAME_WAIT_MS = 15000;
const POLL_MS = 1000;
const MORE_STEPS = 1000000;
const NOTICE_S = 8;
const SCREENS = ['garage', 'design', 'driver'];
const NUMBERS = ['steps', 'teacher_rounds', 'n_envs', 'rollout_length', 'seed'];
const TEXTS = ['processor', 'model', 'hparams', 'config'];

async function api(path, form) {
  const options = form && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(form) };
  const response = await fetch(`api/${path}`, options);
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

const about = (run) => `output_dir=${encodeURIComponent(run.path)}`;

function svg(tag, attributes, text = '') {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

function button(text, action, className = '') {
  const node = element('button', className, text);
  node.type = 'button';
  node.addEventListener('click', () => attempt(node, action));
  return node;
}

/** Run what a button does. The button waits for it, and a problem is shown. */
async function attempt(node, action) {
  node.disabled = true;
  try {
    await action();
  } catch (error) {
    notify(error.message, NOTICE_S);
  } finally {
    node.disabled = false;
  }
}

let runs = [];
let status = await api('status');
const [maps, defaults] = await Promise.all([api('maps'), api('defaults')]);

/* What can be done with a driver, in the garage and on its own screen. */

const open = (run) => { location.hash = `#driver/${run.name}`; };

async function trainFurther(run, steps) {
  await api('extend', { output_dir: run.path, steps });
  await refresh();
  open(run);
}

async function race(run) {
  // The browser only allows a new window right after the click, so it opens before the driver is packed.
  const game = window.open(`${GAME_ORIGIN}/solo.html`);
  if (game === null) throw new Error('The browser blocked the game. Allow pop-ups for this page and try again.');
  const ready = new Promise((resolve, reject) => {
    const listen = ({ source, origin, data }) => {
      if (source !== game || origin !== GAME_ORIGIN || data !== 'synapse-ready') return;
      window.removeEventListener('message', listen);
      resolve();
    };
    window.addEventListener('message', listen);
    setTimeout(() => {
      window.removeEventListener('message', listen);
      reject(new Error('The game did not answer. Start it with: .venv/bin/python tools/arena.py serve'));
    }, GAME_WAIT_MS);
  });
  try {
    const [{ submission_dir: directory, files }] = await Promise.all([api('submission', { output_dir: run.path }), ready]);
    const modelFiles = await Promise.all(files.map(async (name) => {
      const response = await fetch(`api/submission/${name}?dir=${encodeURIComponent(directory)}`);
      if (!response.ok) throw new Error((await response.json()).error);
      return new File([await response.blob()], name);
    }));
    game.postMessage({ modelFiles }, GAME_ORIGIN);
  } catch (error) {
    game.close();
    throw error;
  }
}

function actionsOf(run) {
  if (run.design === null) return [];
  const actions = [];
  if (!status.running) {
    const unfinished = run.steps < run.budget_steps;
    actions.push(unfinished
      ? button('Continue training', () => trainFurther(run, 0))
      : button('Train more', () => trainFurther(run, MORE_STEPS)));
  }
  actions.push(button('Copy', () => { location.hash = `#design/${run.name}`; }));
  if (run.steps > 0 && !isTraining(status, run)) actions.push(button('Race', () => race(run), 'primary'));
  return actions;
}

/* Garage */

function lapList(run) {
  const list = element('ul', '', '');
  for (const { id, display_name: name } of maps) {
    const line = element('li', '', '');
    line.append(element('span', 'name', name), element('span', 'detail', run.laps[id] ? describeLap(run.laps[id]) : 'no lap yet'));
    list.append(line);
  }
  return list;
}

function drawGarage() {
  const cards = runs.map((run) => {
    const card = element('article', isTraining(status, run) ? 'card training' : 'card', '');
    const title = element('h3', '', '');
    const link = element('a', '', run.name);
    link.href = `#driver/${run.name}`;
    title.append(link);
    const row = element('div', 'row', '');
    row.append(...actionsOf(run));
    const note = run.design === null ? 'Made with an older Workshop, so it cannot race or train.' : describeTraining(run, status).text;
    card.append(title, element('p', 'help', note), lapList(run), row);
    return card;
  });
  const create = element('a', 'card new', '');
  create.href = '#design';
  create.append(element('strong', '', '+ New driver'), element('span', 'help', 'About six minutes from nothing to its first laps.'));
  $('cards').replaceChildren(create, ...cards);
}

/* Design */

const EYE = { x: 170, y: 172, reach: 140 };
let angles = [];
let weights = {};
let chosen = 0;
let dragged = null;

const radians = (degrees) => (degrees * Math.PI) / 180;
const eyePicture = svg('svg', { viewBox: '0 0 340 210', role: 'group', 'aria-label': 'Sensors around the car' });
$('sensors').append(eyePicture);

function drawSensors() {
  const focused = eyePicture.contains(document.activeElement);
  eyePicture.replaceChildren(svg('path', { d: `M${EYE.x - EYE.reach},${EYE.y}a${EYE.reach},${EYE.reach} 0 0 1 ${2 * EYE.reach},0`, class: 'arc' }));
  const handles = angles.map((angle, index) => {
    const [x, y] = [EYE.x - EYE.reach * Math.sin(radians(angle)), EYE.y - EYE.reach * Math.cos(radians(angle))];
    const name = index === chosen ? 'sensor chosen' : 'sensor';
    const handle = svg('g', {
      class: angle === 0 ? `${name} fixed` : name, tabindex: 0, role: 'slider', 'data-index': index,
      'aria-label': 'Sensor', 'aria-valuemin': -90, 'aria-valuemax': 90, 'aria-valuenow': angle, 'aria-valuetext': describeSensor(angle),
    });
    handle.append(svg('line', { x1: EYE.x, y1: EYE.y, x2: x, y2: y }), svg('circle', { cx: x, cy: y, r: 20, class: 'target' }), svg('circle', { cx: x, cy: y, r: 8 }));
    return handle;
  });
  const car = svg('path', { d: `M${EYE.x - 3},${EYE.y - 22}h6l3,16h6v26h-24v-26h6z`, class: 'car' });
  eyePicture.append(...handles, car);
  if (focused) handles[chosen].focus();
  $('sensor-text').textContent = `${angles.length} of up to ${MAX_SENSORS} sensors. Chosen: ${describeSensor(angles[chosen]).toLowerCase()}.`;
  $('add-sensor').disabled = angles.length === MAX_SENSORS;
  $('remove-sensor').disabled = angles[chosen] === 0;
  $('angles').value = angles.join(', ');
  $('angles').setCustomValidity('');
}

eyePicture.addEventListener('pointerdown', (event) => {
  const handle = event.target.closest('.sensor');
  if (handle === null) return;
  event.preventDefault();
  chosen = Number(handle.dataset.index);
  dragged = chosen;
  eyePicture.setPointerCapture(event.pointerId);
  drawSensors();
});
eyePicture.addEventListener('pointermove', (event) => {
  if (dragged === null) return;
  const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(eyePicture.getScreenCTM().inverse());
  angles[dragged] = turnSensor(angles, dragged, (Math.atan2(EYE.x - x, EYE.y - y) * 180) / Math.PI);
  drawSensors();
});
for (const end of ['pointerup', 'pointercancel']) eyePicture.addEventListener(end, () => { dragged = null; });
eyePicture.addEventListener('focusin', ({ target }) => {
  const index = Number(target.closest('.sensor').dataset.index);
  if (index === chosen) return;
  chosen = index;
  drawSensors();
});
eyePicture.addEventListener('keydown', (event) => {
  const side = { ArrowLeft: 1, ArrowRight: -1 }[event.key];
  if (side === undefined) return;
  event.preventDefault();
  const from = angles[chosen];
  // Places that are taken by other sensors are jumped over.
  for (let turn = SNAP; angles[chosen] === from && Math.abs(from + side * turn) <= 90; turn += SNAP) {
    const angle = turnSensor(angles, chosen, from + side * turn);
    if (Math.sign(angle - from) === side) angles[chosen] = angle;
  }
  drawSensors();
});
$('add-sensor').addEventListener('click', () => {
  angles.push(newSensor(angles));
  chosen = angles.length - 1;
  drawSensors();
});
$('remove-sensor').addEventListener('click', () => {
  angles.splice(chosen, 1);
  chosen = angles.indexOf(0);
  drawSensors();
});
$('angles').addEventListener('change', () => {
  try {
    angles = parseAngles($('angles').value);
    chosen = angles.indexOf(0);
    drawSensors();
  } catch (error) {
    $('angles').setCustomValidity(error.message);
    $('angles').reportValidity();
  }
});

const sliders = {};
const exact = {};
for (const [name, { text }] of Object.entries(WISHES)) {
  const [line, slider] = [element('label', 'wish', text), element('input', '', '')];
  Object.assign(slider, { type: 'range', min: 0, max: 100 });
  slider.addEventListener('input', () => {
    weights[name] = weightOf(name, slider.value);
    drawWishes();
  });
  line.append(slider);
  $('wishes').append(line);
  sliders[name] = slider;

  const [field, number] = [element('label', '', name), element('input', '', '')];
  Object.assign(number, { type: 'number', step: 'any', min: -100, max: 100, required: true });
  number.addEventListener('change', () => {
    if (!number.reportValidity()) return;
    weights[name] = number.valueAsNumber;
    drawWishes();
  });
  field.append(number);
  $('weights').append(field);
  exact[name] = number;
}
const styleButtons = Object.keys(STYLES).map((style) => {
  const node = element('button', '', style);
  node.type = 'button';
  node.addEventListener('click', () => {
    weights = { ...defaults.reward_weights, ...STYLES[style] };
    drawWishes();
  });
  return node;
});
$('styles').append(...styleButtons);

function drawWishes() {
  for (const name of Object.keys(WISHES)) {
    sliders[name].value = sliderOf(name, weights[name]);
    exact[name].value = weights[name];
  }
  const style = styleOf(weights, defaults.reward_weights);
  for (const node of styleButtons) node.setAttribute('aria-pressed', node.textContent === style);
}

/** Fill the design screen, from the driver that is copied or from the defaults. */
/** Offer the built-in teacher and the player's saved laps for every track. */
async function drawTeachers(picked) {
  const laps = await api('laps');
  $('teachers').replaceChildren(...maps.map(({ id, display_name: name }) => {
    const choice = element('select', '');
    choice.append(new Option('Built-in teacher', ''));
    for (const lap of laps.filter(({ track }) => track === id)) choice.append(new Option(describeSavedLap(lap), lap.name));
    choice.value = laps.find((lap) => lap.track === id && picked.includes(lap.name))?.name ?? '';
    const label = element('label', '', `${name} `);
    label.append(choice);
    return label;
  }));
}

function openDesign(source) {
  $('design').reset();
  const design = source?.design ?? {};
  for (const name of [...NUMBERS, ...TEXTS]) if (design[name] !== undefined) $(name).value = design[name];
  angles = [...(design.ray_angles_deg ?? defaults.ray_angles_deg)];
  weights = { ...(design.reward_weights ?? defaults.reward_weights) };
  chosen = angles.indexOf(0);
  $('name').value = freeName(source?.name ?? 'driver-1', runs.map(({ name }) => name));
  $('design-output').hidden = true;
  drawSensors();
  drawWishes();
  drawTeachers(design.teacher_laps ?? []).catch((error) => notify(error.message));
}

function designForm() {
  return {
    output_dir: `artifacts/runs/${$('name').value}`,
    ray_angles_deg: angles,
    reward_weights: weights,
    teacher_laps: [...$('teachers').querySelectorAll('select')].map(({ value }) => value).filter(Boolean),
    ...Object.fromEntries(NUMBERS.map((name) => [name, $(name).valueAsNumber])),
    ...Object.fromEntries(TEXTS.map((name) => [name, $(name).value.trim()])),
  };
}

$('design').addEventListener('submit', (event) => {
  event.preventDefault();
  attempt($('start'), async () => {
    const name = $('name').value;
    await api('start', designForm());
    await refresh();
    open({ name });
  });
});
// A mistake in a closed drawer must be seen.
$('design').addEventListener('invalid', ({ target }) => { target.closest('details')?.setAttribute('open', ''); }, true);

function showOutput(node, text) {
  node.textContent = text;
  node.hidden = false;
}
$('check-model').addEventListener('click', () => attempt($('check-model'), async () => {
  showOutput($('design-output'), JSON.stringify(await api('check-model', designForm()), null, 2));
}));
$('setup').addEventListener('click', () => attempt($('setup'), async () => {
  await api('setup', {});
  await refresh();
}));

/* Driver */

const MAP_SIZE = 200;
let measure = 'lap';
let progress = [];
let trackViews = [];

function buildTracks(run) {
  trackViews = maps.map(({ id, display_name: name, centerline }) => {
    const place = fitTrack(centerline, MAP_SIZE, 12);
    const picture = svg('svg', { viewBox: `0 0 ${MAP_SIZE} ${MAP_SIZE}`, role: 'img', 'aria-label': `Map of ${name}` });
    const cars = svg('g', { class: 'cars' });
    const line = centerline.map(([x, y]) => place(x, y).map((value) => value.toFixed(1))).join('L');
    picture.append(svg('path', { d: `M${line}Z`, class: 'road' }), cars);
    const text = element('p', 'help', '');
    const watch = element('a', 'button', 'Watch its best lap');
    watch.href = `lap.html?${new URLSearchParams({ driver: run.name, track: id })}`;
    const card = element('article', 'card', '');
    card.append(element('h3', '', name), picture, text, watch);
    return { id, place, cars, text, watch, card };
  });
  $('tracks').replaceChildren(...trackViews.map(({ card }) => card));
}

function drawTracks(run) {
  const positions = isTraining(status, run) ? status.metrics.training_position?.cars ?? [] : [];
  for (const { id, place, cars, text, watch } of trackViews) {
    const lap = run.laps[id];
    text.textContent = lap ? `Best lap: ${describeLap(lap)}` : 'No lap yet';
    watch.hidden = !lap;
    cars.replaceChildren(...positions.filter((car) => car.track_id === id).map(({ x, y }) => {
      const [cx, cy] = place(x, y);
      return svg('circle', { cx, cy, r: 4 });
    }));
  }
}

const CHART = { width: 800, height: 240, left: 64, right: 16, top: 12, bottom: 30 };

function drawChart() {
  for (const node of $('measures').children) node.setAttribute('aria-pressed', node.dataset.measure === measure);
  const points = chartPoints(progress, measure);
  if (points.length < 2) {
    $('chart').replaceChildren(element('p', 'help', 'The chart starts after a few updates of its training.'));
    return;
  }
  const { text, unit, most } = MEASURES[measure];
  const { width, height, left, right, top, bottom } = CHART;
  const levels = ticks(most ?? Math.max(...points.map(({ value }) => value)));
  const [first, last] = [points[0], points.at(-1)];
  const xOf = (steps) => left + ((steps - first.steps) / (last.steps - first.steps)) * (width - left - right);
  const yOf = (value) => height - bottom - (value / levels.at(-1)) * (height - top - bottom);
  const say = ({ steps, value }) => `${value.toFixed(0)}${unit} after ${millions(steps)} steps`;

  const picture = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `${text}: from ${say(first)} to ${say(last)}` });
  for (const level of levels) {
    picture.append(svg('line', { x1: left, x2: width - right, y1: yOf(level), y2: yOf(level), class: 'grid' }));
    picture.append(svg('text', { x: left - 8, y: yOf(level), class: 'level' }, `${level}${unit}`));
  }
  picture.append(svg('text', { x: left, y: height - 8 }, millions(first.steps)), svg('text', { x: width - right, y: height - 8, class: 'end' }, `${millions(last.steps)} steps`));
  picture.append(svg('path', { d: `M${points.map(({ steps, value }) => `${xOf(steps).toFixed(1)},${yOf(value).toFixed(1)}`).join('L')}`, class: 'line' }));

  const [cross, dot] = [svg('line', { y1: top, y2: height - bottom, class: 'cross' }), svg('circle', { r: 5, class: 'dot' })];
  const caption = element('p', 'help', `${text}: ${say(last)}`);
  const point = (at) => {
    for (const [name, value] of Object.entries({ x1: xOf(at.steps), x2: xOf(at.steps) })) cross.setAttribute(name, value);
    dot.setAttribute('cx', xOf(at.steps));
    dot.setAttribute('cy', yOf(at.value));
    caption.textContent = `${text}: ${say(at)}`;
  };
  point(last);
  picture.addEventListener('pointermove', (event) => {
    const { x } = new DOMPoint(event.clientX, event.clientY).matrixTransform(picture.getScreenCTM().inverse());
    point(points.reduce((best, next) => (Math.abs(xOf(next.steps) - x) < Math.abs(xOf(best.steps) - x) ? next : best)));
  });
  picture.addEventListener('pointerleave', () => point(last));
  picture.append(cross, dot);
  $('chart').replaceChildren(picture, caption);
}

for (const [name, { text }] of Object.entries(MEASURES)) {
  const node = element('button', '', text);
  node.type = 'button';
  node.dataset.measure = name;
  node.addEventListener('click', () => {
    measure = name;
    drawChart();
  });
  $('measures').append(node);
}

function drawDriver(run) {
  const { text, share } = describeTraining(run, status);
  const training = isTraining(status, run);
  $('driver-status').textContent = text;
  $('training-bar').hidden = !training;
  if (share === null) $('training-bar').removeAttribute('value'); // The browser then shows that something is going on.
  else $('training-bar').value = share;
  $('stop').hidden = !training;
  $('stop').disabled = status.state === 'stopping';
  $('evaluate').disabled = status.running || run.steps === 0;
  drawTracks(run);
  const ours = status.output_dir === run.path;
  $('log').textContent = ours ? status.lines.filter((line) => !line.startsWith('SYNAPSE_METRIC')).join('\n') : 'The log of its last training is gone.';
  const { rss_mb: memory } = status.resources;
  $('resources').textContent = training && memory !== undefined ? `Uses ${Math.round(memory)} MB of memory.` : '';
}

$('stop').addEventListener('click', () => attempt($('stop'), async () => {
  await api('stop', {});
  await refresh();
}));
$('evaluate').addEventListener('click', () => attempt($('evaluate'), async () => {
  showOutput($('evaluation'), 'Driving every track. This takes a while.');
  try {
    showOutput($('evaluation'), JSON.stringify(await api('evaluate-both', { output_dir: shownRun().path }), null, 2));
  } catch (error) {
    $('evaluation').hidden = true;
    throw error;
  }
}));

/* Screens */

const route = () => {
  const [screen, name = ''] = location.hash.slice(1).split('/');
  return { screen: SCREENS.includes(screen) ? screen : 'garage', name: decodeURIComponent(name) };
};
const shownRun = () => runs.find((run) => run.name === route().name);

/** Draw what changes while a driver trains. */
function draw() {
  const { screen } = route();
  const busy = runs.find((run) => isTraining(status, run));
  $('on-track').hidden = busy === undefined || (screen === 'driver' && busy === shownRun());
  if (busy !== undefined) {
    $('on-track').textContent = `${busy.name} is training`;
    $('on-track').href = `#driver/${busy.name}`;
  }
  $('start').disabled = status.running;
  if (status.kind === 'setup' && screen === 'design') showOutput($('design-output'), status.state === 'failed' ? problemIn(status) : status.lines.join('\n'));
  if (screen === 'driver') drawDriver(shownRun());
}

/** Draw what changes with every update of the training, and with every other screen. */
async function drawAll() {
  const run = shownRun();
  if (route().screen === 'garage') drawGarage();
  if (route().screen === 'driver') {
    $('driver-actions').replaceChildren(...actionsOf(run));
    progress = await api(`progress?${about(run)}`);
    if (run !== shownRun()) return; // Another screen was opened in the meantime.
    drawChart();
  }
  draw();
}

function openScreen() {
  const { screen, name } = route();
  if (screen === 'driver' && shownRun() === undefined) {
    location.replace('#garage');
    return;
  }
  for (const id of SCREENS) $(id).hidden = id !== screen;
  if (screen === 'design') openDesign(runs.find((run) => run.name === name));
  if (screen === 'driver') {
    const run = shownRun();
    $('driver-name').textContent = run.name;
    $('report').href = `api/report?${about(run)}`;
    $('evaluation').hidden = true;
    progress = [];
    buildTracks(run);
  }
  scrollTo(0, 0);
  drawAll().catch((error) => notify(error.message, NOTICE_S));
}

const stage = ({ state, output_dir: directory, running, metrics }) => [state, directory, running, metrics.budget_used].join();

async function refresh() {
  const before = stage(status);
  status = await api('status');
  if (stage(status) === before) {
    draw();
    return;
  }
  runs = await api('runs');
  await drawAll();
}

let lost = false;
async function poll() {
  try {
    await refresh();
    lost = false;
  } catch (error) {
    if (!lost) notify('The Workshop stopped answering. Start it again with: .venv/bin/python tools/participant_ui.py', 20);
    lost = true;
  }
  setTimeout(poll, POLL_MS);
}

runs = await api('runs');
addEventListener('hashchange', openScreen);
openScreen();
setTimeout(poll, POLL_MS);
