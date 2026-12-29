/* SYNAPSE Arena: lobby and live race view. The page only draws what it receives. */

import * as THREE from 'three';
import { LIVERIES, buildCar, fadeCar, inLane, overlapFade, poseCar } from './car.js';
import { Chase } from './chase.js';
import { Gearbox } from './engine.js';
import { inTunnel } from './hearing.js';
import { cornersOff, rearSlide } from './physics.js';
import { Playback, isNight, lapTime } from './playback.js';
import { buildTrackScene, createStage, disposeScene } from './scene.js';
import { Speakers } from './sound.js';
import { SURROUNDINGS } from './surroundings.js';

const MODEL_FILES = ['manifest.json', 'model.onnx', 'training_contract.json'];
const VOICE_STEP = 0.05; // Between the pitches of two cars' engines, to tell them apart.

const $ = (id) => document.getElementById(id);
const stage = createStage($('view'));
const chase = new Chase(stage.camera, 6);
const speakers = new Speakers();

let socket = null;
let me = null;
let room = null;
let race = null;

// Lobby --------------------------------------------------------------------

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function swatch(index) {
  const node = element('span', 'swatch', '');
  node.style.background = LIVERIES[index].glow;
  return node;
}

let noticeTimer = 0;
function notify(text) {
  $('notice').textContent = text;
  $('notice').hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 6000);
}

const send = (message) => socket.send(JSON.stringify(message));

function outcome(result) {
  return result.lap_time_s === null ? `${Math.round(result.distance_m)} m` : lapTime(result.lap_time_s);
}

/** Show the panel that matches the current state. */
function render() {
  $('join').hidden = room !== null;
  $('room').hidden = room === null || race !== null;
  $('standings').hidden = race === null;
  if (race === null) $('countdown').hidden = true;
  if (room === null) return;

  const leader = room.players[0].id === me;
  const mine = room.players.find((player) => player.id === me);
  $('room-code').textContent = room.code;
  $('players').replaceChildren(...room.players.map((player) => {
    const item = document.createElement('li');
    item.append(
      element('span', 'name', player.id === me ? `${player.name} (you)` : player.name),
      element('span', 'detail', `${player.own_model ? 'own model' : 'house car'}, ${player.points} pts`),
    );
    return item;
  }));
  $('results').hidden = room.results.length === 0;
  $('result-list').replaceChildren(...room.results.map((result, place) => {
    const item = document.createElement('li');
    item.append(
      element('span', 'detail', `${place + 1}`),
      element('span', 'name', result.name),
      element('span', 'detail', `${outcome(result)}, +${result.points}`),
    );
    return item;
  }));
  $('model-status').textContent = mine.own_model
    ? 'Racing your own model.'
    : 'Racing a house car until you add an exported ONNX model.';
  $('model-clear').hidden = !mine.own_model;
  $('track').value = room.track;
  $('track').disabled = !leader || room.racing;
  $('start').disabled = !leader || room.racing || room.host_step_ms === null;
  if (room.racing) $('start').textContent = 'Preparing the race…';
  else if (leader) $('start').textContent = 'Start race';
  else $('start').textContent = `Waiting for ${room.players[0].name} to start`;
  $('host-status').textContent = room.host_step_ms === null
    ? 'No computer is offering to run races yet. Start one with: python tools/arena.py host'
    : `Race computer ready (${room.host_step_ms.toFixed(1)} ms per step).`;
}

function connect(join) {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  socket = new WebSocket(`${scheme}://${location.host}/arena/v1`);
  socket.addEventListener('open', () => send({ type: 'join', ...join }));
  socket.addEventListener('message', ({ data }) => receive(data));
  socket.addEventListener('close', () => {
    if (room !== null) notify('Disconnected from the arena.');
    socket = null;
    room = null;
    endRace();
  });
  socket.addEventListener('error', () => notify('Could not reach the arena.'));
}

function receive(raw) {
  const message = JSON.parse(raw);
  if (message.kind === 'synapse.live.hello') {
    beginRace(raw);
  } else if (message.kind) {
    race?.playback.push(raw);
  } else if (message.type === 'welcome') {
    me = message.player_id;
    $('track').replaceChildren(...Object.entries(message.tracks).map(([id, name]) => new Option(name, id)));
  } else if (message.type === 'room') {
    room = message;
    history.replaceState(null, '', `?room=${room.code}`);
    render();
  } else if (message.type === 'aborted') {
    notify(message.message);
    endRace();
  } else if (message.type === 'error') {
    notify(message.message);
    if (room === null) socket.close();
  }
}

async function readModel(files) {
  const byName = new Map([...files].map((file) => [file.name, file]));
  if (byName.size !== MODEL_FILES.length || MODEL_FILES.some((name) => !byName.has(name))) {
    throw new Error(`Select these three files together: ${MODEL_FILES.join(', ')}`);
  }
  const encode = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  const entries = MODEL_FILES.map(async (name) => [name, await encode(byName.get(name))]);
  return Object.fromEntries(await Promise.all(entries));
}

$('join-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (socket !== null) return;
  const name = $('name').value;
  localStorage.setItem('synapse-name', name);
  connect({ name, mode: event.submitter.value, room: $('code').value });
});
$('invite').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    $('invite').textContent = 'Copied';
    setTimeout(() => { $('invite').textContent = 'Copy invite link'; }, 1500);
  } catch {
    notify(`Share this link: ${location.href}`); // The clipboard needs HTTPS or localhost.
  }
});
$('model-files').addEventListener('change', async ({ target }) => {
  try {
    send({ type: 'model', package: await readModel(target.files) });
  } catch (error) {
    notify(error.message);
  }
  target.value = '';
});
$('model-clear').addEventListener('click', () => send({ type: 'model', package: null }));
$('track').addEventListener('change', ({ target }) => send({ type: 'track', track: target.value }));
$('start').addEventListener('click', () => send({ type: 'start' }));

// Race view ----------------------------------------------------------------

function beginRace(hello) {
  endRace();
  const playback = new Playback(hello);
  stage.setNight(isNight(playback.hello.run_id));
  const group = new THREE.Group();
  const { track } = playback.hello;
  const scenery = buildTrackScene(track);
  group.add(scenery);
  const cars = playback.hello.entrants.map((entrant, index) => {
    const model = buildCar(LIVERIES[index], index + 1);
    group.add(model);
    const button = document.createElement('button');
    const detail = element('span', 'detail', '');
    button.type = 'button';
    button.append(swatch(index), element('span', 'name', entrant.label), detail);
    button.addEventListener('click', () => { race.followed = index; });
    const row = document.createElement('li');
    row.append(button);
    return { model, button, detail, row, gearbox: new Gearbox(), status: 'running' };
  });
  stage.scene.add(group);
  const followed = playback.hello.entrants.findIndex((entrant) => entrant.participant_id === me);
  race = {
    playback, group, cars, followed: Math.max(followed, 0),
    stands: scenery.userData.stands, tunnels: SURROUNDINGS[track.meta.id]?.tunnels ?? [],
  };
  chase.reset();
  render();
}

function endRace() {
  if (race !== null) {
    stage.scene.remove(race.group);
    disposeScene(race.group);
    race = null;
    speakers.scape?.silence();
  }
  render();
}

/** Play the race as heard from the followed car. */
function playRace(cars, seconds) {
  const { car: size, track } = race.playback.hello;
  const heard = cars.map((car, index) => {
    const { gearbox } = race.cars[index];
    const speed = car.status === 'running' ? car.speed : 0;
    const pedal = car.status === 'running' ? car.throttle_brake ?? 0 : 0;
    const engine = gearbox.update(speed, pedal, seconds);
    return { ...inLane(car, index, cars.length), speed, engine, voice: 1 + VOICE_STEP * (index - (cars.length - 1) / 2) };
  });
  const [car] = heard.splice(race.followed, 1);
  const running = car.status === 'running';
  speakers.scape?.update({
    car: { ...car, slide: running ? rearSlide(car, size) : 0, rough: cornersOff(track, cars[race.followed], size) / 4 },
    rivals: heard,
    stands: race.stands,
    indoors: inTunnel(race.tunnels, race.playback.road.at(car.x, car.y).s),
  });
  cars.forEach(({ status, speed }, index) => {
    if (status === 'dnf_crash' && race.cars[index].status !== status && index === race.followed) speakers.scape?.thud(speed);
    race.cars[index].status = status;
  });
}

function drawRace(seconds) {
  const cars = race.playback.advance(seconds);
  if (cars === null) return;
  const drawn = cars.map((car, index) => inLane(car, index, cars.length));
  cars.forEach((car, index) => {
    const { model, detail, button } = race.cars[index];
    const speed = car.status === 'running' ? car.speed : 0;
    poseCar(model, { ...drawn[index], speed }, seconds, race.playback.road);
    fadeCar(model, index === race.followed ? 0 : overlapFade(drawn[index], drawn[race.followed]));
    const states = { running: `${Math.round(car.speed * 3.6)} km/h`, finished: 'finished' };
    detail.textContent = states[car.status] ?? 'out';
    button.setAttribute('aria-pressed', String(index === race.followed));
  });

  const order = cars.map((_, index) => index).sort((a, b) => cars[b].distance - cars[a].distance);
  if (order.join() !== race.order) {
    race.order = order.join();
    $('standing-list').replaceChildren(...order.map((index) => race.cars[index].row));
  }
  $('clock').textContent = lapTime(Math.max(race.playback.time, 0));
  $('countdown').hidden = race.playback.time >= 0;
  $('countdown').textContent = Math.ceil(-race.playback.time);

  const target = race.cars[race.followed].model;
  const behind = new THREE.Vector3(0, 4.2, -11).applyEuler(target.rotation).add(target.position);
  chase.follow(behind, seconds);
  stage.camera.lookAt(target.position.x, target.position.y + 1.2, target.position.z);
  stage.followSun(target.position);
  playRace(cars, seconds);
  if (race.playback.finished) endRace();
}

addEventListener('keydown', ({ code, target }) => {
  if (code === 'KeyM' && !target.matches('input, select')) notify(speakers.toggle() ? 'Sound off' : 'Sound on');
});

stage.animate((seconds) => { if (race !== null) drawRace(seconds); });

$('name').value = localStorage.getItem('synapse-name') ?? '';
$('code').value = new URLSearchParams(location.search).get('room') ?? '';
render();
