/* SYNAPSE Arena: lobby and live race view. The page only draws what it receives. */

import * as THREE from 'three';
import { Playback } from './playback.js';
import { buildF1CarModel, buildTrackScene, createStage } from './scene.js';

const COLORS = ['#ffd23f', '#e4572e', '#2e86ab', '#f4f6f8'];
const LANE_M = 1.3; // Ghosts share a start position, so draw them side by side.
const WHEEL_RADIUS_M = 0.34;
const MODEL_FILES = ['manifest.json', 'model.onnx', 'training_contract.json'];

const $ = (id) => document.getElementById(id);
const stage = createStage($('view'));
const clock = new THREE.Clock();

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
  node.style.background = COLORS[index];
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
const lapTime = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, '0')}`;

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
  const group = new THREE.Group();
  group.add(buildTrackScene(playback.hello.track));
  const cars = playback.hello.entrants.map((entrant, index) => {
    const model = buildF1CarModel(COLORS[index], '#17130a', String(index + 1));
    group.add(model);
    const button = document.createElement('button');
    const detail = element('span', 'detail', '');
    button.type = 'button';
    button.append(swatch(index), element('span', 'name', entrant.label), detail);
    button.addEventListener('click', () => { race.followed = index; });
    const row = document.createElement('li');
    row.append(button);
    return { model, button, detail, row };
  });
  stage.scene.add(group);
  const followed = playback.hello.entrants.findIndex((entrant) => entrant.participant_id === me);
  race = { playback, group, cars, followed: Math.max(followed, 0), placed: false };
  render();
}

function endRace() {
  if (race !== null) {
    stage.scene.remove(race.group);
    race.group.traverse((node) => {
      node.geometry?.dispose();
      for (const material of [node.material ?? []].flat()) {
        material.map?.dispose();
        material.dispose();
      }
    });
    race = null;
  }
  render();
}

function drawRace(seconds) {
  const cars = race.playback.advance(seconds);
  if (cars === null) return;
  cars.forEach((car, index) => {
    const { model, detail, button } = race.cars[index];
    const lane = (index - (cars.length - 1) / 2) * LANE_M;
    model.position.set(car.x - Math.sin(car.heading) * lane, 0, -(car.y + Math.cos(car.heading) * lane));
    model.rotation.y = car.heading + Math.PI / 2;
    for (const wheel of model.userData.frontWheels) wheel.rotation.y = car.steer * 0.7;
    if (car.status === 'running') {
      for (const wheel of model.userData.wheels) wheel.rotation.x += (car.speed / WHEEL_RADIUS_M) * seconds;
    }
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
  stage.camera.position.lerp(behind, race.placed ? 1 - Math.exp(-6 * seconds) : 1);
  stage.camera.lookAt(target.position.x, 1.2, target.position.z);
  race.placed = true;
  if (race.playback.finished) endRace();
}

stage.renderer.setAnimationLoop(() => {
  const seconds = clock.getDelta();
  if (race !== null) drawRace(seconds);
  stage.renderer.render(stage.scene, stage.camera);
});

$('name').value = localStorage.getItem('synapse-name') ?? '';
$('code').value = new URLSearchParams(location.search).get('room') ?? '';
render();
