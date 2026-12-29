/* SYNAPSE Arena: the lobby, races that players drive, and the view of races between their models. */

import * as THREE from 'three';
import { LIVERIES, abreast, buildCar, fadeCar, inLane, overlapFade, poseCar } from './car.js';
import { Chase } from './chase.js';
import { Director } from './cinema.js';
import { Gearbox } from './engine.js';
import { Contest } from './contest.js';
import { StartLights, Tower, towerCells } from './hud.js';
import { inTunnel } from './hearing.js';
import { Lap, LiveLap } from './laps.js';
import { MODEL_FILES, modelFiles, openModel, setUpModelPicker } from './model.js';
import { cornersOff, rearSlide } from './physics.js';
import { $, element, notify } from './page.js';
import { DELAY_S, Playback, isNight, lapTime } from './playback.js';
import { Player, cameraEars } from './player.js';
import { Road } from './road.js';
import { buildTrackScene, disposeScene } from './scene.js';
import { SURROUNDINGS } from './surroundings.js';

const FRAME_FIELDS = ['x', 'y', 'heading', 'speed', 'steer']; // As the server passes them on.
const NOTICE_S = 6;
const LEVEL_M = 1; // Cars closer than this keep their places.
const MARK_M = 2; // Between the points where the leader's time is noted.
const VOICE_STEP = 0.05; // Between the pitches of two cars' engines, to tell them apart.

const game = await (await fetch('game.json')).json();
const player = new Player(game.config, {
  tick: (state) => { if (drive.contest.racing) send({ type: 'car', car: drive.contest.record(state) }); },
  lap: (seconds) => { if (drive.contest.racing) finishDrive(seconds); },
});
const { stage, speakers, dashboard } = player;
const chase = new Chase(stage.camera, 6);
const lights = new StartLights();

let socket = null;
let me = null;
let room = null;
let race = null; // Between models.
let drive = null; // Between players.
let cinematic = false;

// Lobby --------------------------------------------------------------------

const send = (message) => socket.send(JSON.stringify(message));

function outcome(result) {
  if (result.lap_time_s !== null) return lapTime(result.lap_time_s);
  return result.distance_m ? `${Math.round(result.distance_m)} m` : 'Out';
}

/** Show the panel that matches the current state. */
function render() {
  $('join').hidden = room !== null;
  $('room').hidden = room === null || race !== null || drive !== null;
  $('standings').hidden = race === null && !drive?.contest?.racing;
  $('cinematic').hidden = race === null && !player.automatic;
  $('race-help').hidden = race === null;
  $('drive-help').hidden = drive === null || player.automatic;
  $('retire').hidden = drive === null;
  if (room === null) return;

  const leader = room.players[0].id === me;
  const driving = room.mode === 'drive';
  const mine = room.players.find((player) => player.id === me);
  $('room-code').textContent = room.code;
  $('players').replaceChildren(...room.players.map((player) => {
    const item = document.createElement('li');
    item.append(
      element('span', 'name', player.id === me ? `${player.name} (you)` : player.name),
      element('span', 'detail', driving ? `${player.automatic ? 'model, ' : ''}${player.points} pts` : `${player.own_model ? 'own model' : 'house car'}, ${player.points} pts`),
    );
    return item;
  }));
  $('last-race').hidden = room.results.length === 0;
  $('last-results').replaceChildren(...room.results.map((result, place) => {
    const item = document.createElement('li');
    item.append(
      element('span', 'detail', `${place + 1}`),
      element('span', 'name', result.name),
      element('span', 'detail', `${outcome(result)}, +${result.points}`),
    );
    return item;
  }));
  const own = driving ? mine.automatic : mine.own_model;
  if (own) $('model-status').textContent = driving ? 'Your model drives, on this computer.' : 'Racing your own model.';
  else $('model-status').textContent = driving ? 'You drive.' : 'Racing a house car until you add an exported ONNX model.';
  $('model-pick').textContent = driving ? 'Let my model drive…' : 'Use my model…';
  $('model-clear').textContent = driving ? 'Drive myself' : 'Use the house car';
  $('model-clear').hidden = !own;
  $('host-status').hidden = driving;
  $('mode').value = room.mode;
  $('mode').disabled = !leader || room.racing;
  $('track').value = room.track;
  $('track').disabled = !leader || room.racing;
  $('start').disabled = !leader || room.racing || (!driving && room.host_step_ms === null);
  if (room.racing) $('start').textContent = driving ? 'A race is on…' : 'Preparing the race…';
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
    if (room !== null) notify('Disconnected from the arena.', NOTICE_S);
    socket = null;
    room = null;
    endDrive();
    endRace();
  });
  socket.addEventListener('error', () => notify('Could not reach the arena.', NOTICE_S));
}

function receive(raw) {
  const message = JSON.parse(raw);
  if (message.kind === 'synapse.live.hello') {
    beginRace(raw);
  } else if (message.kind) {
    race?.playback.push(raw);
  } else if (message.type === 'welcome') {
    me = message.player_id;
    if (player.automatic) setDriver(player.driver);
    $('track').replaceChildren(...Object.entries(message.tracks).map(([id, name]) => new Option(name, id)));
  } else if (message.type === 'room') {
    room = message;
    history.replaceState(null, '', `?room=${room.code}`);
    if (!room.racing) closeDrive();
    render();
  } else if (message.type === 'drive') {
    beginDrive(message);
  } else if (message.type === 'car') {
    drive?.laps.get(message.id)?.push(message.car);
  } else if (message.type === 'finished') {
    noteFinish(message);
  } else if (message.type === 'aborted') {
    notify(message.message, NOTICE_S);
    endRace();
  } else if (message.type === 'error') {
    notify(message.message, NOTICE_S);
    if (room === null) socket.close();
  }
}

/** Return the files of a model as the race computer wants them. */
async function packModel(files) {
  const byName = modelFiles(files);
  const encode = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  const entries = MODEL_FILES.map(async (name) => [name, await encode(byName.get(name))]);
  return Object.fromEntries(await Promise.all(entries));
}

/** Choose who drives in races between players. A model stays in this browser. */
function setDriver(driver) {
  player.setDriver(driver);
  send({ type: 'driver', automatic: player.automatic });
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
    notify(`Share this link: ${location.href}`, NOTICE_S); // The clipboard needs HTTPS or localhost.
  }
});
setUpModelPicker(async (files) => {
  if (room.mode === 'drive') setDriver(await openModel(files, game));
  else send({ type: 'model', package: await packModel(files) });
});
$('model-clear').addEventListener('click', () => {
  if (room.mode === 'drive') setDriver(player.keyboard);
  else send({ type: 'model', package: null });
});
$('mode').addEventListener('change', ({ target }) => send({ type: 'mode', mode: target.value }));
$('track').addEventListener('change', ({ target }) => send({ type: 'track', track: target.value }));
$('start').addEventListener('click', () => send({ type: 'start' }));

// Races that players drive -------------------------------------------------

/** Load the track, then race the others and enough house drivers to fill the grid. The start is already set. */
async function beginDrive({ run_id: runId, track, starts_in_s: countdown, entrants }) {
  endDrive();
  const mine = { clock: performance.now(), laps: new Map(), contest: null };
  drive = mine;
  // States may arrive while the track loads, so every rival needs a lap to put them in.
  const road = new Road(game.tracks[track]);
  const format = { tick_hz: game.config.tick_hz, fields: FRAME_FIELDS };
  const rivals = entrants.filter(({ id }) => id !== me).map(({ id, name }) => {
    const lap = new LiveLap(road, format);
    drive.laps.set(id, lap);
    return { name, lap };
  });
  render();
  const recorded = await (await fetch(`laps/${track}.json`)).json();
  if (drive !== mine) return; // The race ended while it loaded.
  player.openTrack(game.tracks[track]);
  player.setNight(isNight(runId));
  const house = recorded.drivers.slice(0, room.seats - entrants.length);
  rivals.push(...house.map((lap) => ({ name: lap.name, lap: new Lap(road, recorded, lap) })));
  drive.contest = new Contest(player, format, rivals);
  drive.contest.restart(countdown);
  render();
}

function endDrive() {
  if (drive === null) return;
  drive.contest?.leave();
  drive = null;
  player.closeTrack();
  $('panel').hidden = true;
}

function finishDrive(seconds) {
  drive.contest.finish(seconds);
  $('panel-text').textContent = lapTime(seconds);
  send({ type: 'finish', time: seconds });
}

function retire() {
  if (!drive?.contest?.racing) return;
  drive.contest.mine.out = true;
  $('panel-text').textContent = '';
  drive.contest.showResults();
  send({ type: 'finish', time: null });
}

/** Another driver has finished, or given up when there is no time. */
function noteFinish({ id, time }) {
  const lap = drive?.laps.get(id);
  if (!lap) return;
  if (time === null) lap.out = true;
  else lap.time = time;
  if (drive.contest !== null && !drive.contest.racing) drive.contest.showResults();
}

/** The race is over for everyone: whoever still drives is out of time. */
function closeDrive() {
  if (drive === null) return;
  if (drive.contest === null) {
    endDrive();
    return;
  }
  for (const lap of drive.laps.values()) lap.out ||= lap.time === null;
  if (drive.contest.racing) {
    drive.contest.mine.out = true;
    $('panel-text').textContent = 'Out of time';
  }
  drive.contest.showResults();
}

/** Everyone started together, so time lost to loading or a hidden tab is made up for. */
function drawDrive(now) {
  const seconds = Math.max(0, (now - drive.clock) / 1000);
  drive.clock += seconds * 1000;
  drive.contest.draw(seconds);
}

$('retire').addEventListener('click', retire);
$('to-room').addEventListener('click', () => {
  endDrive();
  render();
});

// Races between models -----------------------------------------------------

function beginRace(hello) {
  endDrive();
  endRace();
  const playback = new Playback(hello);
  stage.setNight(isNight(playback.hello.run_id));
  const group = new THREE.Group();
  const { track } = playback.hello;
  const scenery = buildTrackScene(track);
  const tunnels = SURROUNDINGS[track.meta.id]?.tunnels ?? [];
  group.add(scenery);
  const cars = playback.hello.entrants.map((entrant, index) => {
    const model = buildCar(LIVERIES[index], index + 1);
    group.add(model);
    const button = document.createElement('button');
    const cells = towerCells(LIVERIES[index], entrant.label);
    button.type = 'button';
    button.append(...cells);
    button.addEventListener('click', () => {
      race.followed = index;
      race.director.cut();
    });
    const row = document.createElement('li');
    row.append(button);
    return { model, detail: cells.at(-1), row, gearbox: new Gearbox(), status: 'running' };
  });
  stage.scene.add(group);
  const followed = playback.hello.entrants.findIndex((entrant) => entrant.participant_id === me);
  race = {
    playback, group, cars, followed: Math.max(followed, 0), leaderTimes: [],
    tower: new Tower($('standing-list'), cars.map(({ row }) => row), LEVEL_M),
    stands: scenery.userData.stands, tunnels,
    director: new Director(stage.camera, track, playback.road, tunnels),
  };
  chase.reset();
  showCinematic();
  render();
}

function endRace() {
  if (race !== null) {
    race.director.leave();
    document.body.classList.remove('cinematic');
    stage.scene.remove(race.group);
    disposeScene(race.group);
    race = null;
    lights.hide();
    dashboard.node.hidden = true;
    speakers.scape?.silence();
  }
  render();
}

function showCinematic() {
  document.body.classList.toggle('cinematic', cinematic);
  dashboard.node.hidden = cinematic;
}

/** Film the race between models, or the player's car when a model drives it. */
function toggleCinematic() {
  if (race === null) {
    player.toggleCinematic();
    return;
  }
  cinematic = !cinematic;
  race.director.leave();
  chase.reset();
  showCinematic();
}

/** Play the race as heard from the followed car, or from a camera beside the track. */
function playRace(cars, seconds) {
  const { car: size, track } = race.playback.hello;
  const heard = cars.map((car, index) => {
    const { gearbox } = race.cars[index];
    const speed = car.status === 'running' ? car.speed : 0;
    const pedal = car.status === 'running' ? car.throttle_brake ?? 0 : 0;
    const engine = gearbox.update(speed, pedal, seconds);
    return { ...inLane(car, abreast(index, cars.length)), speed, engine, voice: 1 + VOICE_STEP * abreast(index, cars.length) };
  });
  const car = heard[race.followed];
  const running = car.status === 'running';
  const off = cornersOff(track, cars[race.followed], size);
  dashboard.update({ speed: car.speed, gear: race.cars[race.followed].gearbox.gear, rpm: car.engine.rpm, offTrack: off === 4 });
  const ears = race.director.still
    ? { rivals: heard, listener: cameraEars(stage.camera) }
    : { rivals: heard.filter((other) => other !== car), car: { ...car, slide: running ? rearSlide(car, size) : 0, rough: off / 4 } };
  speakers.scape?.update({
    ...ears,
    stands: race.stands,
    indoors: inTunnel(race.tunnels, race.playback.road.at(car.x, car.y).s),
  });
  cars.forEach(({ status, speed }, index) => {
    if (status === 'dnf_crash' && race.cars[index].status !== status && index === race.followed) speakers.scape?.thud(speed);
    race.cars[index].status = status;
  });
}

/** Return how long after the leader each car reached its place on the track. */
function gapsToLeader(cars) {
  const { leaderTimes, playback: { time } } = race;
  return cars.map(({ distance }) => Math.max(0, Math.floor(distance / MARK_M))).map((mark, _, marks) => {
    while (leaderTimes.length <= Math.max(...marks)) leaderTimes.push(time);
    return time - leaderTimes[mark];
  });
}

/** Show the running order. Finishers keep the places they crossed the line in. */
function showOrder(cars) {
  const { tower, playback: { time } } = race;
  tower.update(cars.map(({ status, distance }) => (status === 'finished' ? -Infinity : -distance)));
  tower.showPlace($('place'), race.followed);
  if (time < 0) return;
  const gaps = gapsToLeader(cars);
  cars.forEach(({ status }, index) => {
    const states = { running: tower.order[0] === index ? 'Leader' : `+${gaps[index].toFixed(1)}`, finished: 'Finished' };
    race.cars[index].detail.textContent = states[status] ?? 'Out';
  });
}

function drawRace(seconds) {
  const cars = race.playback.advance(seconds);
  if (cars === null) return;
  const drawn = cars.map((car, index) => inLane(car, abreast(index, cars.length)));
  cars.forEach((car, index) => {
    const { model, row } = race.cars[index];
    const speed = car.status === 'running' ? car.speed : 0;
    poseCar(model, { ...drawn[index], speed }, seconds, race.playback.road);
    fadeCar(model, index === race.followed ? 0 : overlapFade(drawn[index], drawn[race.followed]));
    row.classList.toggle('followed', index === race.followed);
    row.firstChild.setAttribute('aria-pressed', String(index === race.followed));
  });

  showOrder(cars);
  $('clock').textContent = lapTime(Math.max(race.playback.time, 0));
  const lit = lights.update(-race.playback.time / DELAY_S);
  if (lit !== null) speakers.scape?.beep(lit > 0 ? 440 : 880);

  const target = race.cars[race.followed].model;
  if (cinematic) race.director.film(target, cars[race.followed].speed, seconds);
  else {
    const behind = new THREE.Vector3(0, 4.2, -11).applyEuler(target.rotation).add(target.position);
    chase.follow(behind, seconds);
    stage.camera.lookAt(target.position.x, target.position.y + 1.2, target.position.z);
  }
  stage.followSun(target.position);
  playRace(cars, seconds);
  if (race.playback.finished) endRace();
}

$('cinematic').addEventListener('click', toggleCinematic);

player.listen({ KeyC: toggleCinematic });

stage.animate((seconds, now) => {
  if (race !== null) drawRace(seconds);
  else if (drive !== null && drive.contest !== null) drawDrive(now);
});

$('name').value = localStorage.getItem('synapse-name') ?? '';
$('code').value = new URLSearchParams(location.search).get('room') ?? '';
render();
$('join').inert = false; // Sent before this page has loaded, the form would only reload it.
