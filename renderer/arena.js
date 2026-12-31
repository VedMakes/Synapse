/* SYNAPSE Arena: the lobby, and online races where every browser simulates its own car. */

import { Contest } from './contest.js';
import { FRAME_FIELDS, Lap, LiveLap } from './laps.js';
import { setUpDriverPicker } from './model.js';
import { $, element, notify } from './page.js';
import { isNight, lapTime } from './playback.js';
import { Player } from './player.js';
import { Road } from './road.js';

const NOTICE_S = 6;
const TICKS_PER_STATE = 2; // The others are sent every second state of the player's car.
const STATES_PER_MESSAGE = 50; // The server takes messages of up to 4 KB.
const RETRY_MS = 1000;
const REFUSED = 1008; // The server's reason to close a connection for good.
const DROPPED = 4000; // Any code that does not mean that the player left.

const game = await (await fetch('game.json')).json();
const player = new Player(game.config, {
  tick: (state) => { if (drive.contest.racing) drive.contest.record(state); },
  lap: (seconds) => { if (drive.contest.racing) finishDrive(seconds); },
});

let socket = null;
let me = null;
let seat = null; // How to return to it, and until when once the connection is lost.
let room = null;
let drive = null;

// Lobby --------------------------------------------------------------------

const connected = () => socket?.readyState === WebSocket.OPEN;
const send = (message) => { if (connected()) socket.send(JSON.stringify(message)); };

/** Show the panel that matches the current state. */
function render() {
  $('join').hidden = room !== null;
  $('room').hidden = room === null || drive !== null;
  $('standings').hidden = !drive?.contest?.racing;
  $('cinematic').hidden = !player.automatic;
  $('drive-help').hidden = drive === null || player.automatic;
  $('retire').hidden = drive === null;
  if (room === null) return;

  const leader = room.players[0].id === me;
  $('room-code').textContent = room.code;
  $('players').replaceChildren(...room.players.map((player) => {
    const item = document.createElement('li');
    const about = `${player.automatic ? 'model, ' : ''}${player.points} pts`;
    item.append(
      element('span', 'name', player.id === me ? `${player.name} (you)` : player.name),
      element('span', 'detail', player.away ? 'reconnecting…' : about),
    );
    return item;
  }));
  $('last-race').hidden = room.results.length === 0;
  $('last-results').replaceChildren(...room.results.map((result, place) => {
    const item = document.createElement('li');
    item.append(
      element('span', 'detail', `${place + 1}`),
      element('span', 'name', result.name),
      element('span', 'detail', `${result.lap_time_s === null ? 'Out' : lapTime(result.lap_time_s)}, +${result.points}`),
    );
    return item;
  }));
  $('track').value = room.track;
  $('track').disabled = !leader || room.racing;
  $('start').disabled = !leader || room.racing;
  if (room.racing) $('start').textContent = 'A race is on…';
  else if (leader) $('start').textContent = 'Start race';
  else $('start').textContent = `Waiting for ${room.players[0].name} to start`;
}

/** Open a connection that begins with the message that `greet` returns. */
function connect(greet) {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const opened = new WebSocket(`${scheme}://${location.host}/arena/v1`);
  socket = opened;
  opened.addEventListener('open', () => send(greet()));
  opened.addEventListener('message', ({ data }) => { if (socket === opened) receive(data); });
  opened.addEventListener('close', ({ code }) => { if (socket === opened) loseConnection(code); });
  opened.addEventListener('error', () => { if (seat === null) notify('Could not reach the arena.', NOTICE_S); });
}

/** Try to return to the player's seat while it is kept. The car drives on meanwhile, as it is simulated here. */
function loseConnection(code) {
  socket = null;
  if (seat !== null && code !== REFUSED) {
    if (seat.until === null) {
      seat.until = performance.now() + seat.seconds * 1000;
      notify('Connection lost. Reconnecting…', seat.seconds);
    }
    if (performance.now() < seat.until) {
      setTimeout(() => connect(askForSeat), RETRY_MS);
      return;
    }
  }
  if (seat !== null) notify('Disconnected from the arena.', NOTICE_S);
  seat = null;
  room = null;
  endDrive();
  render();
}

function askForSeat() {
  const cars = Object.fromEntries([...drive?.laps ?? []].map(([id, lap]) => [id, lap.frames.length]));
  return { type: 'return', key: seat.key, run_id: drive?.runId ?? null, cars };
}

/** The player has the seat back. Send what the server missed of this race. */
function resume({ run_id: runId, states }) {
  seat.until = null;
  notify('Back online.', 2);
  send({ type: 'driver', automatic: player.automatic });
  if (drive === null || drive.runId !== runId) return;
  drive.sent = states;
  if (drive.contest === null) return;
  sendCars();
  if (!drive.contest.racing) sendFinish();
}

function receive(raw) {
  const message = JSON.parse(raw);
  if (message.type === 'welcome') {
    me = message.player_id;
    seat = { key: message.key, seconds: message.return_s, until: null };
    if (player.automatic) setDriver(player.driver);
    $('track').replaceChildren(...Object.entries(message.tracks).map(([id, name]) => new Option(name, id)));
  } else if (message.type === 'returned') {
    resume(message);
  } else if (message.type === 'room') {
    room = message;
    history.replaceState(null, '', `?room=${room.code}`);
    if (!room.racing) closeDrive();
    render();
  } else if (message.type === 'drive') {
    beginDrive(message);
  } else if (message.type === 'cars') {
    for (const [id, states] of Object.entries(message.cars)) {
      for (const state of states) drive?.laps.get(id)?.push(state);
    }
  } else if (message.type === 'finished') {
    noteFinish(message);
  } else if (message.type === 'error') {
    notify(message.message, NOTICE_S);
    if (room === null) socket.close();
  }
}

/** Choose who drives. A model stays in this browser. */
function setDriver(driver) {
  player.setDriver(driver);
  send({ type: 'driver', automatic: player.automatic });
}

$('join-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (socket !== null) return;
  const name = $('name').value;
  localStorage.setItem('synapse-name', name);
  const join = { type: 'join', name, mode: event.submitter.value, room: $('code').value };
  connect(() => join);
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
setUpDriverPicker(game.engine, (model) => setDriver(model ?? player.keyboard));
$('track').addEventListener('change', ({ target }) => send({ type: 'track', track: target.value }));
$('start').addEventListener('click', () => send({ type: 'start' }));

// Races --------------------------------------------------------------------

/** Load the track, then race the others and enough house drivers to fill the grid. The start is already set. */
async function beginDrive({ run_id: runId, track, starts_in_s: countdown, entrants }) {
  endDrive();
  // After a lost connection, the race may have started already.
  const mine = { runId, clock: performance.now() + Math.min(0, countdown) * 1000, laps: new Map(), contest: null, sent: 0 };
  drive = mine;
  // States may arrive while the track loads, so every rival needs a lap to put them in.
  const road = new Road(game.tracks[track]);
  const format = { tick_hz: game.config.tick_hz, fields: FRAME_FIELDS };
  const sent = { ...format, tick_hz: format.tick_hz / TICKS_PER_STATE };
  const rivals = entrants.filter(({ id }) => id !== me).map(({ id, name }) => {
    const lap = new LiveLap(road, sent);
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
  drive.contest.restart(Math.max(0, countdown));
  drive.contest.hideResults();
  render();
}

/** Tell the others where the player's car has been, but not at every tick: they work out what is in between. */
function sendCars() {
  const { frames } = drive.contest.mine;
  while (connected() && drive.sent * TICKS_PER_STATE < frames.length) {
    const cars = [];
    for (; cars.length < STATES_PER_MESSAGE && drive.sent * TICKS_PER_STATE < frames.length; drive.sent++) {
      cars.push(frames[drive.sent * TICKS_PER_STATE]);
    }
    send({ type: 'cars', cars });
  }
}

const sendFinish = () => send({ type: 'finish', time: drive.contest.mine.time });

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
  sendCars();
  sendFinish();
}

function retire() {
  if (!drive?.contest?.racing) return;
  drive.contest.mine.out = true;
  $('panel-text').textContent = '';
  drive.contest.showResults();
  sendFinish();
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
  for (const { id, lap_time_s: time } of room.results) noteFinish({ id, time });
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
  if (drive.contest.racing) sendCars();
}

$('retire').addEventListener('click', retire);
$('to-room').addEventListener('click', () => {
  endDrive();
  render();
});

// Waiting for the browser to notice a dead connection by itself can take a minute.
addEventListener('offline', () => {
  if (seat === null || socket === null) return;
  socket.close(DROPPED);
  loseConnection(DROPPED);
});

$('cinematic').addEventListener('click', () => player.toggleCinematic());

player.listen({});

player.stage.animate((_seconds, now) => {
  if (drive !== null && drive.contest !== null) drawDrive(now);
});

$('name').value = localStorage.getItem('synapse-name') ?? '';
$('code').value = new URLSearchParams(location.search).get('room') ?? '';
render();
$('join').inert = false; // Sent before this page has loaded, the form would only reload it.
