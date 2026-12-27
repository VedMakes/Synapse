/* ============================================================
   SYNAPSE 2.5D Race Renderer — app.js
   Full Implementation: Sunlit F1 Grand Prix Broadcast
   - Beautiful Daytime Lighting & Azure Sky (No pitch black!)
   - Clear Track Perimeter: All light poles & gantry pillars strictly outside barriers
   - Authentic F1 Circuit Materials: Grey tarmac, gravel traps, green turf, vibrant apex curbs
   - High-End F1 Car Models with Pearlescent Clearcoat & Pirelli tires
   - Dynamic Overlap Transparency & Holographic Wireframe Matrix
   - Dynamic 3rd-Person Chase Cameras (Battle, Car A, Car B, Cockpit, Top)
   - Real-Time Broadcast HUD, Incident Alerts, G-Force & Minimap Frustum
   ============================================================ */

import * as THREE from 'three';
import { connectLive, parseLiveMessage } from './live_source.js';
import { Road } from './road.js';
import { buildF1CarModel, buildTrackScene, createStage, lerpAngle, placeOnRoad } from './scene.js';

// ============================================================
// PHASE 1: Data Ingestion & Interpolation Engine
// ============================================================

/** Parse and validate a Schema 1.1 replay JSON. */
function parseReplay(data) {
  if (data.schema_version !== '1.1' || data.kind !== 'racing_event_replay') {
    throw new Error('Unsupported replay format: expected schema 1.1, racing_event_replay');
  }
  return {
    participantId: data.source?.participant_id || 'Unknown Racer',
    tickHz: data.tick_hz || 30,
    car: data.car || { length_m: 4.8, width_m: 2.0 },
    track: data.track,
    frames: data.frames,
    result: data.result || {},
  };
}

/** Sample a replay frame at an arbitrary simulation time (seconds). */
function sampleAtTime(frames, tickHz, timeS) {
  if (!frames || frames.length === 0) return null;
  const lastTick = frames.length - 1;
  const duration = lastTick / tickHz;
  const clampedTime = Math.max(0, Math.min(timeS, duration));

  let pos = clampedTime * tickHz;
  const nearest = Math.round(pos);
  if (Math.abs(pos - nearest) < 1e-9) pos = nearest;

  const tickA = Math.min(Math.floor(pos), lastTick);
  const tickB = Math.min(tickA + 1, lastTick);
  const frac = tickA === tickB ? 0 : pos - tickA;

  const a = frames[tickA];
  const b = frames[tickB];

  return {
    x: a.x + (b.x - a.x) * frac,
    y: a.y + (b.y - a.y) * frac,
    heading: lerpAngle(a.heading, b.heading, frac),
    speed: a.speed + (b.speed - a.speed) * frac,
    steer: a.steer + (b.steer - a.steer) * frac,
    throttle_brake: a.throttle_brake + (b.throttle_brake - a.throttle_brake) * frac,
    yaw_rate: a.yaw_rate + (b.yaw_rate - a.yaw_rate) * frac,
    lateral_velocity: a.lateral_velocity + (b.lateral_velocity - a.lateral_velocity) * frac,
    off_track: a.off_track,
    events: a.events || [],
    terminated: a.terminated || false,
    truncated: a.truncated || false,
    tick: tickA,
    finished: clampedTime >= duration,
  };
}

// ============================================================
// PHASE 2: 3D Scene, Track Mesh & Sunlit F1 Environment
// ============================================================

// ============================================================
// MAIN APPLICATION STATE
// ============================================================

let scene, camera, renderer3d, followSun, clock;
let replayA = null, replayB = null;
let carModelA = null, carModelB = null;
let trackGroup = null;
let road = null;
let liveMode = false;
let liveSocket = null;
let liveRunId = null;
let liveLastSeq = -1;
let liveCars = [];
let liveEnded = false;
let liveLastPacketAt = 0;
let liveStaleShown = false;
let livePhysicsHz = 30;

// Settings & Modes
let playing = false;
let playbackSpeed = 1.0;
let currentTime = 0;
let maxTime = 0;
let cameraMode = 'battle'; // 'battle', 'carA', 'carB', 'cockpit', 'top'
let laneSeparation = true;

// Incident tracking
let lastLeader = null;
let lastOffTrackA = false;
let lastOffTrackB = false;

// Camera Smooth Dampening
const camTargetPos = new THREE.Vector3();
const camTargetLook = new THREE.Vector3();
const camCurrentPos = new THREE.Vector3();
const camCurrentLook = new THREE.Vector3();

// Track bounds
const trackBounds = { minX: 0, maxX: 0, minZ: 0, maxZ: 0 };

// DOM Elements
const loadingOverlay = document.getElementById('loading-overlay');
const loadStatus = document.getElementById('load-status');
const filePicker = document.getElementById('file-picker');
const fileA = document.getElementById('file-a');
const fileB = document.getElementById('file-b');
const btnLoad = document.getElementById('btn-load');
const btnQuickLoad = document.getElementById('btn-quick-load');
const liveUrl = document.getElementById('live-url');
const btnLiveConnect = document.getElementById('btn-live-connect');
const btnClosePicker = document.getElementById('btn-close-picker');
const btnOpenPicker = document.getElementById('btn-open-picker');
const pickerError = document.getElementById('picker-error');
const canvas = document.getElementById('race-canvas');

const btnPlay = document.getElementById('btn-play');
const btnRestart = document.getElementById('btn-restart');
const btnStepBack = document.getElementById('btn-step-back');
const btnStepFwd = document.getElementById('btn-step-fwd');
const btnLanes = document.getElementById('btn-lanes');
const scrubber = document.getElementById('scrubber');
const timeCurrent = document.getElementById('time-current');
const timeTotal = document.getElementById('time-total');
const progressBar = document.getElementById('race-progress-bar');
const broadcastAlert = document.getElementById('broadcast-alert');
const alertText = document.getElementById('alert-text');
const overlapIndicator = document.getElementById('overlap-indicator');
const towerSector = document.getElementById('tower-sector');
const towerSession = document.getElementById('tower-session');

// Winner Victory Screen Modal Elements
const winnerModal = document.getElementById('winner-modal');
const btnCloseWinner = document.getElementById('btn-close-winner');
const winnerName = document.getElementById('winner-name');
const winnerTimeVal = document.getElementById('winner-time-val');
const winnerP1Ind = document.getElementById('winner-p1-ind');
const podP1Name = document.getElementById('pod-p1-name');
const podP1Gap = document.getElementById('pod-p1-gap');
const winnerP2Ind = document.getElementById('winner-p2-ind');
const podP2Name = document.getElementById('pod-p2-name');
const podP2Gap = document.getElementById('pod-p2-gap');
const btnReplayWinner = document.getElementById('btn-replay-winner');
const btnSwitchTrackWinner = document.getElementById('btn-switch-track-winner');
const trackSwitcher = document.getElementById('track-switcher');

// Runtime state for tracks & screens
let currentTrackKey = 'oval';
let isAnimating = false;
let winnerShownForCurrentRace = false;

/** Show a broadcast banner message. */
function showAlert(text, type = 'info', durationMs = 2500) {
  if (!broadcastAlert) return;
  alertText.textContent = text;
  broadcastAlert.className = 'broadcast-alert ' + (type === 'warn' ? 'yellow' : type === 'danger' ? 'red' : '');
  broadcastAlert.classList.remove('hidden');
  clearTimeout(showAlert._timer);
  showAlert._timer = setTimeout(() => {
    broadcastAlert.classList.add('hidden');
  }, durationMs);
}

/** Format seconds as MM:SS.mmm. */
function formatTime(s) {
  const ms = Math.max(0, Math.round(s * 1000));
  const min = Math.floor(ms / 60000);
  const sec = Math.floor((ms % 60000) / 1000);
  const mil = ms % 1000;
  return `${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}.${String(mil).padStart(3, '0')}`;
}

function liveInitialFrame(track) {
  const point = track.centerline?.[0] || [0, 0];
  return {
    x: Number(point[0]) || 0,
    y: Number(point[1]) || 0,
    heading: Number(track.heading?.[0]) || 0,
    speed: 0,
    lateral_velocity: 0,
    yaw_rate: 0,
    steer: 0,
    steering_command: 0,
    throttle_brake: 0,
    off_track: false,
    events: [],
    tick: 0,
    terminated: false,
    truncated: false,
  };
}

function liveReplayShell(track, entrant) {
  const participantId = entrant?.participant_id || 'Unknown Racer';
  return {
    participantId,
    tickHz: livePhysicsHz,
    car: { length_m: 4.8, width_m: 2.0 },
    track,
    frames: [liveInitialFrame(track)],
    result: {},
  };
}

function setLiveControls(enabled) {
  for (const control of [btnPlay, btnRestart, btnStepBack, btnStepFwd, scrubber, trackSwitcher]) {
    if (control) control.disabled = enabled;
  }
  if (towerSession) towerSession.textContent = enabled ? 'LIVE' : 'RACE';
}

function handleLiveHello(message) {
  liveMode = true;
  liveEnded = false;
  liveRunId = message.run_id;
  liveLastSeq = -1;
  livePhysicsHz = message.physics_hz;
  liveCars = [];
  winnerShownForCurrentRace = false;
  currentTime = 0;
  maxTime = 0;
  lastLeader = null;
  lastOffTrackA = false;
  lastOffTrackB = false;
  replayA = liveReplayShell(message.track, message.entrants[0]);
  replayB = liveReplayShell(message.track, message.entrants[1] || { participant_id: 'Waiting' });
  replayA.tickHz = livePhysicsHz;
  replayB.tickHz = livePhysicsHz;
  setLiveControls(true);
  startRace();
  if (timeTotal) timeTotal.textContent = 'LIVE';
  showAlert('LIVE PYTHON RACE CONNECTED — GREEN FLAG', 'info', 3000);
}

function handleLiveState(message) {
  liveCars = message.cars.slice(0, 2).map((car) => ({
    ...car,
    finished: car.status === 'finished',
    tick: message.tick,
  }));
  currentTime = message.sim_time_s;
  maxTime = Math.max(maxTime, currentTime);
  liveLastPacketAt = performance.now();
  liveStaleShown = false;
  if (towerSession) towerSession.textContent = 'LIVE';
  for (const [index, car] of liveCars.entries()) {
    const target = index === 0 ? replayA : replayB;
    if (!target) continue;
    target.participantId = car.label || car.participant_id;
    target.frames = [{ ...car, tick: message.tick }];
    target.result = { status: car.status, steps: message.tick, elapsed_s: message.sim_time_s };
  }
}

function handleLiveEnd(message) {
  liveEnded = true;
  currentTime = message.sim_time_s;
  maxTime = Math.max(maxTime, currentTime);
  for (const [index, result] of message.results.entries()) {
    const target = index === 0 ? replayA : replayB;
    if (!target) continue;
    target.result = {
      status: result.status,
      steps: result.steps,
      elapsed_s: message.sim_time_s,
      lap_time_s: result.lap_time_s,
    };
    if (liveCars[index]) liveCars[index].status = result.status;
  }
  if (towerSession) towerSession.textContent = 'ENDED';
  showAlert('CHECKERED FLAG — LIVE PYTHON RACE FINISHED', 'info', 4000);
  if (!winnerShownForCurrentRace) {
    winnerShownForCurrentRace = true;
    setTimeout(() => showWinnerScreen(), 250);
  }
}

function failLiveConnection(text) {
  showAlert(text, 'danger', 4000);
  loadStatus.textContent = text;
  loadingOverlay.classList.add('hidden');
  setTimeout(() => { loadingOverlay.style.display = 'none'; }, 400);
  if (!liveRunId && !scene) {
    filePicker.style.display = 'flex';
    btnClosePicker.style.display = 'block';
  }
}

function startLiveConnection(url) {
  try {
    if (liveSocket) liveSocket.close();
    liveRunId = null;
    liveLastSeq = -1;
    liveLastPacketAt = performance.now();
    loadStatus.textContent = 'Connecting to live Python race…';
    loadingOverlay.style.display = 'flex';
    loadingOverlay.classList.remove('hidden');
    liveSocket = connectLive(url, {
      onOpen: () => showAlert('LIVE SOCKET OPEN — WAITING FOR PYTHON HELLO', 'info', 2500),
      onMessage: (raw) => {
        try {
          const parsed = parseLiveMessage(raw, { runId: liveRunId, seq: liveLastSeq });
          if (parsed.kind === 'synapse.live.hello') {
            handleLiveHello(parsed.message);
          } else if (parsed.kind === 'synapse.live.state') {
            liveLastSeq = parsed.seq;
            handleLiveState(parsed.message);
          } else if (parsed.kind === 'synapse.live.end') {
            liveLastSeq = parsed.seq;
            handleLiveEnd(parsed.message);
          }
        } catch (error) {
          console.error('Live packet rejected:', error);
          showAlert(`LIVE PACKET ERROR: ${error.message}`, 'danger', 4000);
        }
      },
      onError: () => {
        if (!liveEnded) failLiveConnection('LIVE SOCKET ERROR');
      },
      onClose: () => {
        if (!liveEnded) failLiveConnection('LIVE SOCKET CLOSED');
      },
    });
  } catch (error) {
    failLiveConnection(`LIVE CONNECTION FAILED: ${error.message}`);
  }
}

/** Initialize Three.js WebGL Renderer, Camera, Lights for a vibrant sunlit F1 Grid. */
function initThreeJS() {
  ({ scene, camera, renderer: renderer3d, followSun } = createStage(canvas));
  clock = new THREE.Clock();
}

/** Load the track and both cars into the Three.js scene. */
function loadRaceIntoScene() {
  const track = replayA.track;

  // Build track
  road = new Road(track);
  trackGroup = buildTrackScene(track);
  scene.add(trackGroup);

  // Compute track bounds for top-down camera
  const allPoints = [...track.barrier_left, ...track.barrier_right];
  trackBounds.minX = Infinity; trackBounds.maxX = -Infinity;
  trackBounds.minZ = Infinity; trackBounds.maxZ = -Infinity;
  for (const p of allPoints) {
    trackBounds.minX = Math.min(trackBounds.minX, p[0]);
    trackBounds.maxX = Math.max(trackBounds.maxX, p[0]);
    trackBounds.minZ = Math.min(trackBounds.minZ, -p[1]);
    trackBounds.maxZ = Math.max(trackBounds.maxZ, -p[1]);
  }

  // Build F1 Cars:
  // Car A: Electric Cyan (#00f0ff) with pure white accents
  // Car B: Radiant Papaya Solar Orange (#ff5500) with solar gold accents (#ffd166)
  carModelA = buildF1CarModel(0x00f0ff, 0xffffff, '1');
  carModelB = buildF1CarModel(0xff5500, 0xffd166, '2');
  scene.add(carModelA);
  scene.add(carModelB);

  // Determine race duration
  const durA = replayA.frames.length > 1 ? (replayA.frames.length - 1) / replayA.tickHz : 0;
  const durB = replayB.frames.length > 1 ? (replayB.frames.length - 1) / replayB.tickHz : 0;
  if (!liveMode) maxTime = Math.max(durA, durB);

  // Update HUD text
  document.getElementById('p1-name').textContent = replayA.participantId.toUpperCase();
  document.getElementById('p2-name').textContent = replayB.participantId.toUpperCase();
  document.getElementById('telem-name-a').textContent = replayA.participantId.toUpperCase();
  document.getElementById('telem-name-b').textContent = replayB.participantId.toUpperCase();
  timeTotal.textContent = liveMode ? 'LIVE' : formatTime(maxTime);

  const trackId = replayA.track.meta?.id || replayA.track.meta?.track_id || 'CIRCUIT';
  const trackTag = document.getElementById('track-name-tag');
  if (trackTag) trackTag.textContent = trackId.replace('synthetic_', '').toUpperCase();

  if (trackId.includes('flowing')) currentTrackKey = 'flowing';
  else if (trackId.includes('tight')) currentTrackKey = 'tight';
  else if (trackId.includes('oval')) currentTrackKey = 'oval';
  if (trackSwitcher) trackSwitcher.value = currentTrackKey;

  // Initial Camera position behind start line
  const f0 = replayA.frames[0];
  const initAngle = Math.atan2(Math.cos(f0.heading), -Math.sin(f0.heading));
  const fwdX = Math.sin(initAngle);
  const fwdZ = Math.cos(initAngle);

  const ground = road.at(f0.x, f0.y).height;
  camCurrentPos.set(f0.x - fwdX * 18, ground + 7.5, -f0.y - fwdZ * 18);
  camCurrentLook.set(f0.x, ground + 1.2, -f0.y);
  camera.position.copy(camCurrentPos);
  camera.lookAt(camCurrentLook);

  showAlert('GREEN FLAG — RACE STARTED', 'info', 3000);
}

// ============================================================
// VEHICLE POSITIONING, ORIENTATION & TELEMETRY
// ============================================================

/** Update car positions, rotations, wheel animations, telemetry, and overlap wireframe. */
function updateCars(timeS, dt) {
  const fallbackA = sampleAtTime(replayA.frames, replayA.tickHz, timeS);
  const fallbackB = sampleAtTime(replayB.frames, replayB.tickHz, timeS);
  const sA = liveMode ? (liveCars[0] || fallbackA) : fallbackA;
  const sB = liveMode ? (liveCars[1] || fallbackB) : fallbackB;

  // --- 1. Compute Exact Heading Angles ---
  const rotYA = Math.atan2(Math.cos(sA.heading), -Math.sin(sA.heading));
  const rotYB = Math.atan2(Math.cos(sB.heading), -Math.sin(sB.heading));

  // --- 2. Calculate Lateral Lane Offsets ---
  let offAx = 0, offAz = 0;
  let offBx = 0, offBz = 0;

  if (laneSeparation) {
    const sepM = 1.35;
    offAx = -Math.cos(rotYA) * sepM;
    offAz = Math.sin(rotYA) * sepM;

    offBx = Math.cos(rotYB) * sepM;
    offBz = -Math.sin(rotYB) * sepM;
  }

  // Position root car groups
  placeOnRoad(carModelA, road, sA.x + offAx, sA.y - offAz, sA.heading);

  placeOnRoad(carModelB, road, sB.x + offBx, sB.y - offBz, sB.heading);

  // --- 3. Dynamic Overlap Transparency & Glowing Wireframe Matrix ---
  const carDist = carModelA.position.distanceTo(carModelB.position);
  const OVERLAP_THRESHOLD = 2.8;
  const overlapFactor = Math.max(0, Math.min(1, (OVERLAP_THRESHOLD - carDist) / 2.2));

  const targetBodyOpacity = 1.0 - overlapFactor * 0.55;
  const targetWireOpacity = overlapFactor * 0.95;

  // Car A transparency & wireframe
  for (const m of carModelA.userData.bodyMaterials) {
    m.opacity = targetBodyOpacity;
  }
  for (const m of carModelA.userData.edgeMaterials) {
    m.opacity = targetWireOpacity;
  }
  for (const m of carModelA.userData.wireMaterials) {
    m.opacity = targetWireOpacity * 0.35;
  }

  // Car B transparency & wireframe
  for (const m of carModelB.userData.bodyMaterials) {
    m.opacity = targetBodyOpacity;
  }
  for (const m of carModelB.userData.edgeMaterials) {
    m.opacity = targetWireOpacity;
  }
  for (const m of carModelB.userData.wireMaterials) {
    m.opacity = targetWireOpacity * 0.35;
  }

  // Overlap badge in timing tower
  if (overlapIndicator) {
    overlapIndicator.classList.toggle('hidden', overlapFactor <= 0.25);
  }

  // --- 4. Dynamic Visual Dynamics (Wheel steering, spin, chassis pitch/roll) ---
  const wheelRadius = 0.34;

  for (const w of carModelA.userData.frontWheels) {
    w.rotation.y = sA.steer * 0.7;
  }
  for (const w of carModelA.userData.wheels) {
    w.rotation.x += (sA.speed / wheelRadius) * dt;
  }

  for (const w of carModelB.userData.frontWheels) {
    w.rotation.y = sB.steer * 0.7;
  }
  for (const w of carModelB.userData.wheels) {
    w.rotation.x += (sB.speed / wheelRadius) * dt;
  }

  const chassisA = carModelA.userData.chassis;
  chassisA.rotation.z = -sA.yaw_rate * 0.035;
  chassisA.rotation.x = sA.throttle_brake < 0 ? sA.throttle_brake * 0.025 : 0;

  const chassisB = carModelB.userData.chassis;
  chassisB.rotation.z = -sB.yaw_rate * 0.035;
  chassisB.rotation.x = sB.throttle_brake < 0 ? sB.throttle_brake * 0.025 : 0;

  // Pulsing rear rain LED
  const pulseIntensity = (Math.sin(timeS * 14) + 1) * 0.5;
  carModelA.userData.rainLed.material.color.setRGB(0.5 + pulseIntensity * 0.5, 0, 0.05);
  carModelB.userData.rainLed.material.color.setRGB(0.5 + pulseIntensity * 0.5, 0, 0.05);

  // --- 5. Update Telemetry HUD & G-Force ---
  const speedKmhA = Math.round(sA.speed * 3.6);
  const speedKmhB = Math.round(sB.speed * 3.6);
  document.getElementById('speed-a').textContent = speedKmhA;
  document.getElementById('speed-b').textContent = speedKmhB;

  const gA = Math.abs((sA.speed * sA.yaw_rate) / 9.81);
  const gB = Math.abs((sB.speed * sB.yaw_rate) / 9.81);
  const gElemA = document.getElementById('gforce-a');
  const gElemB = document.getElementById('gforce-b');
  if (gElemA) gElemA.textContent = `${gA.toFixed(1)} G`;
  if (gElemB) gElemB.textContent = `${gB.toFixed(1)} G`;

  const degA = (sA.steer * (180 / Math.PI)).toFixed(1);
  const degB = (sB.steer * (180 / Math.PI)).toFixed(1);
  const steerValA = document.getElementById('steer-val-a');
  const steerValB = document.getElementById('steer-val-b');
  if (steerValA) steerValA.textContent = `${sA.steer >= 0 ? '+' : ''}${degA}°`;
  if (steerValB) steerValB.textContent = `${sB.steer >= 0 ? '+' : ''}${degB}°`;

  const gearA = Math.min(8, Math.max(1, Math.floor(speedKmhA / 38) + 1));
  const gearB = Math.min(8, Math.max(1, Math.floor(speedKmhB / 38) + 1));
  document.getElementById('gear-a').textContent = `G${gearA}`;
  document.getElementById('gear-b').textContent = `G${gearB}`;

  const thrA = Math.max(0, sA.throttle_brake);
  const brkA = Math.max(0, -sA.throttle_brake);
  document.getElementById('throttle-a').style.width = `${Math.min(100, thrA * 100)}%`;
  document.getElementById('brake-a').style.width = `${Math.min(100, brkA * 100)}%`;
  document.getElementById('steer-a').style.left = `${Math.max(5, Math.min(95, 50 + (sA.steer / 0.55) * 45))}%`;

  const thrB = Math.max(0, sB.throttle_brake);
  const brkB = Math.max(0, -sB.throttle_brake);
  document.getElementById('throttle-b').style.width = `${Math.min(100, thrB * 100)}%`;
  document.getElementById('brake-b').style.width = `${Math.min(100, brkB * 100)}%`;
  document.getElementById('steer-b').style.left = `${Math.max(5, Math.min(95, 50 + (sB.steer / 0.55) * 45))}%`;

  // --- 6. F1 Timing Tower, Sector & Incident Alerts ---
  const tickA = sA.tick;
  const tickB = sB.tick;

  let leaderIsA = true;
  let gapStr = 'LEADER';

  if (sA.finished && !sB.finished) {
    leaderIsA = true;
    gapStr = replayB.result.status?.replace('dnf_', 'DNF ').toUpperCase() || '+1 LAP';
  } else if (sB.finished && !sA.finished) {
    leaderIsA = false;
    gapStr = replayA.result.status?.replace('dnf_', 'DNF ').toUpperCase() || '+1 LAP';
  } else if (tickA >= tickB) {
    leaderIsA = true;
    const tickDiff = tickA - tickB;
    gapStr = tickDiff > 0 ? `+${(tickDiff / replayA.tickHz).toFixed(2)}s` : 'INTERVAL 0.00s';
  } else {
    leaderIsA = false;
    const tickDiff = tickB - tickA;
    gapStr = tickDiff > 0 ? `+${(tickDiff / replayB.tickHz).toFixed(2)}s` : 'INTERVAL 0.00s';
  }

  // Overtake detection alert
  const currentLeaderName = leaderIsA ? replayA.participantId.toUpperCase() : replayB.participantId.toUpperCase();
  if (lastLeader !== null && lastLeader !== currentLeaderName && timeS > 1.0) {
    showAlert(`⚡ OVERTAKE — ${currentLeaderName} TAKES P1!`, 'info', 3000);
  }
  lastLeader = currentLeaderName;

  // Off-track alerts
  if (sA.off_track && !lastOffTrackA) {
    showAlert(`⚠️ TRACK LIMITS — ${replayA.participantId.toUpperCase()} OFF TRACK`, 'warn', 2200);
  }
  lastOffTrackA = sA.off_track;

  if (sB.off_track && !lastOffTrackB) {
    showAlert(`⚠️ TRACK LIMITS — ${replayB.participantId.toUpperCase()} OFF TRACK`, 'warn', 2200);
  }
  lastOffTrackB = sB.off_track;

  // Sector calculation (1, 2, 3)
  const progressFraction = Math.max(0, Math.min(1, maxTime > 0 ? timeS / maxTime : 0));
  const sector = progressFraction < 0.33 ? 'SEC 1' : progressFraction < 0.66 ? 'SEC 2' : 'SEC 3';
  if (towerSector) towerSector.textContent = sector;

  const p1NameElem = document.getElementById('p1-name');
  const p2NameElem = document.getElementById('p2-name');
  const p1GapElem = document.getElementById('p1-gap');
  const p2GapElem = document.getElementById('p2-gap');
  const p1Ind = document.getElementById('p1-indicator');
  const p2Ind = document.getElementById('p2-indicator');

  if (leaderIsA) {
    p1NameElem.textContent = replayA.participantId.toUpperCase();
    p1GapElem.textContent = 'LEADER';
    p1Ind.className = 'driver-indicator cyan-bg';

    p2NameElem.textContent = replayB.participantId.toUpperCase();
    p2GapElem.textContent = gapStr;
    p2Ind.className = 'driver-indicator gold-bg';
  } else {
    p1NameElem.textContent = replayB.participantId.toUpperCase();
    p1GapElem.textContent = 'LEADER';
    p1Ind.className = 'driver-indicator gold-bg';

    p2NameElem.textContent = replayA.participantId.toUpperCase();
    p2GapElem.textContent = gapStr;
    p2Ind.className = 'driver-indicator cyan-bg';
  }

  if (progressBar) progressBar.style.width = `${progressFraction * 100}%`;

  return { sA, sB, rotYA, rotYB };
}

// ============================================================
// PHASE 4: Dynamic Third-Person Chase Camera System
// ============================================================

/** Update chase camera position with smooth exponential damping and lookahead. */
function updateCamera(sA, sB, rotYA, rotYB, dt) {
  const SMOOTH = 1 - Math.pow(0.0008, dt);

  const posA = carModelA.position;
  const posB = carModelB.position;

  if (cameraMode === 'top') {
    const cx = (trackBounds.minX + trackBounds.maxX) / 2;
    const cz = (trackBounds.minZ + trackBounds.maxZ) / 2;
    const span = Math.max(trackBounds.maxX - trackBounds.minX, trackBounds.maxZ - trackBounds.minZ);
    camTargetPos.set(cx, span * 0.88, cz);
    camTargetLook.set(cx, 0, cz);
  } else if (cameraMode === 'cockpit') {
    const fwdX = Math.sin(rotYA);
    const fwdZ = Math.cos(rotYA);
    camTargetPos.set(posA.x + fwdX * 0.8, posA.y + 0.85, posA.z + fwdZ * 0.8);
    camTargetLook.set(posA.x + fwdX * 30, posA.y + 0.7, posA.z + fwdZ * 30);
  } else if (cameraMode === 'carA') {
    const fwdX = Math.sin(rotYA);
    const fwdZ = Math.cos(rotYA);
    const dist = 13.5;
    const height = 5.6;

    camTargetPos.set(posA.x - fwdX * dist, posA.y + height, posA.z - fwdZ * dist);
    camTargetLook.set(posA.x + fwdX * 4, posA.y + 1.2, posA.z + fwdZ * 4);
  } else if (cameraMode === 'carB') {
    const fwdX = Math.sin(rotYB);
    const fwdZ = Math.cos(rotYB);
    const dist = 13.5;
    const height = 5.6;

    camTargetPos.set(posB.x - fwdX * dist, posB.y + height, posB.z - fwdZ * dist);
    camTargetLook.set(posB.x + fwdX * 4, posB.y + 1.2, posB.z + fwdZ * 4);
  } else {
    // Default Battle Chase Cam
    const midX = (posA.x + posB.x) * 0.5;
    const midY = (posA.y + posB.y) * 0.5;
    const midZ = (posA.z + posB.z) * 0.5;
    const carDist = posA.distanceTo(posB);

    const avgRotY = lerpAngle(rotYA, rotYB, 0.5);
    const fwdX = Math.sin(avgRotY);
    const fwdZ = Math.cos(avgRotY);

    const dist = Math.min(32, 17 + carDist * 0.55);
    const height = Math.min(14, 6.5 + carDist * 0.25);

    camTargetPos.set(midX - fwdX * dist, midY + height, midZ - fwdZ * dist);
    camTargetLook.set(midX + fwdX * 5, midY + 1.2, midZ + fwdZ * 5);
  }

  camCurrentPos.lerp(camTargetPos, SMOOTH);
  camCurrentLook.lerp(camTargetLook, SMOOTH);

  camera.position.copy(camCurrentPos);
  camera.lookAt(camCurrentLook);
}

// ============================================================
// PHASE 5: Top-Right Radar Minimap with Live Camera Frustum Cone
// ============================================================

/** Draw the 2D circuit radar minimap on the overlay canvas. */
function drawMinimap(sA, sB, rotYA, rotYB) {
  const mc = document.getElementById('minimap-canvas');
  if (!mc) return;
  const ctx = mc.getContext('2d');
  const w = mc.width;
  const h = mc.height;

  ctx.clearRect(0, 0, w, h);

  const pad = 18;
  const spanX = Math.max(1, trackBounds.maxX - trackBounds.minX);
  const spanZ = Math.max(1, trackBounds.maxZ - trackBounds.minZ);
  const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanZ);
  const cx = (trackBounds.minX + trackBounds.maxX) / 2;
  const cz = (trackBounds.minZ + trackBounds.maxZ) / 2;

  function toMap(x3d, z3d) {
    return {
      x: w / 2 + (x3d - cx) * scale,
      y: h / 2 + (z3d - cz) * scale,
    };
  }

  // 1. Draw Track Surface Ribbon
  const left = replayA.track.left_boundary;
  const right = replayA.track.right_boundary;
  const n = left.length;

  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const p = toMap(left[i][0], -left[i][1]);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  for (let i = n - 1; i >= 0; i--) {
    const p = toMap(right[i][0], -right[i][1]);
    ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.fill();

  // 2. Draw Track Boundaries
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const p = toMap(left[i][0], -left[i][1]);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const p = toMap(right[i][0], -right[i][1]);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.stroke();

  // 3. Draw Camera View Frustum Cone
  const camPosMap = toMap(camera.position.x, camera.position.z);
  const lookDirX = camCurrentLook.x - camera.position.x;
  const lookDirZ = camCurrentLook.z - camera.position.z;
  const camAngle = Math.atan2(lookDirZ, lookDirX);

  const coneLen = 32;
  const coneFov = 0.45;
  ctx.beginPath();
  ctx.moveTo(camPosMap.x, camPosMap.y);
  ctx.lineTo(camPosMap.x + Math.cos(camAngle - coneFov) * coneLen, camPosMap.y + Math.sin(camAngle - coneFov) * coneLen);
  ctx.lineTo(camPosMap.x + Math.cos(camAngle + coneFov) * coneLen, camPosMap.y + Math.sin(camAngle + coneFov) * coneLen);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.15)';
  ctx.fill();

  // 4. Car A Blip (Cyan)
  const posA = toMap(carModelA.position.x, carModelA.position.z);
  ctx.save();
  ctx.translate(posA.x, posA.y);
  ctx.rotate(rotYA);

  ctx.beginPath();
  ctx.arc(0, 0, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#00f0ff';
  ctx.shadowColor = '#00f0ff';
  ctx.shadowBlur = 10;
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.beginPath();
  ctx.moveTo(0, 6);
  ctx.lineTo(2.5, -2);
  ctx.lineTo(-2.5, -2);
  ctx.closePath();
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.restore();

  // 5. Car B Blip (Papaya)
  const posB = toMap(carModelB.position.x, carModelB.position.z);
  ctx.save();
  ctx.translate(posB.x, posB.y);
  ctx.rotate(rotYB);

  ctx.beginPath();
  ctx.arc(0, 0, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#ff7700';
  ctx.shadowColor = '#ff7700';
  ctx.shadowBlur = 10;
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.beginPath();
  ctx.moveTo(0, 6);
  ctx.lineTo(2.5, -2);
  ctx.lineTo(-2.5, -2);
  ctx.closePath();
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.restore();
}

// ============================================================
// ANIMATION LOOP
// ============================================================

function animate() {
  requestAnimationFrame(animate);

  const dt = clock.getDelta();

  if (!liveMode && playing && maxTime > 0) {
    currentTime += dt * playbackSpeed;
    if (currentTime >= maxTime) {
      currentTime = maxTime;
      playing = false;
      btnPlay.textContent = '▶';
      showAlert('CHECKERED FLAG — RACE FINISHED', 'info', 4000);
      if (!winnerShownForCurrentRace) {
        winnerShownForCurrentRace = true;
        setTimeout(() => {
          showWinnerScreen();
        }, 400);
      }
    }
  }

  if (liveMode && !liveEnded && liveLastPacketAt > 0) {
    const staleAfterMs = Math.max(250, (3 / livePhysicsHz) * 1000);
    if (performance.now() - liveLastPacketAt > staleAfterMs && !liveStaleShown) {
      liveStaleShown = true;
      if (towerSession) towerSession.textContent = 'STALE';
      showAlert('LIVE STREAM STALE — HOLDING LAST AUTHORITATIVE STATE', 'warn', 2500);
    }
  }

  if (!liveMode && scrubber && maxTime > 0) {
    scrubber.value = (currentTime / maxTime) * 1000;
  }
  if (timeCurrent) timeCurrent.textContent = formatTime(currentTime);

  const { sA, sB, rotYA, rotYB } = updateCars(currentTime, dt);
  updateCamera(sA, sB, rotYA, rotYB, dt);
  followSun(carModelA.position);
  drawMinimap(sA, sB, rotYA, rotYB);

  renderer3d.render(scene, camera);
}

// ============================================================
// WINNER VICTORY PODIUM DISPLAY & CIRCUIT SWITCHER
// ============================================================

/** Populate and show the official winner podium modal. */
function showWinnerScreen() {
  if (!winnerModal || !replayA || !replayB) return;

  const aFinished = replayA.result?.status === 'finished';
  const bFinished = replayB.result?.status === 'finished';

  const durA = replayA.frames.length > 1 ? (replayA.frames.length - 1) / replayA.tickHz : 0;
  const durB = replayB.frames.length > 1 ? (replayB.frames.length - 1) / replayB.tickHz : 0;

  const timeA = replayA.result?.elapsed_s || durA;
  const timeB = replayB.result?.elapsed_s || durB;

  let aWins = true;
  if (aFinished && !bFinished) {
    aWins = true;
  } else if (!aFinished && bFinished) {
    aWins = false;
  } else if (aFinished && bFinished) {
    aWins = timeA <= timeB;
  } else {
    // Both DNF: compare steps/frames
    aWins = replayA.frames.length >= replayB.frames.length;
  }

  const p1Replay = aWins ? replayA : replayB;
  const p2Replay = aWins ? replayB : replayA;
  const isP1CarA = aWins;

  const p1Time = aWins ? timeA : timeB;
  const p2Time = aWins ? timeB : timeA;

  const p1Name = p1Replay.participantId.toUpperCase();
  const p2Name = p2Replay.participantId.toUpperCase();

  if (winnerName) winnerName.textContent = p1Name;
  if (winnerTimeVal) winnerTimeVal.textContent = formatTime(p1Time);

  if (podP1Name) podP1Name.textContent = p1Name;
  if (podP1Gap) podP1Gap.textContent = 'WINNER';
  if (winnerP1Ind) {
    winnerP1Ind.className = 'pod-indicator ' + (isP1CarA ? 'cyan-bg' : 'gold-bg');
  }

  if (podP2Name) podP2Name.textContent = p2Name;
  if (winnerP2Ind) {
    winnerP2Ind.className = 'pod-indicator ' + (isP1CarA ? 'gold-bg' : 'cyan-bg');
  }

  if (podP2Gap) {
    if (p2Replay.result?.status && p2Replay.result.status.startsWith('dnf')) {
      podP2Gap.textContent = p2Replay.result.status.replace('dnf_', 'DNF ').toUpperCase();
    } else {
      const diff = Math.abs(p2Time - p1Time);
      podP2Gap.textContent = `+${diff.toFixed(3)}s`;
    }
  }

  // Next track rotation suggestion
  const nextTrackInfo = {
    'oval': { key: 'flowing', label: 'Flowing' },
    'flowing': { key: 'tight', label: 'Tight Loop' },
    'tight': { key: 'oval', label: 'Oval' }
  };
  const next = nextTrackInfo[currentTrackKey] || nextTrackInfo['oval'];
  if (btnSwitchTrackWinner) {
    btnSwitchTrackWinner.textContent = `🏎️ Next Track: ${next.label}`;
  }

  winnerModal.classList.remove('hidden');
}

/** Switch between official circuits (Oval, Flowing, Tight Loop). */
async function loadTrack(trackKey) {
  currentTrackKey = trackKey;
  if (trackSwitcher) trackSwitcher.value = trackKey;
  if (winnerModal) winnerModal.classList.add('hidden');
  winnerShownForCurrentRace = false;

  const trackFiles = {
    oval: ['./racer_a.json', './racer_b.json'],
    flowing: ['./flowing_a.json', './flowing_b.json'],
    tight: ['./tight_a.json', './tight_b.json']
  };

  const files = trackFiles[trackKey] || trackFiles.oval;

  loadStatus.textContent = `Loading Circuit: ${trackKey.toUpperCase()}…`;
  loadingOverlay.style.display = 'flex';
  loadingOverlay.classList.remove('hidden');

  try {
    const [resA, resB] = await Promise.all([
      fetch(files[0]),
      fetch(files[1])
    ]);
    if (!resA.ok || !resB.ok) {
      throw new Error(`Failed to load replay files for circuit "${trackKey}"`);
    }
    const [jsonA, jsonB] = await Promise.all([resA.json(), resB.json()]);
    replayA = parseReplay(jsonA);
    replayB = parseReplay(jsonB);

    // Clean previous Three.js objects
    if (trackGroup && scene) {
      scene.remove(trackGroup);
      trackGroup = null;
    }
    if (carModelA && scene) {
      scene.remove(carModelA);
      carModelA = null;
    }
    if (carModelB && scene) {
      scene.remove(carModelB);
      carModelB = null;
    }

    currentTime = 0;
    playing = true;
    btnPlay.textContent = '⏸';
    lastLeader = null;
    lastOffTrackA = false;
    lastOffTrackB = false;

    loadRaceIntoScene();

    loadingOverlay.classList.add('hidden');
    setTimeout(() => { loadingOverlay.style.display = 'none'; }, 400);

    showAlert(`TRACK LOADED: ${trackKey.toUpperCase()} CIRCUIT`, 'info', 3000);
  } catch (err) {
    console.error('Error loading track:', err);
    showAlert(`Error loading track: ${err.message}`, 'danger', 4000);
    loadingOverlay.classList.add('hidden');
    setTimeout(() => { loadingOverlay.style.display = 'none'; }, 400);
  }
}

// ============================================================
// CONTROLS & EVENT LISTENERS
// ============================================================

// Play / Pause
btnPlay.addEventListener('click', () => {
  if (liveMode) return;
  if (currentTime >= maxTime) {
    currentTime = 0;
    winnerShownForCurrentRace = false;
    if (winnerModal) winnerModal.classList.add('hidden');
  }
  playing = !playing;
  btnPlay.textContent = playing ? '⏸' : '▶';
});

// Restart
btnRestart.addEventListener('click', () => {
  if (liveMode) return;
  currentTime = 0;
  playing = false;
  winnerShownForCurrentRace = false;
  if (winnerModal) winnerModal.classList.add('hidden');
  btnPlay.textContent = '▶';
  showAlert('RACE RESET TO START', 'info', 1500);
});

// Step Back / Forward 1 Second
if (btnStepBack) {
  btnStepBack.addEventListener('click', () => {
    if (liveMode) return;
    currentTime = Math.max(0, currentTime - 1.0);
    if (currentTime < maxTime - 0.1) {
      winnerShownForCurrentRace = false;
      if (winnerModal) winnerModal.classList.add('hidden');
    }
  });
}
if (btnStepFwd) {
  btnStepFwd.addEventListener('click', () => {
    if (liveMode) return;
    currentTime = Math.min(maxTime, currentTime + 1.0);
  });
}

// Scrubber seek
scrubber.addEventListener('input', () => {
  if (liveMode) return;
  currentTime = (scrubber.value / 1000) * maxTime;
  if (currentTime < maxTime - 0.1) {
    winnerShownForCurrentRace = false;
    if (winnerModal) winnerModal.classList.add('hidden');
  }
  playing = false;
  btnPlay.textContent = '▶';
});

// Playback Speed Presets
document.querySelectorAll('.speed-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    playbackSpeed = parseFloat(btn.dataset.speed);
    document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

// Camera Presets
document.querySelectorAll('.cam-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    cameraMode = btn.dataset.cam;
    document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

// Lane Separation Toggle
btnLanes.addEventListener('click', () => {
  laneSeparation = !laneSeparation;
  btnLanes.textContent = laneSeparation ? 'Lanes: Dual' : 'Lanes: Raw';
  btnLanes.classList.toggle('active', laneSeparation);
  showAlert(laneSeparation ? 'SIDE-BY-SIDE DUAL LANE ACTIVATED' : 'RAW TELEMETRY COORDINATES ACTIVATED', 'info', 2000);
});

// Track Switcher Dropdown
if (trackSwitcher) {
  trackSwitcher.addEventListener('change', (e) => {
    if (liveMode) return;
    loadTrack(e.target.value);
  });
}

// Winner Screen Actions
if (btnCloseWinner) {
  btnCloseWinner.addEventListener('click', () => {
    winnerModal.classList.add('hidden');
  });
}

if (btnReplayWinner) {
  btnReplayWinner.addEventListener('click', () => {
    winnerModal.classList.add('hidden');
    currentTime = 0;
    winnerShownForCurrentRace = false;
    playing = true;
    btnPlay.textContent = '⏸';
  });
}

if (btnSwitchTrackWinner) {
  btnSwitchTrackWinner.addEventListener('click', () => {
    winnerModal.classList.add('hidden');
    const nextTrackMap = {
      'oval': 'flowing',
      'flowing': 'tight',
      'tight': 'oval'
    };
    const nextKey = nextTrackMap[currentTrackKey] || 'flowing';
    loadTrack(nextKey);
  });
}

// Custom Replays Modal Opener
btnOpenPicker.addEventListener('click', () => {
  filePicker.style.display = 'flex';
  btnClosePicker.style.display = 'block';
});

btnClosePicker.addEventListener('click', () => {
  filePicker.style.display = 'none';
});

// Keyboard Shortcuts
function isEditableTarget(target) {
  if (!target) return false;
  const tag = typeof target.tagName === 'string' ? target.tagName.toLowerCase() : '';
  return tag === 'input' || tag === 'select' || tag === 'textarea' || tag === 'button' || Boolean(target.isContentEditable);
}

document.addEventListener('keydown', (e) => {
  if (isEditableTarget(e.target)) return;
  if (e.code === 'Space') { e.preventDefault(); btnPlay.click(); }
  if (e.code === 'KeyR') { btnRestart.click(); }
  if (e.code === 'KeyL') { btnLanes.click(); }
  if (e.code === 'BracketLeft') { btnStepBack?.click(); }
  if (e.code === 'BracketRight') { btnStepFwd?.click(); }
  if (e.code === 'Digit1') document.querySelector('[data-cam="battle"]')?.click();
  if (e.code === 'Digit2') document.querySelector('[data-cam="carA"]')?.click();
  if (e.code === 'Digit3') document.querySelector('[data-cam="carB"]')?.click();
  if (e.code === 'Digit4') document.querySelector('[data-cam="cockpit"]')?.click();
  if (e.code === 'Digit5') document.querySelector('[data-cam="top"]')?.click();
  if (e.code === 'ArrowRight') { currentTime = Math.min(currentTime + 1 / 30, maxTime); }
  if (e.code === 'ArrowLeft') { currentTime = Math.max(currentTime - 1 / 30, 0); }
  if (e.code === 'ArrowUp') {
    const speeds = [0.5, 1, 2, 4];
    const idx = speeds.indexOf(playbackSpeed);
    if (idx < speeds.length - 1) {
      document.querySelector(`[data-speed="${speeds[idx + 1]}"]`)?.click();
    }
  }
  if (e.code === 'ArrowDown') {
    const speeds = [0.5, 1, 2, 4];
    const idx = speeds.indexOf(playbackSpeed);
    if (idx > 0) {
      document.querySelector(`[data-speed="${speeds[idx - 1]}"]`)?.click();
    }
  }
});

// File picker inputs
function checkFilesReady() {
  btnLoad.disabled = !(fileA.files.length && fileB.files.length);
}
fileA.addEventListener('change', checkFilesReady);
fileB.addEventListener('change', checkFilesReady);

btnLoad.addEventListener('click', async () => {
  pickerError.textContent = '';
  try {
    const textA = await fileA.files[0].text();
    const textB = await fileB.files[0].text();
    replayA = parseReplay(JSON.parse(textA));
    replayB = parseReplay(JSON.parse(textB));

    if (replayA.track.meta.content_hash !== replayB.track.meta.content_hash) {
      throw new Error('Both replays must use the exact same track geometry.');
    }

    filePicker.style.display = 'none';
    startRace();
  } catch (err) {
    pickerError.textContent = err.message;
  }
});

// Quick Launch built-in sample replays
btnQuickLoad.addEventListener('click', async () => {
  pickerError.textContent = '';
  try {
    loadStatus.textContent = 'Fetching built-in replays…';
    const [resA, resB] = await Promise.all([
      fetch('./racer_a.json'),
      fetch('./racer_b.json')
    ]);
    if (!resA.ok || !resB.ok) {
      throw new Error('Failed to load sample replays from server.');
    }
    const [jsonA, jsonB] = await Promise.all([resA.json(), resB.json()]);
    replayA = parseReplay(jsonA);
    replayB = parseReplay(jsonB);

    filePicker.style.display = 'none';
    startRace();
  } catch (err) {
    pickerError.textContent = 'Could not load built-in files: ' + err.message;
  }
});

if (btnLiveConnect) {
  btnLiveConnect.addEventListener('click', () => {
    const url = liveUrl?.value?.trim();
    if (!url) {
      pickerError.textContent = 'Enter a live WebSocket URL.';
      return;
    }
    pickerError.textContent = '';
    filePicker.style.display = 'none';
    startLiveConnection(url);
  });
}

/** Start the race and transition loading overlay. */
function startRace() {
  loadStatus.textContent = 'Building 3D Circuit & F1 Models…';
  loadingOverlay.style.display = 'flex';
  loadingOverlay.classList.remove('hidden');

  requestAnimationFrame(() => {
    if (!scene) initThreeJS();
    loadRaceIntoScene();

    loadingOverlay.classList.add('hidden');
    setTimeout(() => { loadingOverlay.style.display = 'none'; }, 500);

    if (!isAnimating) {
      isAnimating = true;
      animate();
    }
  });
}

// Auto-Launch on Load
async function autoInit() {
  const liveQuery = new URLSearchParams(window.location.search).get('live');
  if (liveQuery) {
    let liveTarget = null;
    try { liveTarget = new URL(liveQuery, window.location.href); } catch (_) { /* invalid URL: fall through to manual entry */ }
    const localHosts = ['127.0.0.1', 'localhost', '[::1]'];
    if (liveTarget && ['ws:', 'wss:'].includes(liveTarget.protocol) && localHosts.includes(liveTarget.hostname)) {
      startLiveConnection(liveQuery);
      return;
    }
    if (liveUrl) liveUrl.value = liveQuery;
    pickerError.textContent = 'Auto-connect is limited to local ws:// or wss:// endpoints (127.0.0.1, localhost, [::1]). Review the URL and connect manually.';
    loadingOverlay.style.display = 'none';
    filePicker.style.display = 'flex';
    btnClosePicker.style.display = 'block';
    return;
  }
  // 1. Check embedded data (for single-file bundled HTML distributions)
  const dataA = document.getElementById('replay-data-a');
  const dataB = document.getElementById('replay-data-b');
  if (dataA && dataB) {
    try {
      replayA = parseReplay(JSON.parse(dataA.textContent));
      replayB = parseReplay(JSON.parse(dataB.textContent));
      startRace();
      return;
    } catch (e) {
      console.warn('Embedded data parse failed:', e);
    }
  }

  // 2. Attempt fetching built-in sample files
  try {
    const [resA, resB] = await Promise.all([
      fetch('./racer_a.json'),
      fetch('./racer_b.json')
    ]);
    if (resA.ok && resB.ok) {
      const [jsonA, jsonB] = await Promise.all([resA.json(), resB.json()]);
      replayA = parseReplay(jsonA);
      replayB = parseReplay(jsonB);
      startRace();
      return;
    }
  } catch (e) {
    console.info('Auto-fetch bypassed, showing file picker:', e);
  }

  // 3. Fallback to file picker
  loadingOverlay.style.display = 'none';
  filePicker.style.display = 'flex';
}

autoInit();
