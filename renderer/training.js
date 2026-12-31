/* What a driver's training looks like: its state in words, and the numbers behind its charts. */

import { lapTime } from './playback.js';

/** What the chart can show of each training update. */
export const MEASURES = {
  lap: { text: 'Laps finished', unit: '%', scale: 100, most: 100 },
  crash: { text: 'Crashes', unit: '%', scale: 100, most: 100 },
  off_track: { text: 'Time off the road', unit: '%', scale: 100, most: 100 },
  speed: { text: 'Speed', unit: ' km/h', scale: 3.6, most: null },
};

const BUSY = ['starting', 'running', 'stopping'];

export const millions = (steps) => (steps >= 1e5 ? `${(steps / 1e6).toFixed(1)} million` : steps.toLocaleString('en'));

/** Return whether the status of the training process is about this driver. */
export const isAbout = (status, run) => status.kind === 'training' && status.output_dir === run.path;

export const isTraining = (status, run) => isAbout(status, run) && BUSY.includes(status.state);

/** Return the state of a driver's training as a text and the share that is done, null while that is unknown. */
export function describeTraining(run, status) {
  const metrics = isAbout(status, run) ? status.metrics : {};
  const steps = metrics.budget_used ?? run.steps;
  const goal = metrics.budget_steps ?? run.budget_steps;
  const share = goal > 0 ? steps / goal : 0;
  if (isTraining(status, run)) {
    if (status.state === 'stopping') return { text: 'Saving what it has learned', share };
    if (metrics.budget_used !== undefined) return { text: `Practising: ${millions(steps)} of ${millions(goal)} steps`, share };
    if (metrics.teacher_round !== undefined) return { text: `Copying the teacher: round ${metrics.teacher_round} of ${metrics.teacher_rounds}`, share: null };
    return { text: steps > 0 ? 'Getting back on track' : 'Taking its first lesson from the teacher', share: null };
  }
  if (isAbout(status, run) && status.state === 'failed') return { text: `Training stopped by a problem: ${problemIn(status)}`, share };
  if (steps === 0) return { text: 'Has not learned anything yet', share };
  return { text: steps < goal ? `Stopped at ${millions(steps)} of ${millions(goal)} steps` : `Trained for ${millions(steps)} steps`, share };
}

/** Return the last thing a failed training said, which is where Python names the problem. */
export function problemIn(status) {
  return status.lines.findLast((line) => line.trim() !== '') ?? status.error;
}

/** Return the points of a chart in the units people read. Updates without a value, such as when no lap ended, are left out. */
export function chartPoints(rows, measure) {
  return rows.filter((row) => row[measure] !== null).map((row) => ({ steps: row.steps, value: row[measure] * MEASURES[measure].scale }));
}

/** Return round values from 0 up to at least `most`, for the lines behind a chart. */
export function ticks(most) {
  const rough = Math.max(most, 1e-9) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].find((size) => size * power >= rough * 0.999) * power;
  return Array.from({ length: Math.ceil((most / step) * 0.999) + 1 }, (_, i) => i * step);
}

/** Return a function that places a track's points in the middle of a square picture. */
export function fitTrack(centerline, width, margin) {
  const [xs, ys] = [0, 1].map((axis) => centerline.map((point) => point[axis]));
  const [left, top] = [Math.min(...xs), Math.max(...ys)];
  const [wide, high] = [Math.max(...xs) - left, top - Math.min(...ys)];
  const side = width - 2 * margin;
  const scale = side / Math.max(wide, high);
  const [padX, padY] = [(width - scale * wide) / 2, (width - scale * high) / 2];
  return (x, y) => [padX + scale * (x - left), padY + scale * (top - y)];
}

/** Turn a saved lap into the form the game plays laps in. */
export function playable({ tick_hz, frames, result }) {
  const fields = ['x', 'y', 'heading', 'speed', 'steer'];
  return {
    format: { tick_hz, fields },
    lap: { frames: frames.map((frame) => [frame.x, frame.y, frame.heading, frame.speed, frame.steering_command]) },
    seconds: (frames.length - 1) / tick_hz,
    result,
  };
}

/** Return a saved lap in words. */
/** Name a lap the player saved in the game by its time and date. */
export function describeSavedLap({ lap_time_s: seconds, driven }) {
  const [, year, month, day, hour, minute] = driven.match(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)/);
  const date = new Date(year, month - 1, day).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
  return `Your ${lapTime(seconds)}, ${date} ${hour}:${minute}`;
}

export function describeLap({ status, lap_time_s: seconds, distance_m: metres }) {
  if (status === 'finished') return lapTime(seconds);
  return `got ${metres < 1000 ? `${Math.round(metres)} m` : `${(metres / 1000).toFixed(1)} km`} far`;
}
