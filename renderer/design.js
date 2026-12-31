/* What a driver is made of: how the Workshop names, limits and changes a driver's sensors and wishes. */

export const MAX_ANGLE = 90;
export const MAX_SENSORS = 16;
export const SNAP = 5;

/**
 * The ten rewards, as wishes. `most` is the strongest weight a slider gives, with its sign.
 * Half of a slider is a quarter of `most`, so small weights can be set precisely.
 */
export const WISHES = {
  progress: { text: 'Wants to move forward', most: 100 },
  lap_complete: { text: 'Wants to finish the lap', most: 100 },
  speed: { text: 'Loves speed', most: 5 },
  curvature_matched_speed: { text: 'Matches its speed to the corner', most: 5 },
  checkpoint: { text: 'Enjoys reaching new parts of the track', most: 10 },
  crash: { text: 'Fears the walls', most: -20 },
  off_track: { text: 'Hates leaving the road', most: -5 },
  stuck: { text: 'Hates getting stuck', most: -20 },
  time: { text: 'Is in a hurry', most: -1 },
  steer_smoothness: { text: 'Steers smoothly', most: -0.5 },
};

/** Ready-made characters, as differences from the default one. */
export const STYLES = {
  Balanced: {},
  Careful: { crash: -10, off_track: -1.5, steer_smoothness: -0.05 },
  Aggressive: { crash: -1, off_track: -0.1, speed: 0.1, time: -0.05 },
};

export function sliderOf(name, weight) {
  return Math.round(100 * Math.sqrt(Math.min(1, Math.max(0, weight / WISHES[name].most))));
}

export function weightOf(name, slider) {
  return Number(((slider / 100) ** 2 * WISHES[name].most).toPrecision(2)) || 0;
}

export function styleOf(weights, defaults) {
  return Object.keys(STYLES).find((style) => Object.entries({ ...defaults, ...STYLES[style] }).every(([name, value]) => weights[name] === value));
}

/** Return the angle nearest to `wanted` that a sensor can turn to: on a step, in range, and free. The front one stays. */
export function turnSensor(angles, index, wanted) {
  const taken = angles.filter((_, i) => i !== index);
  const free = [];
  for (let angle = -MAX_ANGLE; angle <= MAX_ANGLE; angle += SNAP) if (!taken.includes(angle)) free.push(angle);
  if (angles[index] === 0) return 0;
  return free.reduce((best, angle) => (Math.abs(angle - wanted) < Math.abs(best - wanted) ? angle : best));
}

/** Return the angle in the middle of the widest gap between the sensors. */
export function newSensor(angles) {
  const sorted = [...angles].sort((a, b) => a - b);
  const gaps = sorted.slice(1).map((angle, i) => [angle - sorted[i], (angle + sorted[i]) / 2]);
  gaps.push([2 * (MAX_ANGLE - sorted.at(-1)), MAX_ANGLE], [2 * (sorted[0] + MAX_ANGLE), -MAX_ANGLE]);
  const [, middle] = gaps.reduce((widest, gap) => (gap[0] > widest[0] ? gap : widest));
  return turnSensor([...angles, NaN], angles.length, middle);
}

export function parseAngles(text) {
  const angles = text.split(',').map((part) => (part.trim() === '' ? NaN : Number(part)));
  if (angles.length > MAX_SENSORS || angles.some((angle) => !(Math.abs(angle) <= MAX_ANGLE)) || new Set(angles).size < angles.length || !angles.includes(0)) {
    throw new Error(`Give 1 to ${MAX_SENSORS} different angles from -${MAX_ANGLE} to ${MAX_ANGLE}, with 0 among them.`);
  }
  return angles;
}

export function describeSensor(angle) {
  return angle === 0 ? 'Straight ahead' : `${Math.abs(angle)}° to the ${angle > 0 ? 'left' : 'right'}`;
}

/** Return `name`, or the first free one of name-2, name-3 and so on. */
export function freeName(name, taken) {
  const base = name.replace(/-\d+$/, '');
  if (!taken.includes(name)) return name;
  for (let number = 2; ; number += 1) if (!taken.includes(`${base}-${number}`)) return `${base}-${number}`;
}
