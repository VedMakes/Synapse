/* A V10 engine: which gear and revs a car would be in, and short loops of what that sounds like. No audio output. */

import { randomFrom } from './random.js';

export const REDLINE_RPM = 12000; // Real ones reached 19000, which sounds like a toy through small speakers.
export const LOOP_RPMS = [3000, 4500, 6000, 8000, 10000, 12000];
const IDLE_RPM = 3000;
const LAUNCH_RPM = 6000; // A slipping clutch keeps the revs up from a standstill.
const GEAR_TOPS_MPS = [12, 18, 25, 32, 39, 46, 53, 62]; // Speed at the redline in each gear.
const SHIFT_UP = 0.97;
const SHIFT_DOWN = 0.8; // Of the lower gear's top speed, so a shift up is never undone at once.
const SHIFT_S = 0.07;

/** An automatic gearbox that only makes sound: the car's physics has no gears. */
export class Gearbox {
  constructor() {
    this.gear = 1;
    this.shifting = 0;
    this.blip = 0;
  }

  /** Return the revs, the load from 0 (coasting) to 1 (full throttle), and whether it just shifted up. */
  update(speed, pedal, seconds) {
    const before = this.gear;
    while (this.gear < GEAR_TOPS_MPS.length && speed > SHIFT_UP * GEAR_TOPS_MPS[this.gear - 1]) this.gear += 1;
    while (this.gear > 1 && speed < SHIFT_DOWN * GEAR_TOPS_MPS[this.gear - 2]) this.gear -= 1;
    this.shifting = Math.max(0, this.shifting - seconds);
    if (this.gear !== before) {
      this.shifting = SHIFT_S;
      this.blip = Number(this.gear < before); // The throttle closes to shift up and opens to shift down.
    }
    const throttle = Math.max(0, pedal);
    const clutch = this.gear === 1 ? IDLE_RPM + throttle * (LAUNCH_RPM - IDLE_RPM) : IDLE_RPM;
    const rpm = Math.min(REDLINE_RPM, Math.max(clutch, (REDLINE_RPM * speed) / GEAR_TOPS_MPS[this.gear - 1]));
    return { rpm, load: this.shifting > 0 ? this.blip : throttle, shiftedUp: this.gear > before };
  }
}

const LOOP_S = 1;
const CYLINDERS_PER_BANK = 5;
const BANK_OFFSET = 98 / 720; // Of a cycle. 72 degrees would fire evenly; off that, each bank growls an octave lower.
const BANGS_PER_CYCLE = 2 * CYLINDERS_PER_BANK;
const PIPE_ECHO_S = [0.0027, 0.0031]; // There and back along each bank's exhaust.
const PIPE_REFLECTION = 0.62;
const PIPE_DAMPING = 0.45;
const LOUDNESS = 0.2;

/**
 * Return one engine sound as samples that repeat without a seam: a train of bangs through two exhaust pipes.
 * It starts at the start of an engine cycle, so loops for different revs played at the same revs stay in step.
 */
export function engineLoop(rpm, onThrottle, sampleRate) {
  const random = randomFrom(rpm + Number(onThrottle));
  const cycles = Math.round((LOOP_S * rpm) / 120);
  const length = Math.round((cycles * 120 * sampleRate) / rpm);
  const cycle = length / cycles;
  const rise = Math.max(1.5, (0.16 * cycle) / BANGS_PER_CYCLE);
  const sound = new Float32Array(length);

  PIPE_ECHO_S.forEach((echo, bank) => {
    const bangs = new Float32Array(length);
    const strengths = Array.from({ length: CYLINDERS_PER_BANK }, () => 0.9 + 0.2 * random());
    for (let i = 0; i < cycles * CYLINDERS_PER_BANK; i++) {
      const start = (i / CYLINDERS_PER_BANK + bank * BANK_OFFSET) * cycle;
      // Off the throttle little fuel burns, unevenly, with the odd pop.
      const burn = onThrottle ? 0.93 + 0.14 * random() : (random() < 0.03 ? 2.2 : 0.25 + 0.6 * random());
      const strength = burn * strengths[i % CYLINDERS_PER_BANK];
      for (let n = Math.ceil(start); n < start + 10 * rise; n++) {
        const age = (n - start) / rise;
        bangs[n % length] += strength * age * Math.exp(1 - age) * (0.85 + 0.3 * random());
      }
    }
    const delay = Math.round(echo * sampleRate);
    const pipe = new Float32Array(length);
    let damped = 0;
    // The first lap round the loop fills the pipe, so the last one ends as it began.
    for (let n = 0; n < 3 * length; n++) {
      damped += (1 - PIPE_DAMPING) * (pipe[(n + length - delay) % length] - damped);
      pipe[n % length] = bangs[n % length] - PIPE_REFLECTION * damped;
    }
    for (let n = 0; n < length; n++) sound[n] += pipe[n];
  });

  const centre = (samples) => {
    const mean = samples.reduce((sum, value) => sum + value, 0) / length;
    return samples.map((value) => value - mean);
  };
  const level = (samples) => Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / length);
  const smooth = centre(sound);
  const drive = (onThrottle ? 1.1 : 0.7) / level(smooth);
  const rough = centre(smooth.map((value) => Math.tanh(drive * value)));
  const volume = LOUDNESS / level(rough);
  return rough.map((value) => value * volume);
}

export const THUMPS_PER_S = 20;
const THUMP_LOOP_S = 2;
const THUMP_S = 0.045;

/** Return the exhaust's bassy thumps at the redline, uneven in strength and timing, as samples that repeat without a seam. */
export function thumpLoop(sampleRate) {
  const random = randomFrom(5);
  const length = THUMP_LOOP_S * sampleRate;
  const thumps = new Float32Array(length);
  for (let i = 0; i < THUMP_LOOP_S * THUMPS_PER_S; i++) {
    const start = Math.round(((i + 0.3 * random()) * sampleRate) / THUMPS_PER_S);
    const strength = 0.45 + 0.55 * random();
    let phase = 0;
    for (let n = 0; n < THUMP_S * sampleRate; n++) {
      const age = n / (THUMP_S * sampleRate);
      phase += (2 * Math.PI * (70 + 130 * Math.exp(-5 * age))) / sampleRate; // The pitch drops as the gas expands.
      const crack = 0.35 * (2 * random() - 1) * Math.exp(-25 * age);
      thumps[(start + n) % length] += strength * (1 - age) * Math.exp(-2 * age) * Math.tanh(2 * Math.sin(phase) + crack);
    }
  }
  return thumps;
}
