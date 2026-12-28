/* The sound of a full grandstand, as samples: a roar, applause, cheers, whistles and horns. No audio output. */

import { randomFrom } from './random.js';

export const CROWD_SAMPLE_RATE = 16000; // A crowd has little above 8 kHz.
export const CROWD_LOOP_S = 14;
const LOUDNESS = 0.2;
const ROAR = [[520, 350, 1], [1050, 500, 0.7], [2500, 900, 0.3]]; // Frequency, width and strength of an open mouth's tones.
const CHEERS = 60;
const WHISTLES = 5;
const CLAPS_PER_S = 45;
const FANFARE = [[392, 0.16], [523, 0.16], [659, 0.16], [784, 0.34], [659, 0.16], [784, 0.7]]; // Hz and seconds.
const FANFARES_AT_S = [2, 9.5];

/** Return the crowd as samples that repeat without a seam. */
export function crowdLoop() {
  const random = randomFrom(11);
  const between = (low, high) => low + (high - low) * random();
  const length = CROWD_LOOP_S * CROWD_SAMPLE_RATE;
  const sound = new Float32Array(length);

  const noise = Float32Array.from({ length }, () => 2 * random() - 1);
  for (const [frequency, width, strength] of ROAR) {
    const r = Math.exp((-Math.PI * width) / CROWD_SAMPLE_RATE);
    const turn = 2 * r * Math.cos((2 * Math.PI * frequency) / CROWD_SAMPLE_RATE);
    let [last, before] = [0, 0];
    // The first lap round the loop settles the filter, so the last one ends as it began.
    for (let n = 0; n < 2 * length; n++) {
      [last, before] = [(1 - r) * noise[n % length] + turn * last - r * r * before, last];
      if (n >= length) sound[n - length] += strength * last * (1 + 0.35 * Math.sin((6 * Math.PI * n) / length + frequency));
    }
  }

  /** Add a tone made of harmonics. Its frequency and its strength follow its age, from 0 to 1. */
  const sing = (start, seconds, frequency, strength, harmonics) => {
    const wave = Float32Array.from({ length: 1024 }, (_, i) => (
      harmonics.reduce((sum, share, k) => sum + share * Math.sin((2 * Math.PI * (k + 1) * i) / 1024), 0)
    ));
    const count = Math.round(seconds * CROWD_SAMPLE_RATE);
    const first = Math.round(start * CROWD_SAMPLE_RATE);
    let phase = 0;
    for (let n = 0; n < count; n++) {
      phase += (1024 * frequency(n / count)) / CROWD_SAMPLE_RATE;
      sound[(first + n) % length] += strength(n / count) * wave[Math.floor(phase) % 1024];
    }
  };
  for (let i = 0; i < CHEERS; i++) {
    const [base, rise, loud] = [between(220, 520), between(0.2, 0.7), between(0.02, 0.07)];
    sing(between(0, CROWD_LOOP_S), between(0.5, 1.3), (age) => base * (1 + rise * Math.sin(Math.PI * age ** 0.7)),
      (age) => loud * Math.sin(Math.PI * age), [1, 0.8, 0.5, 0.2]);
  }
  for (let i = 0; i < WHISTLES; i++) {
    const base = between(1700, 2300);
    sing(between(0, CROWD_LOOP_S), between(0.4, 0.7), (age) => base * (1 + 0.35 * Math.sin(2 * Math.PI * age)),
      (age) => 0.05 * Math.sin(Math.PI * age), [1]);
  }
  for (const start of FANFARES_AT_S) {
    let at = start;
    for (const [frequency, seconds] of FANFARE) {
      sing(at, seconds, (age) => frequency * (1 + 0.006 * Math.sin(35 * age * seconds)),
        (age) => 0.075 * Math.min(1, 12 * age, 5 * (1 - age)), [1, 0.9, 0.8, 0.55, 0.35, 0.2]);
      at += seconds;
    }
  }
  for (let i = 0; i < CROWD_LOOP_S * CLAPS_PER_S; i++) {
    const [first, loud] = [Math.floor(between(0, length)), between(0.05, 0.25)];
    for (let n = 0; n < 160; n++) sound[(first + n) % length] += loud * Math.exp(-n / 30) * (2 * random() - 1);
  }

  const level = Math.sqrt(sound.reduce((sum, value) => sum + value * value, 0) / length);
  return sound.map((value) => Math.tanh((LOUDNESS * value) / level));
}
