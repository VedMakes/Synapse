/* What the driver hears, made in the browser from noise and the engine's loops: there are no sound files. */

import { LOOP_RPMS, REDLINE_RPM, engineLoop, thumpLoop } from './engine.js';
import { clamp } from './physics.js';
import { randomFrom } from './random.js';

const MUTE_KEY = 'synapse-muted';
const SMOOTH_S = 0.025;
const ECHO_S = 1.3;
const VOLUME = 0.8;

/** Return each loop's share at these revs: the two nearest blend, at constant power. */
function blend(rpm) {
  const above = Math.max(1, LOOP_RPMS.findIndex((value) => value >= rpm));
  const [low, high] = [LOOP_RPMS[above - 1], LOOP_RPMS[above]];
  const t = clamp((rpm - low) / (high - low), 0, 1);
  return LOOP_RPMS.map((_, i) => (i === above - 1 ? Math.sqrt(1 - t) : i === above ? Math.sqrt(t) : 0));
}

/** The sound of one car, played into an audio context. */
export class CarSound {
  constructor(context) {
    this.context = context;
    const limiter = new DynamicsCompressorNode(context, { threshold: -14, ratio: 6, attack: 0.004, release: 0.15 });
    this.volume = new GainNode(context, { gain: VOLUME });
    limiter.connect(this.volume).connect(context.destination);
    this.out = new GainNode(context);
    this.out.connect(limiter);
    const echo = new GainNode(context, { gain: 0 });
    this.echo = echo.gain;
    this.out.connect(echo).connect(new ConvolverNode(context, { buffer: this.echoes() })).connect(limiter);

    const thumps = new AudioBufferSourceNode(context, { buffer: this.buffer([thumpLoop(context.sampleRate)]), loop: true });
    const thumping = new GainNode(context, { gain: 0 });
    thumps.connect(thumping).connect(this.out);
    thumps.start();
    this.thumps = { rate: thumps.playbackRate, gain: thumping.gain };

    const noise = this.buffer([this.noise(2)]);
    const hiss = (type, frequency, Q) => {
      const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
      const gain = new GainNode(context, { gain: 0 });
      const filter = new BiquadFilterNode(context, { type, frequency, Q });
      source.connect(filter).connect(gain).connect(this.out);
      source.start();
      return { gain: gain.gain, frequency: filter.frequency };
    };
    this.wind = hiss('bandpass', 300, 0.6);
    this.rumble = hiss('lowpass', 160, 1);
    this.squeal = [hiss('bandpass', 950, 14), hiss('bandpass', 1420, 18)];

    this.engine = new BiquadFilterNode(context, { type: 'lowpass', frequency: 3500, Q: 0.5 });
    const body = new BiquadFilterNode(context, { type: 'lowshelf', frequency: 450, gain: 7 });
    this.engine.connect(body).connect(this.out);
    const start = context.currentTime + 0.05; // Together, so the loops stay in step.
    this.loops = [false, true].map((onThrottle) => LOOP_RPMS.map((rpm) => {
      const buffer = this.buffer([engineLoop(rpm, onThrottle, context.sampleRate)]);
      const source = new AudioBufferSourceNode(context, { buffer, loop: true });
      const gain = new GainNode(context, { gain: 0 });
      source.connect(gain).connect(this.engine);
      source.start(start);
      return { rpm, rate: source.playbackRate, gain: gain.gain };
    }));
  }

  buffer(channels) {
    const { sampleRate } = this.context;
    const buffer = new AudioBuffer({ length: channels[0].length, numberOfChannels: channels.length, sampleRate });
    channels.forEach((samples, i) => buffer.copyToChannel(samples, i));
    return buffer;
  }

  noise(seconds, seed = 1) {
    const random = randomFrom(seed);
    return Float32Array.from({ length: seconds * this.context.sampleRate }, () => 2 * random() - 1);
  }

  /** The echoes of a single clap in a tunnel. */
  echoes() {
    const fade = (samples) => samples.map((value, i) => value * Math.exp((-6 * i) / samples.length));
    return this.buffer([fade(this.noise(ECHO_S, 2)), fade(this.noise(ECHO_S, 3))]);
  }

  /** Follow the car: speeds in m/s, `slide` sideways at the rear wheels, `rough` and `indoors` from 0 to 1. */
  update({ rpm, load, shiftedUp, speed, slide, rough, indoors }) {
    const set = (param, value) => param.setTargetAtTime(value, this.context.currentTime, SMOOTH_S);
    const shares = blend(rpm);
    const loudness = 0.45 + (0.55 * rpm) / REDLINE_RPM;
    this.loops.forEach((loops, onThrottle) => loops.forEach((loop, i) => {
      set(loop.rate, rpm / loop.rpm);
      set(loop.gain, loudness * shares[i] * (onThrottle ? Math.sqrt(load) : 0.55 * Math.sqrt(1 - load)));
    }));
    // The exhaust thumps along under power, and hardest when the driver lifts off at high revs.
    const revs = rpm / REDLINE_RPM;
    set(this.thumps.rate, 0.5 + 0.5 * revs);
    set(this.thumps.gain, revs * (0.65 - 0.35 * load));
    if (shiftedUp) this.bang(0.45, 0.16);
    const fast = speed / 60;
    const squeal = clamp((Math.abs(slide) - 1.5) / 5, 0, 1);
    // Wind rises in pitch as well as loudness, and never blows quite evenly.
    const now = this.context.currentTime;
    const gust = 1 + 0.15 * Math.sin(1.7 * now) + 0.1 * Math.sin(4.3 * now);
    set(this.wind.gain, 0.6 * gust * fast ** 1.5);
    set(this.wind.frequency, 300 + 700 * gust * fast);
    set(this.rumble.gain, 1.1 * rough * Math.min(1, 2 * fast));
    this.squeal.forEach(({ gain }, i) => set(gain, (0.9 - 0.3 * i) * squeal));
    set(this.echo, 0.35 * indoors);
  }

  /** Hit a wall at this speed. */
  thud(speed) {
    this.bang(clamp(speed / 35, 0.2, 0.7), 0.4);
  }

  /** One deep bang that fades over some seconds. */
  bang(volume, seconds) {
    const { context } = this;
    const now = context.currentTime;
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(volume, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + seconds);
    gain.connect(this.out);
    const boom = new OscillatorNode(context, { frequency: 110 });
    boom.frequency.exponentialRampToValueAtTime(35, now + 0.75 * seconds);
    const crunch = new AudioBufferSourceNode(context, { buffer: this.buffer([this.noise(1, 4)]) });
    boom.connect(gain);
    crunch.connect(new BiquadFilterNode(context, { type: 'lowpass', frequency: 900 })).connect(gain);
    for (const source of [boom, crunch]) {
      source.start(now);
      source.stop(now + seconds);
    }
  }
}

/** Sound for a page. Browsers allow none before the player's first key or click, so it starts silent. */
export class Speakers {
  constructor() {
    this.car = null;
    this.muted = localStorage.getItem(MUTE_KEY) === 'true';
    const begin = () => {
      this.car ??= new CarSound(new AudioContext());
      this.apply();
    };
    for (const type of ['keydown', 'pointerdown']) addEventListener(type, begin, { once: true });
    document.addEventListener('visibilitychange', () => this.apply());
  }

  apply() {
    if (this.car === null) return;
    if (this.muted || document.hidden) this.car.context.suspend();
    else this.car.context.resume();
  }

  /** Switch the sound on or off, and return whether it is now off. */
  toggle() {
    this.muted = !this.muted;
    localStorage.setItem(MUTE_KEY, this.muted);
    this.apply();
    return this.muted;
  }
}
