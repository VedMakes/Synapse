/* What a driver hears, made in the browser from noise and generated loops: there are no sound files. */

import { CROWD_LOOP_S, CROWD_SAMPLE_RATE, crowdLoop } from './crowd.js';
import { LOOP_RPMS, REDLINE_RPM, engineLoop, thumpLoop } from './engine.js';
import { hear } from './hearing.js';
import { clamp } from './physics.js';
import { randomFrom } from './random.js';

const MUTE_KEY = 'synapse-muted';
const SMOOTH_S = 0.025;
const ECHO_S = 1.3;
const VOLUME = 0.8;
const RIVAL_RPMS = [4500, 8000, 12000]; // Of the loops, enough for a car outside.
const RIVAL_VOLUME = 1.2;
const CROWD_VOLUME = 1.8;
const EARSHOT_M = 450;
const CEILING_RANGE = 4; // The loudest level the curve covers.
const RIVAL_DOPPLER = 3;

/** Return the share at these revs of loops made for each of `rpms`: the two nearest blend, at constant power. */
function blend(rpm, rpms) {
  const above = Math.max(1, rpms.findIndex((value) => value >= rpm));
  const [low, high] = [rpms[above - 1], rpms[above]];
  const t = clamp((rpm - low) / (high - low), 0, 1);
  return rpms.map((_, i) => (i === above - 1 ? Math.sqrt(1 - t) : i === above ? Math.sqrt(t) : 0));
}

/** Return a curve that passes levels up to 0.8 unchanged and bends louder ones to stay below 1. */
function softCeiling() {
  return Float32Array.from({ length: 4097 }, (_, i) => {
    const level = CEILING_RANGE * (i / 2048 - 1);
    const over = Math.max(0, Math.abs(level) - 0.8);
    return Math.sign(level) * (Math.min(Math.abs(level), 0.8) + 0.2 * Math.tanh(over / 0.2));
  });
}

/** Return a switch that connects two nodes. The browser does no work for what is disconnected. */
function link(from, to) {
  let connected = false;
  return (wanted) => {
    if (wanted === connected) return;
    connected = wanted;
    if (wanted) from.connect(to);
    else from.disconnect(to);
  };
}

/** Let these settings change once per block of 128 samples: working them out for every sample is slow. */
function inBlocks(...params) {
  for (const param of params) param.automationRate = 'k-rate';
}

/** The waveforms that every voice shares, made once for an audio context. */
class Sounds {
  constructor(context, crowd) {
    this.context = context;
    this.targets = new Map();
    this.noise = this.buffer([this.hiss(2, 1)]);
    // The echoes of a single clap in a tunnel.
    const fade = (samples) => samples.map((value, i) => value * Math.exp((-6 * i) / samples.length));
    this.echoes = this.buffer([fade(this.hiss(ECHO_S, 2)), fade(this.hiss(ECHO_S, 3))]);
    this.thumps = this.buffer([thumpLoop(context.sampleRate)]);
    this.engine = [false, true].map((onThrottle) => (
      new Map(LOOP_RPMS.map((rpm) => [rpm, this.buffer([engineLoop(rpm, onThrottle, context.sampleRate)])]))
    ));
    this.crowd = this.buffer([crowd], CROWD_SAMPLE_RATE);
  }

  buffer(channels, sampleRate = this.context.sampleRate) {
    const buffer = new AudioBuffer({ length: channels[0].length, numberOfChannels: channels.length, sampleRate });
    channels.forEach((samples, i) => buffer.copyToChannel(samples, i));
    return buffer;
  }

  hiss(seconds, seed) {
    const random = randomFrom(seed);
    return Float32Array.from({ length: seconds * this.context.sampleRate }, () => 2 * random() - 1);
  }

  /** Move a setting smoothly, so that it never clicks. */
  set(param, value) {
    if (this.targets.get(param) === value) return; // A setting at rest costs nothing.
    this.targets.set(param, value);
    param.setTargetAtTime(value, this.context.currentTime, SMOOTH_S);
  }

  /** Repeat a buffer into a node, silently at first. Return its rate and gain. */
  loop(buffer, out, { at = 0, offset = 0 } = {}) {
    const source = new AudioBufferSourceNode(this.context, { buffer, loop: true });
    const gain = new GainNode(this.context, { gain: 0 });
    source.connect(gain).connect(out);
    source.start(at, offset);
    return { rate: source.playbackRate, gain: gain.gain };
  }

  /** Return a volume that starts now and fades to nothing. */
  fading(out, volume, seconds) {
    const { context } = this;
    const now = context.currentTime;
    const gain = new GainNode(context, { gain: 0 });
    gain.gain.setValueAtTime(volume, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + seconds);
    gain.connect(out);
    return gain;
  }

  /** One deep bang that fades over some seconds. */
  bang(out, volume, seconds) {
    const { context } = this;
    const now = context.currentTime;
    const gain = this.fading(out, volume, seconds);
    const boom = new OscillatorNode(context, { frequency: 110 });
    boom.frequency.exponentialRampToValueAtTime(35, now + 0.75 * seconds);
    const crunch = new AudioBufferSourceNode(context, { buffer: this.noise });
    boom.connect(gain);
    crunch.connect(new BiquadFilterNode(context, { type: 'lowpass', frequency: 900 })).connect(gain);
    for (const source of [boom, crunch]) {
      source.start(now);
      source.stop(now + seconds);
    }
  }
}

/** One car's engine and exhaust. It blends the loops for `rpms`: more of them sound better and cost more. */
class Engine {
  constructor(sounds, out, rpms) {
    this.rpms = rpms;
    this.sounds = sounds;
    this.out = out;
    this.thumps = sounds.loop(sounds.thumps, out);
    const tone = new BiquadFilterNode(sounds.context, { type: 'lowpass', frequency: 3500, Q: 0.5 });
    const body = new BiquadFilterNode(sounds.context, { type: 'lowshelf', frequency: 450, gain: 7 });
    tone.connect(body).connect(out);
    const at = sounds.context.currentTime + 0.05; // Together, so the loops stay in step.
    this.loops = sounds.engine.map((buffers) => rpms.map((rpm) => sounds.loop(buffers.get(rpm), tone, { at })));
  }

  /** Follow the gearbox. `pitch` scales every frequency. */
  update({ rpm, load, shiftedUp }, pitch) {
    const { sounds } = this;
    const revs = rpm / REDLINE_RPM;
    const shares = blend(rpm, this.rpms);
    this.loops.forEach((loops, onThrottle) => loops.forEach((loop, i) => {
      sounds.set(loop.rate, (pitch * rpm) / this.rpms[i]);
      sounds.set(loop.gain, (0.45 + 0.55 * revs) * shares[i] * (onThrottle ? Math.sqrt(load) : 0.55 * Math.sqrt(1 - load)));
    }));
    // The exhaust thumps along under power, and hardest when the driver lifts off at high revs.
    sounds.set(this.thumps.rate, pitch * (0.5 + 0.5 * revs));
    sounds.set(this.thumps.gain, revs * (0.65 - 0.35 * load));
    if (shiftedUp) sounds.bang(this.out, 0.45, 0.16);
  }
}

/** The car the player is in: its engine, and the wind, tyres and ground around it. */
class OwnCar {
  constructor(sounds, out) {
    this.sounds = sounds;
    this.out = out;
    this.engine = new Engine(sounds, out, LOOP_RPMS);
    const hiss = (type, frequency, Q) => {
      const filter = new BiquadFilterNode(sounds.context, { type, frequency, Q });
      inBlocks(filter.frequency);
      filter.connect(out);
      return { gain: sounds.loop(sounds.noise, filter).gain, frequency: filter.frequency };
    };
    this.wind = hiss('bandpass', 300, 0.6);
    this.rumble = hiss('lowpass', 160, 1);
    this.squeal = [hiss('bandpass', 950, 14), hiss('bandpass', 1420, 18)];
  }

  /** Follow the car: speeds in m/s, `slide` sideways at the rear wheels, `rough` from 0 to 1. */
  update({ engine, voice = 1, speed, slide, rough }) {
    const { sounds } = this;
    this.engine.update(engine, voice);
    const fast = speed / 60;
    // Wind rises in pitch as well as loudness, and never blows quite evenly.
    const now = sounds.context.currentTime;
    const gust = 1 + 0.15 * Math.sin(1.7 * now) + 0.1 * Math.sin(4.3 * now);
    sounds.set(this.wind.gain, 0.6 * gust * fast ** 1.5);
    sounds.set(this.wind.frequency, 300 + 700 * gust * fast);
    sounds.set(this.rumble.gain, 1.1 * rough * Math.min(1, 2 * fast));
    const squeal = clamp((Math.abs(slide) - 1.5) / 5, 0, 1);
    this.squeal.forEach(({ gain }, i) => sounds.set(gain, (0.9 - 0.3 * i) * squeal));
  }
}

/** Somewhere around the listener: what plays into `input` comes from there, quieter and duller with distance. */
class Place {
  constructor(sounds, out, loudness, options) {
    this.sounds = sounds;
    this.loudness = loudness;
    this.input = new BiquadFilterNode(sounds.context, { type: 'lowpass', Q: 0 });
    this.panner = new PannerNode(sounds.context, { distanceModel: 'inverse', ...options });
    this.volume = new GainNode(sounds.context, { gain: 0 });
    inBlocks(this.input.frequency, this.panner.positionX, this.panner.positionZ);
    this.input.connect(this.panner).connect(this.volume);
    this.hear = link(this.volume, out);
  }

  move({ ahead, right, distance }) {
    const { sounds, panner } = this;
    sounds.set(panner.positionX, right);
    sounds.set(panner.positionZ, -ahead);
    sounds.set(this.input.frequency, 9000 / (1 + distance / 40));
    // Fades to nothing at the edge of earshot, so that leaving it makes no click.
    sounds.set(this.volume.gain, this.loudness * clamp(4 * (1 - distance / EARSHOT_M), 0, 1));
    this.hear(distance < EARSHOT_M);
  }

  silence() {
    this.hear(false);
  }
}

/** Another car on the track. */
class Rival {
  constructor(sounds, out) {
    this.place = new Place(sounds, out, RIVAL_VOLUME, { panningModel: 'HRTF', refDistance: 16 });
    this.engine = new Engine(sounds, this.place.input, RIVAL_RPMS);
  }

  update(listener, car) {
    const heard = hear(listener, car, listener.speed > 0 ? RIVAL_DOPPLER : 1); // Beside the track, the real effect is strong.
    this.place.move(heard);
    this.engine.update(car.engine, car.voice * heard.pitch);
  }
}

/** The fans in one grandstand. */
class Crowd {
  constructor(sounds, out, index) {
    this.sounds = sounds;
    this.place = new Place(sounds, out, CROWD_VOLUME, { panningModel: 'equalpower', refDistance: 25, rolloffFactor: 1.2 });
    // Each stand is at another point of the loop, so that no two cheer together.
    this.cheers = sounds.loop(sounds.crowd, this.place.input, { offset: (index * 0.38 * CROWD_LOOP_S) % CROWD_LOOP_S });
    this.cheers.gain.value = 1;
  }

  update(listener, stand) {
    const heard = hear(listener, { ...stand, heading: 0, speed: 0 });
    this.place.move(heard);
    this.sounds.set(this.cheers.rate, heard.pitch);
  }
}

/** Everything heard from one car on the track, played into an audio context. */
export class Soundscape {
  constructor(context, crowd = crowdLoop()) {
    this.context = context;
    this.sounds = new Sounds(context, crowd);
    const limiter = new DynamicsCompressorNode(context, { threshold: -14, ratio: 6, attack: 0.004, release: 0.15 });
    this.volume = new GainNode(context, { gain: 0 });
    // Leaves one car as it is, and rounds off the peaks when a whole pack would be too loud to play.
    const ceiling = new WaveShaperNode(context, { curve: softCeiling() });
    limiter.connect(this.volume).connect(ceiling).connect(context.destination);
    this.crowdOut = limiter;
    this.carsOut = new GainNode(context); // A tunnel echoes the cars.
    this.carsOut.connect(limiter);
    const echo = new GainNode(context, { gain: 0.35 });
    this.echo = link(this.carsOut, echo);
    echo.connect(new ConvolverNode(context, { buffer: this.sounds.echoes })).connect(limiter);
    this.ownOut = new GainNode(context);
    this.ownOut.connect(this.carsOut);
    this.car = new OwnCar(this.sounds, this.ownOut);
    this.rivals = [];
    this.crowds = [];
  }

  /**
   * Follow the race from the player's car, or without one from a `listener` beside the track. Cars have x, y, heading, speed, `engine` from their gearbox, and a `voice`
   * that scales their pitch. Stands have x and y.
   */
  update({ car = null, listener = car, rivals = [], stands, indoors }) {
    this.sounds.set(this.volume.gain, VOLUME / CEILING_RANGE);
    this.echo(indoors);
    this.sounds.set(this.ownOut.gain, car ? 1 : 0);
    if (car) this.car.update(car);
    const place = (voices, sources, make) => {
      while (voices.length < sources.length) voices.push(make(voices.length));
      voices.forEach((voice, i) => (i < sources.length ? voice.update(listener, sources[i]) : voice.place.silence()));
    };
    place(this.rivals, rivals, () => new Rival(this.sounds, this.carsOut));
    place(this.crowds, stands, (index) => new Crowd(this.sounds, this.crowdOut, index));
  }

  /** The player's car hits a wall at this speed. */
  thud(speed) {
    this.sounds.bang(this.carsOut, clamp(speed / 35, 0.2, 0.7), 0.4);
  }

  /** A short tone, such as a countdown's. */
  beep(frequency) {
    const { context } = this;
    const tone = new OscillatorNode(context, { type: 'triangle', frequency });
    tone.connect(this.sounds.fading(this.crowdOut, 0.5, 0.35));
    tone.start();
    tone.stop(context.currentTime + 0.35);
  }

  /** Fade out until the next update. */
  silence() {
    this.sounds.set(this.volume.gain, 0);
  }
}

/** Sound for a page. Browsers allow none before the player's first key or click, so it starts silent. */
export class Speakers {
  constructor() {
    this.scape = null;
    const crowd = crowdLoop(); // Made while the page loads, so that the first key press doesn't wait for it.
    this.muted = localStorage.getItem(MUTE_KEY) === 'true';
    const begin = () => {
      this.scape ??= new Soundscape(new AudioContext(), crowd);
      this.apply();
    };
    for (const type of ['keydown', 'pointerdown']) addEventListener(type, begin, { once: true });
    document.addEventListener('visibilitychange', () => this.apply());
  }

  apply() {
    if (this.scape === null) return;
    if (this.muted || document.hidden) this.scape.context.suspend();
    else this.scape.context.resume();
  }

  /** Switch the sound on or off, and return whether it is now off. */
  toggle() {
    this.muted = !this.muted;
    localStorage.setItem(MUTE_KEY, this.muted);
    this.apply();
    return this.muted;
  }
}
