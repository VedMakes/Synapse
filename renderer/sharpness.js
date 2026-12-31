/* How sharp the picture is: as sharp as the screen, unless this computer cannot draw that smoothly. */

const SMOOTH_S = 1 / 45; // It is too slow when most frames take longer than this.
const WATCH_S = 3; // How long they must be slow for.
const LONGEST_S = 1; // No frame counts for more of that time, as the tab may have been hidden.
const STEP = 0.7; // Half as many pixels.
const LOWEST = 0.5;
const HELPED = 0.9; // Fewer pixels must shorten the frames to this, or something else is slow.

export class Sharpness {
  constructor() {
    Object.assign(this, { scale: 1, time: 0, frames: [], before: null, settled: false });
  }

  /** Note how long a frame took, and return whether the `scale` of the picture's resolution has changed. */
  note(seconds) {
    if (this.settled) return false;
    this.time += Math.min(seconds, LONGEST_S);
    this.frames.push(seconds);
    if (this.time < WATCH_S) return false;
    const usual = this.frames.sort((a, b) => a - b)[Math.floor(this.frames.length / 2)];
    Object.assign(this, { time: 0, frames: [] });

    if (this.before !== null && usual > this.before.usual * HELPED) {
      Object.assign(this, { scale: this.before.scale, settled: true });
      return true;
    }
    this.before = null;
    if (usual <= SMOOTH_S || this.scale === LOWEST) return false;
    this.before = { usual, scale: this.scale };
    this.scale = Math.max(LOWEST, this.scale * STEP);
    return true;
  }
}
