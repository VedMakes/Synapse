/* What reaches a listener on the track from something else on it. No audio output. */

const SPEED_OF_SOUND_MPS = 343;

/**
 * Return where a source is from the listener's seat, and how much its pitch is raised by the Doppler effect.
 * Both have x, y, heading and speed. Cars that race each other differ little in speed, so `exaggerate` repeats the effect.
 */
export function hear(listener, source, exaggerate = 1) {
  const [dx, dy] = [source.x - listener.x, source.y - listener.y];
  const [cos, sin] = [Math.cos(listener.heading), Math.sin(listener.heading)];
  const distance = Math.hypot(dx, dy);
  const parting = ((source.speed * Math.cos(source.heading) - listener.speed * cos) * dx
    + (source.speed * Math.sin(source.heading) - listener.speed * sin) * dy) / Math.max(distance, 1);
  return {
    ahead: dx * cos + dy * sin,
    right: dx * sin - dy * cos,
    distance,
    pitch: (SPEED_OF_SOUND_MPS / (SPEED_OF_SOUND_MPS + parting)) ** exaggerate,
  };
}

/** Whether a distance along the lap is inside one of the tunnels. */
export const inTunnel = (tunnels, s) => tunnels.some(({ from, to }) => s > from && s < to);
