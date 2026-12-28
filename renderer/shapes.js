/* Flat geometry shared by everything placed around a track. No rendering. */

export function isInside(ring, x, y) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [[ax, ay], [bx, by]] = [ring[i], ring[j]];
    if (ay > y !== by > y && x < ax + ((bx - ax) * (y - ay)) / (by - ay)) inside = !inside;
  }
  return inside;
}

/** Return the distance from a point to an outline, 0 inside it. */
export function distanceTo(ring, x, y) {
  if (isInside(ring, x, y)) return 0;
  return Math.min(...ring.map(([ax, ay], i) => {
    const [bx, by] = ring[(i + 1) % ring.length];
    const [dx, dy] = [bx - ax, by - ay];
    const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
    return Math.hypot(ax + dx * t - x, ay + dy * t - y);
  }));
}

/** Return the turn about the vertical that points an object's front (+z) along a direction on the map, where y is -z. */
export const turnTowards = ([dx, dy]) => Math.atan2(dx, -dy);

/** Return the sharpest corners as point indices, sharpest first, none within `apart` metres of another. */
export function sharpestCorners(track, count, apart) {
  const order = track.curvature.map((_, i) => i).sort((a, b) => Math.abs(track.curvature[b]) - Math.abs(track.curvature[a]));
  const corners = [];
  for (const i of order) {
    if (corners.length === count) break;
    const far = corners.every((j) => {
      const gap = Math.abs(track.s[i] - track.s[j]);
      return Math.min(gap, track.L - gap) >= apart;
    });
    if (far) corners.push(i);
  }
  return corners;
}

const LOW_CAMERA_M = 5;
const [CLEAR_M, RAMP_M] = [25, 40]; // A camera trails its car, so it stays low until it has left the tunnel too.

/** Return a camera's height above the road: as wanted in the open, but low enough for a roof in and near tunnels. */
export function heightUnderRoof(wanted, tunnels, distance) {
  const gap = Math.min(...tunnels.map(({ from, to }) => Math.max(from - distance, distance - to, 0)));
  const open = Math.min(1, Math.max(0, (gap - CLEAR_M) / RAMP_M));
  const low = Math.min(wanted, LOW_CAMERA_M);
  return low + (wanted - low) * open * open * (3 - 2 * open);
}

/** Return the index of the point a distance along the lap, which may lie before the start or past the finish. */
export function indexAt(track, distance) {
  const s = ((distance % track.L) + track.L) % track.L;
  return Math.floor((s / track.L) * track.centerline.length);
}
