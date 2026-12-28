/** Return a repeatable random number generator (mulberry32). */
export function randomFrom(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** Return smooth noise from 0 to 1 that changes over `scale` metres. */
export function smoothNoise(random, scale) {
  const size = 64;
  const knots = Float64Array.from({ length: size * size }, random);
  const at = (column, row) => knots[(((row % size) + size) % size) * size + (((column % size) + size) % size)];
  return (x, y) => {
    const [c, r] = [Math.floor(x / scale), Math.floor(y / scale)];
    const [u, v] = [x / scale - c, y / scale - r];
    return (at(c, r) * (1 - u) + at(c + 1, r) * u) * (1 - v) + (at(c, r + 1) * (1 - u) + at(c + 1, r + 1) * u) * v;
  };
}
