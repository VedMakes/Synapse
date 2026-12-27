/* Where a point lies on the track: distance along the lap, height and slope. No rendering. */

export class Road {
  constructor({ centerline, height = centerline.map(() => 0) }) { // Recordings from before hills are flat.
    const n = centerline.length;
    this.points = centerline;
    this.height = height;
    this.lengths = centerline.map(([x, y], i) => Math.hypot(centerline[(i + 1) % n][0] - x, centerline[(i + 1) % n][1] - y));
    this.starts = [];
    this.length = 0;
    for (const length of this.lengths) {
      this.starts.push(this.length);
      this.length += length;
    }
    // Climb per metre along x and y at each point.
    this.slopes = centerline.map((_, i) => {
      const before = (i + n - 1) % n;
      const after = (i + 1) % n;
      const dx = centerline[after][0] - centerline[before][0];
      const dy = centerline[after][1] - centerline[before][1];
      const steepness = (height[after] - height[before]) / (this.lengths[before] + this.lengths[i]) / Math.hypot(dx, dy);
      return [dx * steepness, dy * steepness];
    });
  }

  /** Describe the road at the centerline point nearest to (x, y). */
  at(x, y) {
    const { points, lengths } = this;
    const n = points.length;
    let nearest = 0;
    let along = 0;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      const [ax, ay] = points[i];
      const [bx, by] = points[(i + 1) % n];
      const dx = bx - ax;
      const dy = by - ay;
      const t = Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / lengths[i] ** 2));
      const distance = (ax + t * dx - x) ** 2 + (ay + t * dy - y) ** 2;
      if (distance < best) { best = distance; nearest = i; along = t; }
    }
    const next = (nearest + 1) % n;
    const between = (a, b) => a + (b - a) * along;
    const [a, b] = [points[nearest], points[next]];
    return {
      s: (this.starts[nearest] + along * lengths[nearest]) % this.length,
      x: between(a[0], b[0]),
      y: between(a[1], b[1]),
      heading: Math.atan2(b[1] - a[1], b[0] - a[0]),
      height: between(this.height[nearest], this.height[next]),
      slope: [0, 1].map((axis) => between(this.slopes[nearest][axis], this.slopes[next][axis])),
    };
  }
}
