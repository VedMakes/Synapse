/* Where a point lies on the track: distance along the lap, height and slope. No rendering. */

const MAX_LINES = 8; // How far to look for the lines across the road on either side of a car.

export class Road {
  constructor({ centerline, height = centerline.map(() => 0) }) { // Recordings from before hills are flat.
    const n = centerline.length;
    this.points = centerline;
    this.columns = [0, 1].map((axis) => centerline.map((point) => point[axis]));
    this.height = height;
    this.lengths = centerline.map(([x, y], i) => Math.hypot(centerline[(i + 1) % n][0] - x, centerline[(i + 1) % n][1] - y));
    this.starts = [];
    this.length = 0;
    for (const length of this.lengths) {
      this.starts.push(this.length);
      this.length += length;
    }
    this.directions = [];
    // Climb per metre along x and y at each point.
    this.slopes = centerline.map((_, i) => {
      const before = (i + n - 1) % n;
      const after = (i + 1) % n;
      const dx = centerline[after][0] - centerline[before][0];
      const dy = centerline[after][1] - centerline[before][1];
      const reach = Math.hypot(dx, dy);
      this.directions.push([dx / reach, dy / reach]);
      const steepness = (height[after] - height[before]) / (this.lengths[before] + this.lengths[i]) / reach;
      return [dx * steepness, dy * steepness];
    });
  }

  /**
   * Return the road's height at (x, y), near a centerline point. The road is level across, so its height
   * changes evenly from one line across it to the next. The nearest centerline point would jump in bends.
   */
  heightNear(index, x, y) {
    const n = this.points.length;
    const past = (i) => (x - this.points[i][0]) * this.directions[i][0] + (y - this.points[i][1]) * this.directions[i][1];
    let from = index;
    for (let i = 0; i < MAX_LINES && past(from) < 0; i++) from = (from + n - 1) % n;
    for (let i = 0; i < MAX_LINES && past((from + 1) % n) > 0; i++) from = (from + 1) % n;
    const next = (from + 1) % n;
    const behind = Math.max(0, past(from));
    const ahead = Math.max(0, -past(next));
    return this.height[from] + (this.height[next] - this.height[from]) * (behind / (behind + ahead || 1));
  }

  /** Return a function that reads a list with a value for each centerline point at `s` metres along the lap. */
  along(s) {
    const { starts, lengths, length } = this;
    const wrapped = ((s % length) + length) % length;
    let index = starts.findIndex((start) => start > wrapped) - 1;
    if (index < 0) index = starts.length - 1;
    const part = Math.min(1, (wrapped - starts[index]) / lengths[index]);
    return (values) => (1 - part) * values[index] + part * values[(index + 1) % starts.length];
  }

  /** Return the centerline's [x, y] at `s` metres along the lap. */
  pointAt(s) {
    const at = this.along(s);
    return this.columns.map((values) => at(values));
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
      offset: ((b[0] - a[0]) * (y - between(a[1], b[1])) - (b[1] - a[1]) * (x - between(a[0], b[0]))) / lengths[nearest], // To the left
      height: this.heightNear(nearest, x, y),
      slope: [0, 1].map((axis) => between(this.slopes[nearest][axis], this.slopes[next][axis])),
    };
  }
}
