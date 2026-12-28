/**
 * Let a camera trail a moving spot, closing the gap at `pace` per second.
 * It counts the spot's movement during the frame, so uneven frames do not change the distance.
 */
export class Chase {
  constructor(camera, pace) {
    Object.assign(this, { camera, pace, spot: null });
  }

  /** Jump to the next spot instead of trailing towards it. */
  reset() {
    this.spot = null;
  }

  follow(spot, seconds) {
    const { position } = this.camera;
    if (this.spot === null) position.copy(spot);
    else if (seconds > 0) {
      const keep = Math.exp(-this.pace * seconds);
      const moved = spot.clone().sub(this.spot);
      position.sub(this.spot).multiplyScalar(keep).addScaledVector(moved, (keep - 1) / (this.pace * seconds)).add(spot);
    }
    this.spot = spot.clone();
  }
}
