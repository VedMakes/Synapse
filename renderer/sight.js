/* Shows what a model is told: lines to the road's edge, and dots on the road where it knows the bend. */

import * as THREE from 'three';
import { disposeScene, placeOnRoad } from './scene.js';
import { bendsAhead, edgeDistances } from './senses.js';

const NEAR = new THREE.Color(0xff3b2a);
const FAR = new THREE.Color(0x7fe3ff);
const STRAIGHT = new THREE.Color(0xffffff);
const BEND = new THREE.Color(0xffb000);
const NEAR_M = 25; // Lines turn red from here on.
const HEIGHT_M = 0.35;
const DOT_HEIGHT_M = 1;

const many = (geometry, count) => {
  const material = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.85, depthWrite: false });
  const mesh = new THREE.InstancedMesh(geometry, material, count);
  mesh.frustumCulled = false;
  return mesh;
};

export class Sight {
  /** Show what these `sensors` tell the driver of the car `model` in this `scene`. */
  constructor(scene, model, sensors) {
    this.sensors = sensors;
    this.lines = many(new THREE.BoxGeometry(0.12, 0.02, 1).translate(0, 0, 0.5), sensors.ray_angles_deg.length);
    this.dots = many(new THREE.SphereGeometry(0.7, 16, 12), sensors.lookahead_distances_m.length);
    model.add(this.lines);
    scene.add(this.dots);
    this.visible = false;
  }

  remove() {
    for (const mesh of [this.lines, this.dots]) {
      mesh.removeFromParent();
      disposeScene(mesh);
    }
  }

  set visible(value) {
    this.lines.visible = value;
    this.dots.visible = value;
  }

  get visible() {
    return this.dots.visible;
  }

  /** Show the view from a car at `pose`. */
  update(track, road, pose) {
    const { sensors, lines, dots } = this;
    const marker = new THREE.Object3D();
    const color = new THREE.Color();
    edgeDistances(track, sensors, pose).forEach((distance, i) => {
      marker.position.set(0, HEIGHT_M, 0);
      marker.rotation.set(0, (sensors.ray_angles_deg[i] * Math.PI) / 180, 0);
      marker.scale.set(1, 1, Math.max(distance, 0.01));
      marker.updateMatrix();
      lines.setMatrixAt(i, marker.matrix);
      lines.setColorAt(i, color.lerpColors(NEAR, FAR, Math.min(1, distance / NEAR_M)));
    });
    const { s } = road.at(pose.x, pose.y);
    marker.scale.set(1, 1, 1);
    bendsAhead(track, road, sensors, s).forEach((bend, i) => {
      placeOnRoad(marker, road, ...road.pointAt(s + sensors.lookahead_distances_m[i]), 0);
      marker.position.y += DOT_HEIGHT_M;
      marker.updateMatrix();
      dots.setMatrixAt(i, marker.matrix);
      dots.setColorAt(i, color.lerpColors(STRAIGHT, BEND, Math.abs(bend)));
    });
    for (const mesh of [lines, dots]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }
  }
}
