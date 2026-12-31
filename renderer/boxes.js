/* Blocky shapes: boxes merged into one geometry with painted corners, and many copies drawn at once. */

import * as THREE from 'three';

/**
 * Merge boxes into one shape. Each is `{ size, at, color }`, with `at` its centre. Optional are `place`, a matrix
 * that takes the box to where it stands, and `moves`, three numbers for the material's `userData.motion`.
 */
export function mergeBoxes(boxes) {
  const values = { position: [], normal: [], color: [], moves: [] };
  for (const { size, at, color, place, moves } of boxes) {
    const box = new THREE.BoxGeometry(...size).translate(...at).toNonIndexed();
    if (place) box.applyMatrix4(place);
    values.position.push(...box.attributes.position.array);
    values.normal.push(...box.attributes.normal.array);
    const { r, g, b } = new THREE.Color(color);
    for (let i = 0; i < box.attributes.position.count; i++) {
      values.color.push(r, g, b);
      if (moves) values.moves.push(...moves);
    }
  }
  const geometry = new THREE.BufferGeometry();
  for (const [name, array] of Object.entries(values)) if (array.length) geometry.setAttribute(name, new THREE.Float32BufferAttribute(array, 3));
  return geometry;
}

/** A surface that takes its colours from the shape. In the dark they are multiplied by `night`. */
export function painted(night = [0.45, 0.42, 0.85]) {
  return new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, userData: { night: new THREE.Color().setRGB(...night) } });
}

/** Draw a shape at every placement: `{ position, turn, scale, tint }`, the last two optional. */
export function copies(geometry, material, placements) {
  const mesh = new THREE.InstancedMesh(geometry, material, placements.length);
  const object = new THREE.Object3D();
  placements.forEach(({ position, turn, scale = [1, 1, 1], tint }, i) => {
    object.position.set(...position);
    object.rotation.y = turn;
    object.scale.set(...scale);
    object.updateMatrix();
    mesh.setMatrixAt(i, object.matrix);
    if (tint) mesh.setColorAt(i, tint);
  });
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}
