/* Blocky pines, drawn as copies of two shapes in square patches so that only the patches in view cost anything. */

import * as THREE from 'three';

const PATCH_M = 160;
const NIGHT = new THREE.Color().setRGB(0.6, 0.75, 1.5); // Moonlight on the leaves: this times their daytime colour.
const FOOTING = 0.08; // Share of the height that reaches into the ground, so that no tree floats on a slope.

/** Return stacked boxes as one shape, 1 high and 1 wide. Each is [bottom, top, width, colour]. */
function stack(boxes) {
  const positions = [];
  const normals = [];
  const colors = [];
  for (const [bottom, top, width, color] of boxes) {
    const box = new THREE.BoxGeometry(width, top - bottom, width).translate(0, (bottom + top) / 2, 0).toNonIndexed();
    positions.push(...box.attributes.position.array);
    normals.push(...box.attributes.normal.array);
    const { r, g, b } = new THREE.Color(color);
    for (let i = 0; i < box.attributes.position.count; i++) colors.push(r, g, b);
  }
  const geometry = new THREE.BufferGeometry();
  for (const [name, values] of Object.entries({ position: positions, normal: normals, color: colors })) {
    geometry.setAttribute(name, new THREE.Float32BufferAttribute(values, 3));
  }
  return geometry;
}

export function buildForest(trees) {
  const near = stack([
    [-FOOTING, 0.2, 0.2, 0x6b4a2f],
    [0.16, 0.48, 1, 0x2c6b35],
    [0.48, 0.77, 0.7, 0x37803d],
    [0.77, 1, 0.38, 0x459347],
  ]);
  const far = stack([[-FOOTING, 0.58, 1, 0x2c6b35], [0.58, 1, 0.55, 0x3b8540]]);
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, userData: { night: NIGHT } });
  const forest = new THREE.Group();
  const patches = Map.groupBy(trees, (tree) => [tree.near, Math.floor(tree.x / PATCH_M), Math.floor(tree.y / PATCH_M)].join());
  const placement = new THREE.Object3D();
  const tint = new THREE.Color();
  for (const patch of patches.values()) {
    const mesh = new THREE.InstancedMesh(patch[0].near ? near : far, material, patch.length);
    patch.forEach(({ x, y, ground, height, width, shade }, i) => {
      placement.position.set(x, ground, -y);
      placement.rotation.y = shade * Math.PI;
      placement.scale.set(width, height, width);
      placement.updateMatrix();
      mesh.setMatrixAt(i, placement.matrix);
      mesh.setColorAt(i, tint.setRGB(0.75 + 0.5 * shade, 0.8 + 0.35 * shade, 0.8));
    });
    mesh.castShadow = patch[0].near;
    mesh.receiveShadow = patch[0].near;
    forest.add(mesh);
  }
  return forest;
}
