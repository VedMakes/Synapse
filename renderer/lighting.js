/* What every lit surface shares: cloud shadows by day and moonlight, and by night its own colours and the floodlights. */

import * as THREE from 'three';
import { cloudShadow } from './clouds.js';
import { floodlight } from './floodlights.js';

const SUNLIGHT = 'getDirectionalLightInfo( directionalLight, directLight );';
const LIGHTS = THREE.ShaderChunk.lights_fragment_begin.replace(
  SUNLIGHT, `${SUNLIGHT}\ndirectLight.color *= sunThroughClouds( surfacePoint );`,
);

/** 1 at night, 0 by day. */
export const nightfall = { value: 0 };

/** Seconds, for surfaces that move. */
export const clock = { value: 0 };

/**
 * Light an object's surfaces. A material may name its colour in the dark as `userData.night`;
 * where a floodlight reaches, the surface shows its daytime colour again. Whatever it emits, it emits at night.
 * `userData.motion` is GLSL that moves the vertex `transformed`, given `clock` and the `moves` of its box.
 */
export function lightSurfaces(object) {
  object.traverse((node) => {
    for (const material of [node.material ?? []].flat()) {
      if (!material.isMeshStandardMaterial) continue;
      const motion = material.userData.motion ?? '';
      material.customProgramCacheKey = () => `lit ${motion}`;
      material.onBeforeCompile = (shader) => {
        Object.assign(shader.uniforms, cloudShadow.uniforms, floodlight.uniforms, {
          clock, nightfall, nightColor: { value: material.userData.night ?? material.color },
        });
        shader.vertexShader = `varying vec3 surfacePoint;\nuniform float clock;\n${motion && 'attribute vec3 moves;'}\n${shader.vertexShader}`.replace('#include <project_vertex>', `
          ${motion}
          #include <project_vertex>
          vec4 placed = vec4( transformed, 1.0 );
          #ifdef USE_INSTANCING
            placed = instanceMatrix * placed;
          #endif
          surfacePoint = ( modelMatrix * placed ).xyz;`);
        shader.fragmentShader = `
          varying vec3 surfacePoint;
          uniform float nightfall;
          uniform vec3 nightColor;
          ${cloudShadow.glsl}
          ${floodlight.glsl}
          ${shader.fragmentShader}`
          .replace('vec4 diffuseColor = vec4( diffuse, opacity );', `
            float flood = nightfall > 0.0 ? floodAt( surfacePoint ) : 0.0;
            vec4 diffuseColor = vec4( mix( diffuse, nightColor, nightfall * ( 1.0 - flood ) ), opacity );`)
          .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance *= nightfall;')
          .replace('#include <lights_fragment_begin>', `
            ${LIGHTS}
            irradiance += floodColor * flood * ( 0.55 + 0.45 * dot( normal, ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz ) );`);
      };
    }
  });
  return object;
}
