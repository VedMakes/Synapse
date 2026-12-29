/* A map of the lap that shows where the player lost and gained time, and where the car went wrong. */

import { element } from './page.js';

const PIECES = 90;
const POINTS_PER_PIECE = 6;
const [WIDTH, HEIGHT, MARGIN] = [344, 210, 16];
const [SLOWER, EVEN, FASTER] = [[230, 73, 73], [112, 119, 128], [57, 135, 229]];
const FULL_COLOR_SHARE = 0.85; // The pieces with larger differences than this share of the lap get the full color.
const MIN_SCALE_S = 0.05; // Smaller differences than this stay pale and are not worth a mention.
export const MARKS = { wall: ['✕', 'hit the wall'], off: ['▲', 'went off'] };

/** Return equal pieces of the lap, each with the seconds `mine` lost on it to `other`: null where one of them has not been. */
export function compareLaps(mine, other, length, pieces = PIECES) {
  const edges = Array.from({ length: pieces + 1 }, (_, i) => (i * length) / pieces);
  const times = [mine, other].map((lap) => edges.map((s) => lap?.timeAt(s) ?? null));
  return edges.slice(1).map((to, i) => {
    const [own, theirs] = times.map((at) => (at[i + 1] === null ? null : at[i + 1] - at[i]));
    return { from: edges[i], to, lost: own === null || theirs === null ? null : own - theirs };
  });
}

function svg(tag, attributes, text = '') {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

function colorOf(lost, scale) {
  const pole = lost > 0 ? SLOWER : FASTER;
  const share = Math.min(1, Math.abs(lost) / scale);
  return `rgb(${EVEN.map((value, i) => Math.round(value + share * (pole[i] - value)))})`;
}

const describe = (lost) => (Math.abs(lost) < 0.005 ? 'no difference' : `${Math.abs(lost).toFixed(2)} s ${lost > 0 ? 'lost' : 'gained'}`);

const kilometres = (s) => `${(s / 1000).toFixed(1)} km`;

/**
 * Return the map of a lap on `road`. `rival` has the `name` and `lap` to compare with, or is undefined.
 * An incident has a `kind` from MARKS and a place.
 */
export function trackMap(road, mine, rival, incidents) {
  const [xs, ys] = road.columns;
  const [left, top] = [Math.min(...xs), Math.max(...ys)];
  const [wide, high] = [Math.max(...xs) - left, top - Math.min(...ys)];
  const scale = Math.min((WIDTH - 2 * MARGIN) / wide, (HEIGHT - 2 * MARGIN) / high);
  const [padX, padY] = [(WIDTH - scale * wide) / 2, MARGIN];
  const place = (x, y) => [padX + scale * (x - left), padY + scale * (top - y)].map((value) => value.toFixed(1));

  const pieces = compareLaps(mine, rival?.lap, road.length);
  const known = pieces.filter(({ lost }) => lost !== null);
  // One big loss, such as a crash, must not make the rest of the lap look even.
  const sizes = known.map(({ lost }) => Math.abs(lost)).sort((a, b) => a - b);
  const full = Math.max(MIN_SCALE_S, sizes[Math.floor(FULL_COLOR_SHARE * sizes.length)] ?? 0);
  const worst = known.reduce((a, b) => (b.lost > (a?.lost ?? MIN_SCALE_S) ? b : a), null);

  let summary = '';
  if (known.length > 0) summary = `Compared with ${rival.name}.`;
  if (worst !== null) summary += ` Most time lost ${kilometres(worst.from)} into the lap.`;
  const caption = element('p', 'caption', summary);
  const picture = svg('svg', { viewBox: `0 0 ${WIDTH} ${scale * high + 2 * MARGIN}`, role: 'img', 'aria-label': `Track map. ${summary}` });
  for (const { from, to, lost } of pieces) {
    const line = Array.from({ length: POINTS_PER_PIECE + 1 }, (_, i) => place(...road.pointAt(from + ((to - from) * i) / POINTS_PER_PIECE)));
    const shape = { d: `M${line.join('L')}`, fill: 'none', 'stroke-linecap': 'round' };
    const visible = lost === null ? { stroke: `rgb(${EVEN})`, 'stroke-opacity': 0.35 } : { stroke: colorOf(lost, full) };
    picture.append(svg('path', { ...shape, ...visible, 'stroke-width': 5 }));
    if (lost === null) continue;
    const target = svg('path', { ...shape, stroke: 'transparent', 'stroke-width': 18 });
    target.addEventListener('pointerenter', () => {
      caption.textContent = `${kilometres(from)}: ${describe(lost)}`;
    });
    target.addEventListener('pointerleave', () => { caption.textContent = summary; });
    picture.append(target);
  }
  const mark = (x, y, name, text) => {
    const [cx, cy] = place(x, y);
    picture.append(svg('text', { x: cx, y: cy, class: name }, text));
  };
  mark(...road.pointAt(0), 'start', '⚑');
  for (const { kind, x, y } of incidents) mark(x, y, 'mark', MARKS[kind][0]);

  const legend = element('p', 'legend', '');
  if (known.length > 0) {
    const bar = element('span', 'scale', '');
    bar.style.background = `linear-gradient(90deg, rgb(${FASTER}), rgb(${EVEN}), rgb(${SLOWER}))`;
    legend.append('Faster', bar, 'Slower');
  }
  legend.append(...Object.entries(MARKS).filter(([kind]) => incidents.some((incident) => incident.kind === kind))
    .map(([, [sign, meaning]]) => element('span', '', `${sign} ${meaning}`)));
  return [picture, caption, legend];
}
