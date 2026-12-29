/* Small helpers for the game pages. */

export const $ = (id) => document.getElementById(id);

export function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

/** A square in a car's colour, to mark it in lists. */
export function swatch(livery) {
  const node = element('span', 'swatch', '');
  node.style.background = livery.glow;
  return node;
}

let noticeTimer = 0;
export function notify(text, seconds = 2.5) {
  $('notice').textContent = text;
  $('notice').hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, seconds * 1000);
}
