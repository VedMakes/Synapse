/* What this browser remembers about the player: best laps and the chosen track. */

const TRACK_KEY = 'synapse-track';
const lapKey = (track) => `synapse-best-${track.meta.content_hash}`;

/** Return the best lap in seconds, or null before the first one. */
export const bestLap = (track) => Number(localStorage.getItem(lapKey(track))) || null;

/** Store a lap if it is the fastest yet, and return whether it was. */
export function saveLap(track, seconds) {
  const best = bestLap(track);
  if (best !== null && seconds >= best) return false;
  localStorage.setItem(lapKey(track), seconds);
  return true;
}

/** Fill a track list, select the track used last, and report every later choice. */
export function setUpTrackPicker(select, tracks, onChange) {
  select.replaceChildren(...Object.entries(tracks).map(([id, track]) => new Option(track.meta.display_name ?? id, id)));
  const last = localStorage.getItem(TRACK_KEY);
  if (last in tracks) select.value = last;
  select.addEventListener('change', () => {
    localStorage.setItem(TRACK_KEY, select.value);
    onChange();
  });
}
