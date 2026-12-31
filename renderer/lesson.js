/* Hands a lap the player drove to the game server, which keeps it to teach models with in the Workshop. */

const PART_LENGTH = 4000; // The server takes messages of at most 4096 bytes.

/** Save a recording. Throws with the reason when the server does not want it. */
export function saveLesson(recording) {
  const text = JSON.stringify(recording);
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(new URL('laps/v1', location.href.replace(/^http/, 'ws')));
    socket.addEventListener('open', () => {
      for (let start = 0; start < text.length; start += PART_LENGTH) socket.send(text.slice(start, start + PART_LENGTH));
      socket.send('');
    });
    socket.addEventListener('message', ({ data }) => {
      const { error } = JSON.parse(data);
      if (error) reject(new Error(error));
      else resolve();
      socket.close();
    });
    socket.addEventListener('close', () => reject(new Error('the game server did not answer')));
  });
}
