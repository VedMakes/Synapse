const test = require('node:test');
const assert = require('node:assert/strict');

const SAMPLE_RATE = 44100;

/** How strongly a frequency sounds in the samples. */
function strength(samples, frequency) {
  let [re, im] = [0, 0];
  samples.forEach((value, n) => {
    const angle = (2 * Math.PI * frequency * n) / SAMPLE_RATE;
    re += value * Math.cos(angle);
    im += value * Math.sin(angle);
  });
  return Math.hypot(re, im) / samples.length;
}

test('engine loops sound at the firing rate of a V10 and repeat without a click', async () => {
  const { LOOP_RPMS, engineLoop } = await import('../renderer/engine.js');
  for (const rpm of LOOP_RPMS) {
    for (const onThrottle of [true, false]) {
      const samples = engineLoop(rpm, onThrottle, SAMPLE_RATE);
      const cycles = Math.round(rpm / 120);
      const cycleRate = (cycles * SAMPLE_RATE) / samples.length;
      const firing = strength(samples, 10 * cycleRate);
      for (const other of [7, 8, 9, 11, 12, 13]) {
        assert.ok(firing > 2 * strength(samples, other * cycleRate), `${rpm} rpm, ${onThrottle}: order ${other}`);
      }
      const steps = samples.map((value, n) => Math.abs(value - samples.at(n - 1)));
      assert.ok(steps[0] <= Math.max(...steps.slice(1)), `${rpm} rpm, ${onThrottle}: click`);
      assert.ok(samples.every((value) => Math.abs(value) < 1));
    }
  }
});

test('the exhaust thumps are bassy and repeat without a click', async () => {
  const { thumpLoop } = await import('../renderer/engine.js');
  const samples = thumpLoop(SAMPLE_RATE);
  const loudest = (from, to) => {
    let most = 0;
    for (let frequency = from; frequency < to; frequency += 5) most = Math.max(most, strength(samples, frequency));
    return most;
  };
  assert.ok(loudest(50, 200) > 4 * loudest(600, 750));
  const steps = samples.map((value, n) => Math.abs(value - samples.at(n - 1)));
  assert.ok(steps[0] <= Math.max(...steps.slice(1)));
  assert.ok(samples.every((value) => Math.abs(value) < 1.2));
});

test('the gearbox goes through every gear without hunting', async () => {
  const { Gearbox, REDLINE_RPM } = await import('../renderer/engine.js');
  const box = new Gearbox();
  const drive = (from, to, pedal) => {
    const gears = [box.gear];
    for (let i = 0; i <= 600; i++) {
      const { rpm } = box.update(from + ((to - from) * i) / 600, pedal, 1 / 60);
      assert.ok(rpm > 0 && rpm <= REDLINE_RPM);
      if (box.gear !== gears.at(-1)) gears.push(box.gear);
    }
    return gears;
  };
  assert.deepEqual(drive(0, 60, 1), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(drive(60, 0, -1), [8, 7, 6, 5, 4, 3, 2, 1]);
});
