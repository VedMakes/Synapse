"use strict";

// Execute the actual embedded dashboard script with native-control/DOM doubles.
// No browser, npm package, renderer, or simulator implementation is needed here.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../tools/participant_ui.py"), "utf8");
const page = source.split("PAGE = r'''")[1].split("</html>'''")[0];
const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];
const flush = () => new Promise(resolve => setImmediate(resolve));

class Element {
  constructor(tag = "div", attrs = {}) {
    this.tagName = tag; this.attrs = attrs; this.value = attrs.value || "";
    this.disabled = "disabled" in attrs; this.hidden = "hidden" in attrs;
    this.children = []; this.dataset = {}; this.style = {}; this.listeners = {};
    this._text = ""; this.focused = false;
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(""); }
  get options() { return this.tagName === "select" ? this.children : undefined; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  removeAttribute(key) { delete this.attrs[key]; }
  getAttribute(key) { return this.attrs[key] ?? null; }
  appendChild(child) {
    this.children.push(child);
    if (this.tagName === "select" && this.children.length === 1) this.value = child.value;
    return child;
  }
  replaceChildren(...children) { this._text = ""; this.children = children; if (this.tagName === "select") this.value = ""; }
  addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); }
  async emit(name) { await Promise.all((this.listeners[name] || []).map(callback => callback({ target: this }))); }
  focus() { this.focused = true; }
}

async function dashboard(options = {}) {
  const elements = {}, calls = [], intervals = [], deferred = [];
  for (const match of page.matchAll(/<([\w-]+)\b([^>]*\bid="[^"]+"[^>]*)>/g)) {
    const attrs = {};
    for (const attr of match[2].matchAll(/([\w-]+)(?:="([^"]*)")?/g)) attrs[attr[1]] = attr[2] ?? "";
    elements[attrs.id] = new Element(match[1], attrs);
  }
  let status = { state: "idle", running: false, lines: [], renderer: { state: "idle", running: false } };
  let delayStatus = false;
  const context = vm.createContext({
    document: {
      getElementById: id => elements[id],
      createElement: tag => new Element(tag),
      createElementNS: (_, tag) => new Element(tag),
      createTextNode: text => { const node = new Element("#text"); node.textContent = text; return node; }
    },
    fetch: (url, options) => {
      calls.push({ url, options });
       if (url === "/api/maps") return Promise.resolve(response([{ id: "monaco", display_name: "Monaco", path: "tracks/train/monaco.json", centerline: [[0, 0], [10, 0], [10, 10]] }]));
      if (url === "/api/status" && !delayStatus) return Promise.resolve(response(status));
      return new Promise(resolve => deferred.push({ url, resolve }));
    },
    setInterval: fn => intervals.push(fn),
    alert: () => assert.fail("Dashboard errors must be inline"),
    ...(options.localStorage ? { localStorage: options.localStorage } : {}),
  });
  vm.runInContext(script, context, { filename: "participant-dashboard.js" });
  await flush();
  return {
    el: id => elements[id], calls,
    renderStatus() { context.render(status); },
    async input(id, value) { elements[id].value = value; await elements[id].emit("input"); },
    click: id => elements[id].emit("click"),
    setStatus: data => { status = { ...status, ...data }; },
    delayStatus: value => { delayStatus = value; },
    async poll() { intervals[0](); await flush(); },
    resolve(url, body, ok = true) { const index = deferred.findIndex(item => item.url === url); assert.ok(index >= 0, `No pending ${url}`); deferred.splice(index, 1)[0].resolve(response(body, ok)); },
  };
}

function response(body, ok = true) { return { ok, json: async () => body }; }
function storage(saved = {}) {
  const data = new Map(Object.entries(saved).map(([key, value]) => [key, typeof value === "string" ? value : JSON.stringify(value)]));
  return {
    getItem: key => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => { data.set(key, String(value)); },
    removeItem: key => { data.delete(key); },
  };
}

const runFields = ["trainer", "track-dir", "output-dir", "steps", "n-envs", "rollout-length", "seed", "ray-count", "ray-angles", "reward-progress", "reward-steer_smoothness"];
const raceFields = ["participant-a", "participant-b", "artifact-a", "artifact-b", "race-track", "race-config", "race-output", "race-port", "race-budget-ms", "race-max-steps", "race-late-policy", "race-isolate"];
function assertFrozen(h, expected) { for (const id of runFields) assert.equal(h.el(id).disabled, expected, id); }
function assertRaceFrozen(h, expected) { for (const id of raceFields) assert.equal(h.el(id).disabled, expected, id); }

test("initial budget, simple replay action and ordered live ray preview", async () => {
  const h = await dashboard();
  assert.equal(h.el("remaining-label").textContent, "1,000,000 remaining");
  assert.equal(h.el("training-car").attrs.points, "11,0 -8,-7 -5,0 -8,7");
  assert.equal(h.el("start").disabled, false);
  assert.equal(h.el("watch").disabled, false);
  assert.equal(h.el("replay-panel").hidden, true);
  await h.input("ray-count", "3");
  await h.input("ray-angles", "90,-90,0");
  const rays = h.el("ray-lines").children.filter(node => node.tagName === "line");
  assert.deepEqual(rays.map(ray => [ray.attrs.x2, ray.attrs.y2]), [["126.00", "270.00"], ["514.00", "270.00"], ["320.00", "76.00"]]);
  assert.match(h.el("ray-summary").children[0].textContent, /ray_0 · \+90°/);
  assert.equal(h.el("start").disabled, false);
});

test("training status shows live speed and episode time", async () => {
  const h = await dashboard();
  h.setStatus({ metrics: { training_position: { kind: "training_position", update: 12, cars: [
    { lane: 0, track_id: "monaco", x: 2, y: 3, heading: 0.2, progress_fraction: 0.4,
      zones_reached: 6, speed_mps: 42.3, episode_time_s: 12, off_track: false, end_reason: null },
  ] } } });
  h.renderStatus();
  assert.match(h.el("training-map-status").textContent, /42\.3 m\/s · 12\.0 s in episode/);
});

test("invalid rays, numeric input and static weights disable submission with accessible inline errors", async () => {
  const h = await dashboard();
  for (const [id, value] of [["ray-count", "2"], ["steps", "1.5"], ["reward-progress", "101"], ["reward-speed", ""], ["trainer", " "]]) {
    const before = h.el(id).value;
    await h.input(id, value);
    assert.equal(h.el("start").disabled, true, id);
    assert.notEqual(h.el("run-error").textContent, "");
    assert.equal(h.el("run-error").attrs.role, "alert");
    assert.match(h.el(id).attrs["aria-describedby"], /run-error/);
    await h.click("start");
    assert.equal(h.calls.filter(call => call.url === "/api/start").length, 0);
    await h.input(id, before);
    assert.equal(h.el("start").disabled, false);
  }
  await h.input("ray-count", "3");
  await h.input("ray-angles", "91,0,-90");
  assert.equal(h.el("ray-lines").children.filter(node => node.tagName === "line").length, 2);
  assert.equal(h.el("ray-angles").attrs["aria-invalid"], "true");
});

test("start is immediately single-flight and freezes all run inputs through stopping", async () => {
  const h = await dashboard();
  const first = h.click("start");
  assertFrozen(h, true);
  assert.equal(h.el("watch").disabled, true);
  await h.click("start");
  assert.equal(h.calls.filter(call => call.url === "/api/start").length, 1);
  h.setStatus({ state: "running", running: true });
  h.resolve("/api/start", { state: "starting", running: true });
  await first; await flush();
  assertFrozen(h, true);
  assert.equal(h.el("stop").disabled, false);
  h.setStatus({ state: "stopping", running: true });
  await h.poll();
  assertFrozen(h, true);
  assert.equal(h.el("stop").disabled, true);
  h.setStatus({ state: "stopped", running: false });
  await h.poll();
  assertFrozen(h, false);
  assert.equal(h.el("start").disabled, false);
});

test("failed start is inline, focused and leaves editable controls", async () => {
  const h = await dashboard();
  const action = h.click("start");
  h.resolve("/api/start", { error: "Existing run uses different rays" }, false);
  await action; await flush();
  assert.match(h.el("run-error").textContent, /different rays/);
  assert.equal(h.el("run-error").focused, true);
  assertFrozen(h, false);
});

test("one replay action opens the saved drive inline without extra settings", async () => {
  const h = await dashboard();
  h.setStatus({ state: "running", running: true });
  await h.poll(); await flush();
  assert.equal(h.el("watch").disabled, false);
  const first = h.click("watch");
  await h.click("watch");
  const calls = h.calls.filter(call => call.url === "/api/watch");
  assert.equal(calls.length, 1);
  const payload = JSON.parse(calls[0].options.body);
  assert.deepEqual(Object.keys(payload), ["output_dir"]);
  h.resolve("/api/watch", { display_name: "Monaco", status: "dnf_timeout", browser_url: "/replays/123" });
  await first; await flush();
  assert.equal(h.el("replay-panel").hidden, false);
  assert.equal(h.el("replay-viewer").src, "/replays/123#autoplay");
  assert.equal(h.el("watch").attrs["aria-busy"], "false");
});

test("stale status polls cannot unfreeze an in-flight watch or start", async () => {
  const h = await dashboard();
  h.delayStatus(true);
  await h.poll();
  const action = h.click("watch");
  h.resolve("/api/status", { state: "idle", running: false });
  await flush();
  assert.equal(h.el("watch").disabled, true);
  assertFrozen(h, true);
  h.delayStatus(false);
  h.resolve("/api/watch", { error: "Artifact failed validation" }, false);
  await action; await flush();
  assert.equal(h.el("watch-error").focused, true);
  assert.match(h.el("watch-error").textContent, /failed validation/);
  assert.equal(h.el("watch").disabled, false);
});

test("live heat starts as a single-flight race action and renders telemetry/resource status", async () => {
  const h = await dashboard();
  const first = h.click("race-start");
  assertRaceFrozen(h, true);
  const calls = h.calls.filter(call => call.url === "/api/race/start");
  assert.equal(calls.length, 1);
  const payload = JSON.parse(calls[0].options.body);
  assert.equal(payload.participant_a, "racer-alpha");
  assert.equal(payload.participant_b, "racer-beta");
  await h.click("race-start");
  assert.equal(h.calls.filter(call => call.url === "/api/race/start").length, 1);
  h.setStatus({ race: { state: "starting", running: true, lines: [], telemetry: {}, resources: {} } });
  h.resolve("/api/race/start", { state: "starting", running: true, lines: ["Live WebSocket endpoint: ws://127.0.0.1:8777/live/v1"] });
  await first; await flush();
  assertRaceFrozen(h, true);
  assert.equal(h.el("race-state-chip").textContent, "starting");
  h.setStatus({ race: { state: "running", running: true, lines: ["LIVE_TELEMETRY tick=4"], resources: { rss_mb: 42.5, peak_rss_mb: 48.1, pids: 3, threads: 5 }, telemetry: { entrants: [
    { label: "Alpha", status: "running", latency_ms: 3.25, model_mb: 1.5, deadline_misses: 1, inference_failures: 0 },
    { label: "Beta", status: "dnf_inference", latency_ms: 22.0, model_mb: 2.5, deadline_misses: 2, inference_failures: 1 },
  ] } } });
  await h.poll();
  assert.equal(h.el("race-latency-a").textContent, "3.25 ms");
  assert.equal(h.el("race-model-a").textContent, "1.500 MB");
  assert.equal(h.el("race-deadlines-b").textContent, "2");
  assert.match(h.el("race-resource").textContent, /42\.5 MB/);
  assert.match(h.el("race-terminal").textContent, /LIVE_TELEMETRY/);
  assert.equal(h.el("race-stop").disabled, false);
  h.setStatus({ race: { state: "stopped", running: false, lines: [], telemetry: {}, resources: {} } });
  await h.poll();
  assertRaceFrozen(h, false);
  assert.equal(h.el("race-start").disabled, false);
});

test("ONNX package exports only the model submission and leaves live inputs to the heat", async () => {
  const h = await dashboard();
  await h.input("package-output", "artifacts/live-packages/ui-test");
  const first = h.click("package");
  assert.equal(h.el("package").attrs["aria-busy"], "true");
  const calls = h.calls.filter(call => call.url === "/api/package");
  assert.equal(calls.length, 1);
  const payload = JSON.parse(calls[0].options.body);
  assert.equal(payload.package_track, undefined);
  h.resolve("/api/package", {
    package_dir: "/workspace/artifacts/live-packages/ui-test",
    submission_dir: "/workspace/artifacts/live-packages/ui-test/submission",
    manifest_path: "/workspace/artifacts/live-packages/ui-test/package_manifest.json",
    config_path: "/workspace/artifacts/live-packages/ui-test/config/simulation.json",
    participant_id: "submission-alpha", source_kind: "numpy_artifact",
  });
  await first; await flush();
  assert.match(h.el("package-result").textContent, /ONNX submission package ready/);
  assert.equal(h.el("artifact-a").value, "artifacts/onnx-imitation");
  assert.equal(h.el("race-track").value, "tracks/train/monaco.json");
  assert.equal(h.el("race-config").value, "config/simulation.json");
  assert.equal(h.el("package").attrs["aria-busy"], "false");
});

test("restored form fields do not suppress fresh output defaults", async () => {
  const h = await dashboard({ localStorage: storage({ "synapse-participant-form": { "ray-count": "3", "ray-angles": "-30,0,30" } }) });
  assert.equal(h.el("ray-count").value, "3");
  assert.equal(h.el("ray-angles").value, "-30,0,30");
  h.resolve("/api/defaults", {
    output_dir: "artifacts/runs/run-007",
    package_output: "artifacts/onnx-packages/submission-007",
    race_output: "artifacts/live/heat-007",
  });
  await flush();
  assert.equal(h.el("output-dir").value, "artifacts/runs/run-007");
  assert.equal(h.el("package-output").value, "artifacts/onnx-packages/submission-007");
  assert.equal(h.el("race-output").value, "artifacts/live/heat-007");
  assert.equal(h.el("package-source").value, "artifacts/runs/run-007");
  assert.equal(h.el("package-config").value, "artifacts/runs/run-007/run_config.json");
});

test("restored package source suppresses only its own default", async () => {
  const h = await dashboard({ localStorage: storage({ "synapse-participant-form": { "package-source": "saved/source", "package-config": "saved/source/run_config.json" } }) });
  assert.equal(h.el("package-source").value, "saved/source");
  assert.equal(h.el("package-config").value, "saved/source/run_config.json");
  h.resolve("/api/defaults", {
    output_dir: "artifacts/runs/run-008",
    package_output: "artifacts/onnx-packages/submission-008",
    race_output: "artifacts/live/heat-008",
  });
  await flush();
  assert.equal(h.el("package-source").value, "saved/source");
  assert.equal(h.el("package-config").value, "saved/source/run_config.json");
  assert.equal(h.el("output-dir").value, "artifacts/runs/run-008");
  assert.equal(h.el("package-output").value, "artifacts/onnx-packages/submission-008");
  assert.equal(h.el("race-output").value, "artifacts/live/heat-008");
});

test("check model sends the current rays and renders the observation size", async () => {
  const h = await dashboard();
  await h.input("ray-count", "3");
  await h.input("ray-angles", "-30,0,30");
  await h.input("model", "participant_code/model.py");
  const action = h.click("check-model");
  const call = h.calls.find(item => item.url === "/api/check-model");
  assert.ok(call, "check-model request was not sent");
  const payload = JSON.parse(call.options.body);
  assert.equal(payload.model, "participant_code/model.py");
  assert.equal(payload.config, "config/simulation.json");
  assert.equal(payload.ray_count, "3");
  assert.equal(payload.ray_angles_deg, "-30,0,30");
  h.resolve("/api/check-model", {
    latency_ok: true, obs_size: 27, parameters: 1234, nodes: 5, latency_ms: 0.42, parity_max_abs_diff: 1e-7,
  });
  await action; await flush();
  assert.match(h.el("model-check-result").textContent, /PASS · obs 27 · 1234 parameters/);
});
