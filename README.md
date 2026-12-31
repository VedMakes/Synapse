# SYNAPSE Participant Manual

Welcome. This file is the beginner-friendly path through the SYNAPSE racing
package. You do **not** need previous racing, reinforcement-learning, or
command-line experience to follow it. Start at step 1 and copy the commands
exactly. Later sections explain what each command does and how to replace the
starter model with your own training program.

> **Important idea:** Python is the authority. Your model chooses two actions;
> Python applies those actions to the physics, decides whether the car crashed
> or finished, and writes the result. The renderer only displays recorded
> state. It cannot steer a car, change a reward, or change a result.

![Annotated first-run map: the trainer script, public maps, and output folder](docs/assets/participant-start.svg)

## What you will do

You will complete this sequence:

1. Open a terminal in this repository.
2. Install the local Python environment and optional evaluator/live dependencies.
3. Choose an actor architecture. The reference PPO trainer is already included.
4. Run a **tiny** training experiment so failures are cheap.
5. Follow the cars on the Workshop's maps, then watch what the driver actually did.
6. Change one parameter at a time and repeat.
7. Export the best saved model to the validated ONNX format.
8. Build a model-only ONNX submission package.
9. Run two submissions against each other in a Python-authoritative live heat.

The local public maps are:

```text
tracks/train/bahrain.json
tracks/train/monaco.json
tracks/train/spa.json
```

They are the only participant-facing training maps in this checkout. The map
manifest is `tracks/train_manifest.json`.

## 1. The four words you need to know

| Word | Plain-English meaning | Example in this repository |
|---|---|---|
| **Reference trainer** | The single supported training path. It applies the ten reward weights, runs PPO, and saves the result. | `tools/run_reference_baseline.py` |
| **Actor model** | Optional participant-owned PyTorch architecture supplied to the reference trainer. | `participant_code/model.py` |
| **Run directory** | A folder containing one training attempt and its saved weights/metadata. | `artifacts/participant/manual-monaco` |
| **Artifact** | A model saved in a format that the local evaluator can read. | `policy.pt` + `policy.json` + `training_contract.json` |
| **ONNX submission package** | A new folder containing `model.onnx`, its contract, matching config snapshot, hashes, and provenance. It contains no track or replay. | `artifacts/onnx-packages/team-a` |

The word **model script** can be confusing. In this manual, `model.py` defines
the actor architecture; `tools/run_reference_baseline.py` is the program that
trains it. The trained weights are saved later in the run directory. You do not
point `--model` at a `.pt`, `.onnx`, or `.npz` file.

## 2. Open the repository correctly

### 2.1 Get SYNAPSE and start it

One command gets SYNAPSE and starts the game and the Workshop. Run it again to update and start.

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/VedMakes/Synapse/feature/io-game/start.ps1 | iex
```

Linux and Macs with Apple silicon, in a terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/VedMakes/Synapse/feature/io-game/start.sh | sh
```

[`start.ps1`](start.ps1) and [`start.sh`](start.sh) are short; read them first if you like. They
put SYNAPSE in the folder `synapse` in your home folder (set `SYNAPSE_HOME` for another one) and
install [uv](https://docs.astral.sh/uv/) if you don't have it. uv fetches Python 3.11 and the
libraries named in `uv.lock` into `.venv` in that folder. An update keeps your drivers and laps in
`artifacts/` and your network in `participant_code/model.py`; other files you changed are replaced.

If you cloned the repository with Git, start it from its folder, and update it with Git:

```bash
uv run --extra live tools/play.py
```

### 2.2 Type commands

The other commands in this manual are typed in the SYNAPSE folder, where `README.md` is:

```bash
cd ~/synapse
```

They are written for Linux and macOS. On Windows, type `.venv\Scripts\python` instead of
`.venv/bin/python`, and put a command on one line, without the `\` at the ends of its lines. The
isolated evaluator with Docker and the `make` shortcuts need Linux.

### 2.3 Validate the public maps

Run:

```bash
.venv/bin/python tools/build_training_manifest.py
```

You should see `validated 3 public training maps` and a list containing
`bahrain`, `monaco` and `spa`. This command checks geometry, hashes, widths, boundaries,
and the published training contract. It does not train a model.

## 3. Choose the actor architecture

Every participant training run uses the same reference PPO entrypoint:

```text
tools/run_reference_baseline.py
```

This is intentional. It is the single place where SYNAPSE loads the
environment, applies the ten UI reward weights, collects rollouts,
updates PPO, and writes the checkpoint. The fixed starter actor and every
custom actor use this same path. The compatibility wrapper
`examples/participant_train.py` delegates to it, but you do not need to copy or
replace that wrapper.

To change the network architecture, provide a model file:

```text
participant_code/
  model.py                 # build_actor(obs_size), optional build_critic(obs_size)
```

The launcher imports `build_actor(obs_size)` locally, wraps it with the
reference PPO distribution and critic, and passes it to
`tools/run_reference_baseline.py`. The actor returns two pre-tanh means in
steering/throttle-brake order. See [`participant_code/model.py`](participant_code/model.py).

If you want to change PPO behavior, change the reference implementation in
`tools/run_reference_baseline.py` (and its explicitly imported PPO helper when
an algorithm-level primitive changes). Do not create a second trainer: the
launcher rejects arbitrary trainer paths so the UI reward weights cannot be
bypassed.

### 3.1 Reference training inputs

`tools/train_participant.py` forwards these options to the reference baseline:

| Argument | What it tells your script | Example |
|---|---|---|
| `--track-dir` | Directory containing the complete public `*.json` map set. | `tracks/train` |
| `--config` | The simulation and sensor configuration file. | `config/simulation.json` |
| `--output-dir` | Where your script must save the run. | `artifacts/runs/team-a` |
| `--steps` | Maximum transitions requested in this invocation. | `2000000` |
| `--budget-steps` | Total transitions this run may reach over all invocations. | `2000000` |
| `--teacher-rounds` | Rounds a new run copies the scripted teacher first; `0` starts from nothing. | `5` |
| `--n-envs` | Number of cars simulated at once. | `256` |
| `--rollout-length` | Number of transitions collected per lane before an update. | `128` |
| `--seed` | Reproducibility seed. | `17` |
| `--device` | PPO processor (`cpu` or `cuda`); the simulator remains CPU-side. | `cpu` |
| `--reward` | The ten reward weights used by every PPO rollout. | `examples/baseline_reward.json` |
| `--model` | Optional workspace-local `model.py` exposing `build_actor(obs_size)`. | `participant_code/model.py` |
| `--hparams` | Optional JSON snapshot of PPO hyperparameters. | `examples/ppo_hparams.json` |

The launcher supplies the complete public map set, the simulation contract,
the step total, the selected ten-weight reward file, and
the optional actor/hyperparameter files. `--trainer` remains only as a
compatibility flag for the reference path; arbitrary Python trainers are
rejected. The default PPO and reward behavior are therefore reproducible from
one script.

![Annotated trainer structure: parse arguments, load data, update the model, and save an artifact](docs/assets/training-script-shape.svg)

### 3.2 What your trainer should save

For the included reference path, the run directory must eventually contain:

```text
your-run/
  policy.pt
  policy.json
  training_contract.json
```

The reference trainer may also create checkpoint generations, metrics,
`training_report.md`, and `run_identity.json`. Keep the entire
run directory; the extra files are useful evidence and resume state.

For the safe declarative NumPy path, the artifact directory must contain
**exactly** these three regular files:

```text
numpy-artifact/
  manifest.json
  training_contract.json
  weights.npz
```

The NumPy manifest describes a sequential MLP. Supported activations are
`identity`, `relu`, and `tanh`; the final layer has two `tanh` outputs. Hashes
must match the exact files. The loader rejects extra files, symlinks, object
arrays, non-finite values, bad shapes, and unsupported layers. The full
declarative contract is in [`docs/state_schema.md`](docs/state_schema.md).

If you use a framework or architecture that is not the bundled reference
model, do not assume that a raw framework checkpoint can be packaged. Convert
it to the supported declarative artifact or produce an ONNX graph that obeys
the [ONNX profile](docs/submission_runtime.md#onnx-profile-v1). The evaluator
does not import your training Python, load pickle files, or execute your reward
code.

### 3.3 Optional progress output

The Workshop can follow your training when your trainer prints lines like:

```text
update 1: steps 128/2048 return=12.4 lap=n/a speed=18.2 m/s crash=0 off_track=0.03
```

The exact metrics are yours. The important part is that your program writes
normal text to standard output, flushes periodically, and exits with status 0
when training succeeds. A non-zero exit code is shown as a failed run.

## 4. Run a tiny first experiment

Start small. A 256-transition run is for checking paths and file formats, not
for producing a fast racer.

### 4.1 Train on every public map

This command runs the reference PPO baseline with its default actor:

```bash
.venv/bin/python tools/train_participant.py \
  --reward examples/baseline_reward.json \
  --track-dir tracks/train \
  --config config/simulation.json \
  --output-dir artifacts/runs/first-check \
  --teacher-rounds 0 \
  --steps 256 \
  --budget-steps 1000000 \
  --n-envs 2 \
  --rollout-length 32 \
  --seed 17
```

Read the command from left to right:

1. `.venv/bin/python` uses the installed project environment.
2. `tools/train_participant.py` is the safe launcher around the reference baseline.
3. `--reward ...` selects the ten weights used by PPO for every transition.
4. `--track-dir ...` exposes Bahrain, Monaco and Spa.
5. `--config ...` selects the sensor/physics configuration.
6. `--output-dir ...` selects a new folder for this experiment.
7. `--steps 256` makes this invocation short.
8. `--budget-steps 1000000` lets later commands continue the run up to that total.
9. `--n-envs 2` asks for two parallel lanes.
10. `--rollout-length 32` asks for 32 transitions per lane per update.
11. `--seed 17` makes this attempt reproducible.

To use a custom actor while keeping the same PPO and reward path, add:

```bash
  --model participant_code/model.py
```

When it succeeds, inspect the output:

```bash
find artifacts/runs/first-check -maxdepth 2 -type f -printf '%P\n' | sort
```

For the reference run you should see `policy.pt`, `policy.json`, and
`training_contract.json` among the results. If you do not, stop and fix the
reference baseline before spending more transitions.

### 4.2 Training always uses the complete public set

The participant launcher requires `tracks/train` to contain every public
training map. In this release that means Bahrain, Monaco and Spa. It rejects a
directory that lacks any of them, because a model trained on one
map can learn that map's geometry instead of learning a route-following policy
that transfers to unseen competition maps.

Use this for participant training:

```bash
--track-dir tracks/train
```

The circuit selectors later in this manual are intentionally separate. Choose
one map when you replay, evaluate, package, or race; do not choose one map for
the training run. If you want to inspect Monaco alone, use the evaluator or
replay command with `--track tracks/train/monaco.json` after training.

### 4.3 Understand the two step counts

- `--steps` is the amount requested **this time you start the command**.
- `--budget-steps` is the total the run directory may reach over all commands.
  Pass a higher total to continue a finished run.

One step is one car moving for one tick, so a tick with 256 cars counts 256 steps.
There is no limit on how much you train.

### 4.4 Train a model further

You can train as many models as you like. Each run has its own step limit, which is
frozen once training starts. When a run needs more, pause it and choose **Add 1,000,000
steps to this model**. Training continues from the same actor, optimizer, normalizer,
environment state and random-number state, with the same PPO settings.

**Pause** freezes the trainer in place and **Continue** resumes it. **Stop** finishes the
current update, saves and exits. The trainer also saves every 20 seconds, so a crash loses
at most that much; starting the same run again continues from the last save.

The simulation runs in several processes when there are enough cars to share out. Pass
`--workers 1` to keep it in one, or another number to choose how many.

### 4.5 Research-based starting point for training

SYNAPSE provides a compact, low-dimensional state vector with car telemetry,
ray distances, and track lookahead, plus two bounded continuous controls. Start
with a feed-forward MLP rather than a vision CNN or recurrent network. The
starter in `participant_code/model.py` has six 64-unit layers for the actor and
six for the critic. Racing studies use a range of policy and sensor designs;
none establishes the best architecture for SYNAPSE.

**A new run copies a teacher first.** For five rounds it learns what the scripted
driver would do, which takes about a minute, and then PPO improves on that. Choose
`0` rounds with the teacher in the Workshop, or pass `--teacher-rounds 0`, to skip the teacher.

**You can be the teacher.** In practice, with **Record for training** ticked as it is at first, drive a
lap in the standard car without hitting a wall. The game then asks whether to save it. Choose saved laps under
**Who teaches it** when you design a driver, one for each track; the scripted driver teaches
the other tracks. On the command line, pass `--teacher-laps` with files from
`artifacts/driven-laps`. Laps can only be saved on the computer that runs the game, and
every lap is driven again to check it before it is kept.

Use **2,000,000 environment transitions as an initial experiment ceiling**, not
a promise of convergence. Continuous-control performance varies substantially
by environment and reward design. The defaults simulate 256 cars for 128 steps
each per update, then make 4 passes over those 32,768 transitions in minibatches
of 4,096, with a 0.997 discount. `gae_lambda` is 0.99 so that a crash also counts
against the late braking a few seconds before it. The learning rate starts at `1e-4`
and adapts so that each update moves the policy by about `target_kl`. For the first
`critic_warmup_updates` updates only the critic learns, because a new critic would
mislead a driver that can already drive.
Compare completion, distance, lap time, speed, crashes,
and off-track time across several seeds. Training does not stop early when
progress plateaus: it uses the requested transition count unless you stop it.
Plan the cap and check progress on the Workshop's maps and chart.

While it trains, each run lets the driver try every map in the background and keeps
its best lap of each: `best_laps/<map>.json`, with a summary in `best_laps.json`. The
fastest finished lap wins, and until one finishes, the drive that got furthest. The laps
are for watching; they do not select or replace the trained policy.

Teacher demonstrations used by the optional scripted/imitation helpers are
local diagnostic data and are not event submissions. Participant environment
transitions collected through `tools/train_participant.py` or the `synapse`
SDK are what a run's step count measures.

## 5. Use the Workshop instead of typing commands

The Workshop is a page around the same launcher, not a second trainer or simulator. The start
command opens it together with the game; alone, it starts with:

```bash
.venv/bin/python tools/participant_ui.py --port 8766
```

Open <http://127.0.0.1:8766/> on the same computer and keep the terminal open. It runs
local code, so it only answers this computer; do not expose it to the internet.

- **Garage:** all your drivers, with their best lap of each map. **Race** opens the game
  with that driver at the wheel, **Train more** continues its
  training, and **Copy** starts a new driver from its design.
- **Design:** drag the distance sensors around the car, pick a character and adjust what
  the driver wants. **Advanced** holds everything else: training steps, teacher rounds,
  cars at once, seed, exact sensor angles and reward weights, and whether to use the
  network in `participant_code/model.py`: six layers, until you edit it to write your own. For a quick trial, ask for `256` steps with `2` cars.
- **Training:** the cars on each map, a chart of how the driver improves, and its best laps
  in 3D. **Stop and save** keeps the progress, and training can go on later. **Advanced**
  has the log, the training report and a test of the driver and its exported network on
  every map.

Each driver lives in `artifacts/runs/<name>`: its design, `run_config.json`,
`reward_config.json`, checkpoints and best laps. The game finds it there by its name and keeps
the exported network in its `game` folder, so there is nothing to move or export. Going onto the runoff does not end an
episode. Touching a barrier, finishing a lap, driving too far backward, getting stuck or
reaching the step limit does.

## 6. Sensors and actions: what the model sees and does

With the default configuration, every observation is a vector of 23 `float32`
values:

```text
9 driving-state values
9 boundary-ray values
4 curvature-lookahead values
1 local-width value
```

The exact default order is:

```text
speed, longitudinal_velocity, lateral_velocity, yaw_rate,
lateral_offset, heading_error, previous_steering,
previous_longitudinal, steering_angle,
ray_0 ... ray_8,
curvature_lookahead_0 ... curvature_lookahead_3,
local_width
```

The full field table, ranges, and units are in
[`docs/state_schema.md`](docs/state_schema.md). The observations are
track-relative: there is no absolute x/y position, absolute heading, track ID,
or absolute lap-progress value.

The model returns exactly two finite numbers in `[-1, 1]`, in this order:

```text
action[0] = steering
action[1] = throttle_brake
```

For `throttle_brake`, positive means throttle, zero means coast, and negative
means braking. Do not swap the two outputs. Do not return NaN or infinity.

### 6.1 Optional ray changes

The Workshop allows 1–16 unique ray angles from `-90` through `90` degrees. The
angle list must include `0`, the forward center ray. For example:

```text
-30,0,30
```

creates three rays and therefore a 17-value observation (`10 + 3 + 4`). The
default list is:

```text
0,-15,15,-30,30,-60,60,-90,90
```

Changing rays changes the observation size and the configuration hash. Start a
new output directory after changing them. Do not resume a run that was trained
with a different ray order. The contract is designed to reject that mismatch
instead of silently feeding the model the wrong numbers.

## 7. Reward design and parameter tuning

SYNAPSE publishes raw transition signals, and the reference baseline converts
the ten reward weights into the PPO reward on every training transition.
The checkpoint signal fires once the first time an episode reaches each of 16
equal-distance zones. Its default reward is +1 per newly reached zone, adding a
progress milestone bonus on top of the dense percentage-of-lap progress signal.
Training reports average zones reached during each training update,
alongside lap completion and return.
This keeps reward tuning visible, reproducible, and shared by the default and
custom-architecture paths. Participant training does not provide a second
reward callback or a second trainer; change `tools/run_reference_baseline.py`
when the reference PPO behavior itself needs to change.

The starter reward file is:

```json
{
  "schema_version": 1,
  "weights": {
    "progress": 12.0,
    "speed": 0.5,
    "curvature_matched_speed": 0.25,
    "off_track": -1.5,
    "crash": -10.0,
    "stuck": -8.0,
    "lap_complete": 20.0,
    "checkpoint": 1.0,
    "time": -0.15,
    "steer_smoothness": -0.05
  }
}
```

Plain-English meanings of the ten signals:

| Signal | Meaning | Typical symptom when too weak |
|---|---|---|
| `progress` | Reward for moving forward along the route. | The car does not try to advance. |
| `speed` | Reward related to forward speed. | The car is safe but very slow. |
| `curvature_matched_speed` | Encourages speed appropriate to the bend. | The car enters corners too fast. |
| `off_track` | Penalty while all four wheels are off the road. One wheel on the grass already costs grip and speed. | The car cuts across runoff. |
| `crash` | Penalty for a crash/contact event. | The car repeatedly hits barriers. |
| `stuck` | Penalty for failing to move. | The car sits at the start. |
| `lap_complete` | Bonus when the episode completes its lap target. | The car gives up before a lap. |
| `checkpoint` | Progress milestone bonus per new zone (one-time per zone, 16 zones per lap). | The car has no extra incentive to reach the next zone. |
| `time` | Small pressure against wasting time. | The car drives safely but never commits. |
| `steer_smoothness` | Penalty for abrupt steering changes. | The car oscillates left/right. |

### 7.1 The recommended tuning loop

![Annotated one-change-at-a-time tuning loop](docs/assets/tuning-loop.svg)

Use this loop instead of changing five values and guessing which one helped:

1. **Baseline:** run 256 transitions with the starter reward, seed 17, default
   rays, and the complete public training set (`tracks/train`). Replay or
   evaluate one map at a time after training.
2. **Inspect:** build a replay. Look for a crash, a stuck start, excessive
   steering oscillation, or a car that is safe but motionless.
3. **Change one input:** for example, change only `off_track` from `-1.5` to
   `-3.0`. The reference baseline receives the resulting weight through
   `reward_config.json`; the actor architecture and PPO stay fixed.
4. **Use a new output directory:** for example,
   `artifacts/runs/off-track-stronger`. This prevents incompatible run identity
   files from being mixed together.
5. **Retrain:** keep all other values, map choices, and seed the same for the
   first comparison.
6. **Replay and evaluate:** compare the actual driving, not only the printed
   training return.
7. **Keep or revert:** record the change in a notebook or text file, then try
   the next single change.
8. **Check every map:** a change that helps Monaco but makes Spa crash is not a
   reliable improvement.

### 7.2 Example: stronger off-track penalty

Copy the reward file, edit one number, and run a fresh directory:

```bash
cp examples/baseline_reward.json participant_code/reward_off_track.json
# Edit only "off_track": -0.3 to "off_track": -0.6

.venv/bin/python tools/train_participant.py \
  --reward participant_code/reward_off_track.json \
  --track-dir tracks/train \
  --config config/simulation.json \
  --output-dir artifacts/runs/off-track-stronger \
  --steps 2048 --budget-steps 1000000 \
  --n-envs 2 --rollout-length 32 --seed 17
```

Do not reuse `artifacts/runs/first-check` for a different reward file. A saved
run identity deliberately rejects that combination.

### 7.3 Example: compare two seeds

Keep the reward and maps fixed and change only the seed and output folder:

```bash
.venv/bin/python tools/train_participant.py \
  --reward examples/baseline_reward.json \
  --track-dir tracks/train --config config/simulation.json \
  --output-dir artifacts/runs/seed-17 \
  --steps 2048 --budget-steps 1000000 --n-envs 2 --rollout-length 32 --seed 17

.venv/bin/python tools/train_participant.py \
  --reward examples/baseline_reward.json \
  --track-dir tracks/train --config config/simulation.json \
  --output-dir artifacts/runs/seed-23 \
  --steps 2048 --budget-steps 1000000 --n-envs 2 --rollout-length 32 --seed 23
```

Two seeds are two separate experiments. They are not two models inside one
run directory.

### 7.4 Safe starter values for reference PPO

For the reference trainer, begin here:

| Parameter | First smoke | Small experiment | Why |
|---|---:|---:|---|
| `steps` | 256 | 2,048 or more | Work done by this command. |
| `budget-steps` | 1,000,000 | 2,000,000 | Total for the run directory. |
| `n-envs` | 1 | 256 | More cars at once train much faster. |
| `rollout-length` | 16 or 32 | 128 | Must multiply with `n-envs` to at most 65,536. |
| `seed` | 17 | 17, then 23 | Repeatability and variability checks. |
| `learning-rate` | `0.0001` | `0.0001` | Starting rate for actor and critic; it adapts during training. |
| `update-epochs` | `2` for a smoke | `4` default | Each epoch shuffles into 4,096-sample minibatches. |

Change one row at a time. A large `n-envs * rollout-length` product is not
automatically better; it uses more memory and makes a short smoke run harder
to interpret.

## 8. Replay the model with the renderer

The renderer is a viewer. It consumes a validated replay produced by Python;
it never runs the environment itself.

### 8.1 In the Workshop

Open a driver and press **Watch** next to a map to see its best lap there in 3D. No ONNX
export is needed.

### 8.2 Command-line replay for a reference run

Create the replay directory first:

```bash
mkdir -p artifacts/replay
.venv/bin/python tools/export_replay.py \
  --weights artifacts/runs/first-check/policy.pt \
  --metadata artifacts/runs/first-check/policy.json \
  --contract artifacts/runs/first-check/training_contract.json \
  --track tracks/train/monaco.json \
  --config config/simulation.json \
  --participant-id first-check \
  --output artifacts/replay/first-check-monaco.json
```

Open a local Pygame viewer:

```bash
.venv/bin/python tools/run_pygame.py \
  --replay artifacts/replay/first-check-monaco.json
```

On a machine without a display, render one frame:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  .venv/bin/python tools/run_pygame.py \
  --replay artifacts/replay/first-check-monaco.json --headless
```

For a dependency-free browser file:

```bash
.venv/bin/python tools/build_replay.py \
  artifacts/replay/first-check-monaco.json \
  --output artifacts/replay/first-check-monaco.html

.venv/bin/python -m http.server 8765 --bind 127.0.0.1 \
  --directory artifacts/replay
```

Open `http://127.0.0.1:8765/first-check-monaco.html`. Playback controls,
recorded telemetry, events, the car pose, and the final Python result come from
the replay. A DNF is not silently turned into a lap.

## 9. Evaluate before packaging

For a reference artifact, run the deterministic evaluator twice:

```bash
.venv/bin/python tools/evaluate_policy.py \
  --weights artifacts/runs/first-check/policy.pt \
  --metadata artifacts/runs/first-check/policy.json \
  --contract artifacts/runs/first-check/training_contract.json \
  --track tracks/train/monaco.json \
  --config config/simulation.json \
  --repeats 2 \
  --output artifacts/evaluation/first-check-monaco.json
```

Useful statuses are `finished`, `dnf_crash`, `dnf_timeout`, `dnf_stuck`, and
`dnf_backward`. The evaluator uses a fixed start and a frozen preprocessing
mapping. Repeated runs should have the same trajectory digest. A training
return is not a race score; inspect `status`, lap time when finished, off-track
time, and the replay.

For a safe NumPy artifact, use:

```bash
.venv/bin/python tools/evaluate_participant.py \
  --artifact-dir path/to/numpy-artifact \
  --track tracks/train/monaco.json \
  --config config/simulation.json \
  --repeats 2 \
  --output artifacts/evaluation/numpy-monaco.json
```

Repeat the command with `tracks/train/bahrain.json` and `tracks/train/spa.json` before deciding which run is
better.

## 10. Export ONNX

The live interface uses ONNX, not a trainer script and not a raw Torch
checkpoint. Setup normally installs the optional evaluator dependencies
(`requirements-evaluator.lock`). If setup skipped them, install them once
manually:

```bash
.venv/bin/python -m pip install -r requirements-evaluator.lock
```

### 10.1 Export the bundled reference artifact

The output directory must be new:

```bash
mkdir -p artifacts/submissions
.venv/bin/python tools/export_onnx.py \
  --reference \
  --source artifacts/runs/first-check \
  --output artifacts/submissions/first-check
```

Check that it contains exactly:

```text
artifacts/submissions/first-check/
  manifest.json
  training_contract.json
  model.onnx
```

The exporter validates the graph before returning. It embeds any saved
preprocessing so the evaluator does not apply it a second time.

### 10.2 Export a declarative NumPy artifact

For a directory containing exactly `manifest.json`, `training_contract.json`,
and `weights.npz`, omit `--reference`:

```bash
.venv/bin/python tools/export_onnx.py \
  --source artifacts/numpy-artifact \
  --output artifacts/submissions/numpy-model
```

Do not submit the trainer, reward file, Python source, pickle, or Torch
checkpoint as the model-only live submission. They are useful for training
provenance but are not the ONNX runtime input.

The current profile expects one float32 input named `observations` with shape
`[1, N]` and one float32 `actions` output with shape `[1, 2]`. The final output
is `tanh`, and the allowed graph operators and limits are listed in
[`docs/submission_runtime.md`](docs/submission_runtime.md).

## 11. Build an ONNX submission package

Use a **new** output directory every time. This creates the model package that
the live runner consumes. It does not select or copy a circuit:

```bash
.venv/bin/python tools/package_live_submission.py \
  --model-only \
  --source artifacts/runs/first-check \
  --output artifacts/onnx-packages/team-a \
  --participant-id team-a
```

The source run must contain the recognized reference files. For a NumPy source,
pass the directory that contains its three exact artifact files instead.
If the source is an imported ONNX artifact without a saved `run_config.json`,
also pass its matching config explicitly:

```bash
  --config artifacts/runs/external/run_config.json
```

The package looks like this:

```text
artifacts/onnx-packages/team-a/
  README.md
  package_manifest.json       # hashes and provenance
  config/simulation.json       # matching saved config
  submission/
    manifest.json
    training_contract.json
    model.onnx
  provenance/
    run_config.json            # when available
    reward_config.json         # when available
    run_identity.json          # when available
    training_report.md         # when available
```

The package builder checks the model contract against the copied config and
records SHA-256 hashes. It does not copy a track, replay, training Python, Torch
checkpoint, or reward callback into the model submission. During a live heat,
the runner receives the event/local-test map and config separately and invokes
the ONNX model for fresh actions on every tick.

![Annotated package flow: saved run to ONNX package to Python live heat](docs/assets/package-live.svg)

The Workshop does the same when you press **Race** on a driver, and keeps the package in
`artifacts/onnx-packages/`. An organizer's live runner provides competition maps separately.

## 12. Run two models against each other

The local heat is a ghost race: entrants share the same Python track/config but
do not collide with one another. Python calls each model, validates its action,
advances physics, and records the result.

### 12.1 Direct live runner

Setup normally installs the live dependencies (`requirements-live.lock`). If
setup skipped them, install them once manually:

```bash
.venv/bin/python -m pip install -r requirements-live.lock
```

Run two packages for a short local heat:

```bash
.venv/bin/python tools/run_live_onnx.py \
  --entrant team-a artifacts/onnx-packages/team-a/submission \
  --entrant team-b artifacts/onnx-packages/team-b/submission \
  --track tracks/train/monaco.json \
  --config config/simulation.json \
  --output-dir artifacts/live-results/monaco-team-a-team-b \
  --port 0 \
  --max-steps 240 \
  --policy-budget-ms 20 \
  --late-policy strict_scored \
  --telemetry-stdout
```

The runner prints a WebSocket address such as:

```text
ws://127.0.0.1:32949/live/v1
```

The final report is:

```text
artifacts/live-results/monaco-team-a-team-b/live-race.json
```

`strict_scored` marks an entrant `dnf_inference` when an action is late,
missing, invalid, or fails. `trusted_live` may hold the previous action for a
local visual demo, but it is not the strict scored behavior:

```bash
--late-policy trusted_live
```

### 12.2 Connect the read-only renderer

In another terminal, serve the renderer folder:

```bash
.venv/bin/python -m http.server 8765 \
  --bind 127.0.0.1 --directory renderer
```

Open the printed live URL by adding the WebSocket query parameter:

```text
http://127.0.0.1:8765/?live=ws://127.0.0.1:32949/live/v1
```

Replace the WebSocket address with the one printed by your own heat. The
browser receives `hello`, ordered state packets, and an `end` packet. It cannot
send actions back to Python. Slow browser rendering can drop intermediate
display packets without changing the race.

### 12.3 Race other people online

The arena is a small game server. Players open a web page, join a room with an
invite link and race each other as ghosts, up to four at a time. Each browser simulates
its own car, driven by hand or by the player's own model, and the server passes the
cars' positions around. House drivers fill the empty grid places. The race ends when
everyone has finished or given up, and at most 90 seconds after the first finisher.

One person runs the server, which serves the page and the rooms:

```bash
.venv/bin/python tools/arena.py serve --bind 0.0.0.0
```

Players open `http://SERVER-ADDRESS:8770`, choose **Race online**, and press **Play** or
enter a room code. Finishers rank by lap time, with one point for each car beaten.
Browsers report their own cars, so a player could cheat: treat the standings as friendly.

### 12.5 Drive the car yourself

Start the arena server and open `http://localhost:8770`.

- **Race** is one lap from a standing start against the three house drivers and your
  own best race, all as ghosts. It shows the gap to each of them at your place on the
  track. Press R to restart and Esc to pause.
- **Practice** is lap after lap, alone or against up to three of the drivers you trained on
  this computer: choose them under **Race my drivers**. **Tune the car** changes the car on that page only;
  **Copy settings** gives the values to put in `config/simulation.json`. Changing that
  file means retraining every model.

Drive with the arrow keys or WASD and brake with Space. Best laps and races are kept
in the browser.

Both pages run `renderer/physics.js`, a copy of `racing_event/physics.py`. After an
intended change to the Python physics, run `tools/record_physics_trace.py` and
update the copy until `node --test tests/physics.test.cjs` passes.

To let your model drive, press **Race** on it in the Workshop, or choose it under **Your car**
in the solo race's pause panel or in an online room. A room on somebody else's server can't
see your drivers: there, pick the three files in `artifacts/runs/<name>/game` (made when the driver
first races on your own computer). It runs in your browser, and only you see what it senses; press C to film it. A model may use any
distance sensors the Workshop allows, but the engine version, car and race rules must be the
game's own.

`renderer/onnx.js` runs the model and `renderer/senses.js` is a copy of
`racing_event/observation.py`. After changing the observations or the supported operators,
run `tools/record_model_trace.py` and update the copies until
`node --test tests/autopilot.test.cjs` passes.

The house drivers' laps in races and behind the main menu are recordings. Record them again
with `tools/record_house_laps.py` after changing the physics, a circuit or a house
driver.

## 13. Optional reference resume and fine-tuning

The reference PPO has a checkpoint-aware command for experiments. This is the
same training path used by the default and custom-architecture runs.

To continue the same reference run, reuse the same output directory, reward,
config, maps, ray order, and seed. Change only the invocation
limit when you understand the checkpoint rules:

```bash
.venv/bin/python tools/train_participant.py \
  --reward examples/baseline_reward.json \
  --track-dir tracks/train \
  --config config/simulation.json \
  --output-dir artifacts/runs/first-check \
  --steps 256 --budget-steps 1000000 \
  --n-envs 2 --rollout-length 32 --seed 17
```

For the reference-only best-selection and warm-start controls, read
[`docs/participant_guide.md`](docs/participant_guide.md). A selected `best/`
artifact is not automatically the one the Workshop races; check which
directory you export.

## 14. Final checks before calling a model ready

Run the project checks from the repository root:

```bash
make test
node --test tests/*.test.cjs
node --check renderer/app.js
node --check renderer/live_source.js
make render
git diff --check
```

For a map/contract check:

```bash
.venv/bin/python tools/build_training_manifest.py
.venv/bin/python -m py_compile racing_event/*.py tools/*.py
```

For a practical participant check, do all of these:

- train a tiny run;
- replay it on Monaco;
- replay or evaluate it on Bahrain and Spa;
- export ONNX;
- package it into a new directory;
- run a short two-entrant heat; and
- inspect `live-race.json` for inference failures and deadline misses.

The renderer check is successful when Python creates a valid replay and Pygame
or the browser displays it. A renderer does not prove that the model is good;
the replay and evaluator result are the evidence.

## 15. Troubleshooting

### “participant training always uses tools/run_reference_baseline.py”

The participant launcher intentionally rejects arbitrary trainer scripts. Leave
the reference entrypoint selected, put architecture changes in
`participant_code/model.py`, and edit `tools/run_reference_baseline.py` when
you need to change PPO behavior.

### “track_dir is not a directory” or “contains no JSON tracks”

Pass a folder, not a single file:

```bash
--track-dir tracks/train
```

For training, always pass `tracks/train`, which contains every public map. A
single-map folder is only for replay or evaluation after training, for example
`--track tracks/train/monaco.json`.

### “saved run_config.json is required”

Replaying a run needs its exact saved sensor/config file. Train
in the Workshop, or create a run directory first and pass that exact file
as `--config`:

```bash
mkdir -p artifacts/runs/cli-run
cp config/simulation.json artifacts/runs/cli-run/run_config.json
```

Use the same config file that trained the model, especially if you changed ray
count or order. A mismatch changes the model's observation contract.

Then use `--config artifacts/runs/cli-run/run_config.json` during training.
Keep the file in the run directory for replay and packaging.

### “config mismatch” or a ray-order error

You changed the config or ray list while reusing a run. Start a new output
directory. A model trained with a different observation size must not be fed
the old contract.

### “live package output must be a new directory”

Choose a new package name. For example, change
`team-a-monaco` to `team-a-monaco-v2`. This avoids silently overwriting a
package whose hashes have already been recorded.

### The replay says `dnf_crash`, `dnf_stuck`, or `dnf_timeout`

That is a real Python result, not necessarily a tool failure. Open the replay,
check the first event, and tune one thing at a time. A tiny 256-step smoke run
may end in a DNF simply because it is too short to finish a lap.

### The live result says `dnf_inference`

Check the entrant's `deadline_misses` and `inference_failures` in
`live-race.json`. Confirm that `model.onnx` is valid, that its input is
`[1, N]`, that its output is `[1, 2]`, and that all actions are finite and in
`[-1, 1]`. Use `trusted_live` only to diagnose a local display; use
`strict_scored` for the meaningful test.

### The Pygame window does not appear

Pygame opens on the machine running Python. On a headless machine, use the
browser replay or a one-frame check:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  .venv/bin/python tools/run_pygame.py \
  --replay artifacts/replay/first-check-monaco.json --headless
```

### A port is already in use

Use another unused port for the Workshop, renderer, or live runner. Passing
`--port 0` to the live runner asks the operating system to choose a free live
WebSocket port; copy the printed address into the renderer URL.

## 16. What is authoritative and what is provisional

Python owns physics, observations, actions, termination, timing, live
deadlines, and results. Pygame and the browser are read-only presentation
layers. Participants own their model, optimizer, preprocessing, training
algorithm, and reward implementation.

This checkout contains a working engineering profile. Event-wide budget rules,
held-out maps, final ranking, final dates, and the organizer's production
isolation image still require release decisions. The ONNX runtime profile and
isolation boundaries are documented in
[`docs/submission_runtime.md`](docs/submission_runtime.md); read that document
before treating a local preview as an event submission.

## 17. Platform and security notes

The game, the Workshop and training run on Windows, Linux and Macs with Apple silicon, with
Python 3.11. `model.py`, trainer scripts,
and reward callbacks are participant code and execute locally. The evaluator
does not import them; it accepts only the validated ONNX submission and should
run it in the model-only isolated worker.

## 18. Useful reference documents

- [`docs/participant_guide.md`](docs/participant_guide.md) — exact reference
  resume, warm-start, selection, replay, and evaluation details.
- [`docs/state_schema.md`](docs/state_schema.md) — observation/action fields,
  bounds, artifacts, and normalization.
- [`docs/submission_runtime.md`](docs/submission_runtime.md) — ONNX graph
  profile, package contents, trusted preview, and isolated evaluation.

When in doubt, first run the smallest command that exercises the part you are
changing. A 256-step training run, one replay, and a short live heat usually
find a path or contract error before a long experiment spends time.
