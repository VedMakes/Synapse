# SYNAPSE: bring-your-own-architecture review and roadmap

Repository VedMakes/Synapse, commit ccf5321 (merge of PR #3, Participant-ENV). Reviewed 27 October 2026.

## 1. Summary

The intent is a clean split. Participants own the model architecture. Reward weights are tuned independently from the dashboard. SYNAPSE owns everything else: the environment, budget accounting, the observation and action contract, ONNX packaging, validation and evaluation.

The reward half of that split works today. The architecture half does not. The bundled PPO trainer accepts exactly one model class with hidden sizes fixed at (64, 64). Anyone who wants a different architecture must write their own environment loop, budget handling and artifact files (about 50 lines of contract and hash code), then hand-convert the model into a NumPy MLP. There is no way to hand SYNAPSE a finished ONNX file.

Three changes deliver the intent:

1. **A pluggable actor.** The participant supplies one function that builds their network; the platform runs PPO on it.
2. **A model checker.** It exports, validates, times and parity-checks the network in seconds, without spending training budget.
3. **An ONNX import path.** Models trained anywhere enter the same watch, evaluate and race flow.

Four first-run bugs (Appendix A) should be fixed before any of that, because they break the flow for a participant who follows the README exactly.

## 2. Scope and confidence

**Read in full:** ppo.py, rollout.py (hyperparameters and collector), run\_reference\_baseline.py, reward.py (config and callback boundary), onnx\_artifact.py, export\_onnx.py, client\_budget.py, train\_participant.py, participant\_ui.py (server, handler and form), the README, Makefile, lock files and Dockerfile.

**Skimmed:** vector\_env.py, observation.py, live\_race.py, package\_live\_submission.py, the dummy trainers.

**Not read:** reference\_checkpoint.py, isolated\_policy.py, export\_replay.py, evaluate\_participant.py, track and physics code. Where a proposal depends on those files, the text says so.

**Ran:** a fresh clone and the test suite. 237 tests ran; 221 passed. The 16 that failed all trace to torch not being installable in my sandbox, so they say nothing about the repository. I reproduced two bugs directly: the default output directory being rejected, and an uncaught ModuleNotFoundError when onnx is missing.

**Not run:** real training, a live race, the Pygame window, the browser UI end to end. Every proposal below is an untested design. Effort sizes are rough: S = hours, M = a day or two, L = several days.

## 2a. Status update (Dec 2026)

This section annotates the review above; the original analysis is kept as written. Checked against the current checkout on 23 December 2026.

| Workstream | Status | Evidence |
| --- | --- | --- |
| A: pluggable actor | Implemented | `--model` and `--hparams` in tools/train_participant.py:140-141; model and hparams hashes in the run identity |
| B: model checker | Implemented | tools/check_model.py; dashboard checker panel and `/api/check-model` |
| C: ONNX import/export | Implemented | tools/import_onnx.py; racing_event/onnx_export.py. C5 provenance is still an organizer decision |
| D: SDK and metrics | Implemented | synapse/\_\_init\_\_.py exports make\_env, parse\_args, save; examples/random\_numpy.py, imitation\_train.py, minimal\_ppo.py; structured SYNAPSE\_METRIC parsing |
| E: fork, best selection, runs table | Mostly implemented | `--init-from` in tools/run\_reference\_baseline.py:78; `/api/runs` and the runs table in tools/participant\_ui.py; best selection with `--fine-tune` |
| F: early failure release | Partially implemented | allocation released when the trainer exits before a checkpoint (tools/train\_participant.py:225); teacher/imitation budget policy still open |
| G: dashboard | Partially implemented | checker panel, runs table, both-map evaluation and live heat exist; model-source selector and form persistence remain |
| H: docs and template | Implemented | participant\_code/model.py template; docs/state\_schema.md and docs/submission\_runtime.md exist; examples/ |
| Appendix A: first-run bugs | Addressed | participant\_run untracked; setup installs the evaluator and live locks; a failed trainer releases its allocation; the docs links resolve |

**Recently completed hardening.** Artifact size and shape bounds, replay script-data escaping (XSS), participant ID validation, dashboard security headers and report-size caps, and a CI workflow (.github/workflows/ci.yml) covering the core suite, dashboard JS tests, renderer syntax checks and the evaluator suites.

**Still requiring organizer input.** Appendix B is unchanged: layer set, critic ownership, budget stance, imported-model provenance, checker parity and fork cost. Security decisions that could be made in the repository are recorded in docs/security_posture.md (live WebSocket Origin/auth, renderer supply chain and CSP, artifact FIFO TOCTOU, accepted risks).

## 3. Intent versus reality

| Area | Intent | Today | Where |
| --- | --- | --- | --- |
| Model architecture | Participant-owned | Reference model is fixed at hidden sizes (64, 64); PPOTrainer rejects any other class; exporter finds layers by the names trunk.0, trunk.2, policy\_mean | ppo.py, export\_onnx.py |
| Reward weights | Tuned from the UI | Works. Nine signals, limit ±100, saved per run, hashed into the run identity | reward.py, participant\_ui.py |
| PPO hyperparameters | Tunable | Only CLI flags on the reference trainer (learning rate, update epochs). The dashboard form has no fields for them | run\_reference\_baseline.py |
| Observation scaling | n/a | Observations are already statically normalized to roughly \[-1, 1\]. The reference adds a running normalizer on top and embeds it in the ONNX graph | observation.py |
| Budget | Enforced | Counted only inside RolloutCollector. env.py and vector\_env.py never mention a budget, so a custom loop calling env.step directly is not counted | rollout.py |
| Getting a model to ONNX | Easy | Two sources only: the reference PyTorch model, or a NumPy artifact with exactly manifest.json, training\_contract.json, weights.npz | export\_onnx.py |
| Custom trainer | Easy | Must hand-build a TrainingContract, hashes, manifest and RunBudget wiring. Only example is in participant\_run/dummy\_trainers | run\_lightweight.py |
| Progress display | Works for any trainer | Dashboard parses one exact stdout line format; anything else shows no progress and no error | participant\_ui.py |

## 4. Roadmap at a glance

| ID | Item | Priority | Effort | Depends on |
| --- | --- | --- | --- | --- |
| A | Pluggable actor for the PPO trainer | P0 | L | none |
| B | Model checker (CLI and dashboard) | P0 | M | A (shares the exporter) |
| C | ONNX import, generic export, numpy helper, ONNX replay | P0 | M to L | none |
| D | synapse SDK, env-level budget, metrics protocol, examples | P1 | M | A, C |
| E | Reward-tuning loop (fork, best selection, contributions, runs table) | P1 | L | A |
| F | Budget semantics decision and allocation accounting | P1 | S to M | decision |
| G | Dashboard changes | P1 | M | A to E |
| H | Template, docs, examples | P2 | S to M | A to D |
| App. A | Blocking first-run bugs | P0 | S | none |

## 5. Workstream A: pluggable actor (P0)

### What is wrong

PPOTrainer checks isinstance(policy, FixedMLPActorCritic) and also reads policy.observation\_size, policy.\_tensor, policy.evaluate\_actions and policy(obs) returning a (mean, value) pair. PPOHyperparameters carries a hidden\_sizes field, but the trainer raises if it is anything other than (64, 64). The exporter pulls weights by layer name. The coupling surface is small, which is what makes this tractable.

### Design

**A1. Base class.** Move act, evaluate\_actions, value and as\_policy into a base class that depends only on a forward pass. The participant supplies an actor; the platform supplies the critic and the action distribution.

```python
class ActorCritic(nn.Module):
    def __init__(self, actor, observation_size, critic=None, log_std_init=-0.5):
        super().__init__()
        self.actor = actor                      # participant-owned
        self.critic = critic or default_critic(observation_size)   # platform-owned
        self.log_std = nn.Parameter(torch.full((2,), log_std_init))
        self.observation_size = observation_size

    def forward(self, obs):
        x = obs.float()
        return self.actor(x), self.critic(x).squeeze(-1)   # (pre-tanh mean, value)
```

**A2. Keep FixedMLPActorCritic** as a subclass (shared trunk, current artifact format) so existing runs and tests keep working. tests/test\_ppo.py and test\_reference\_checkpoint.py will need updating where they assert the isinstance check.

**A3. Pre-tanh contract.** The participant actor returns the pre-tanh mean, shape \[B, 2\]. PPO uses a tanh-normal policy, so it needs the latent mean. The platform appends the final Tanh at export, which also satisfies the validator rule that the last node is a Tanh whose output is named actions. Deterministic evaluation is tanh(mean); training samples from the distribution. Document this difference, because participants will otherwise wonder why training and racing behave differently.

**A4. Model file hook.** A new optional argument, --model participant\_code/model.py, exposing build\_actor(obs\_size) and optionally build\_critic(obs\_size). Load it with importlib from a workspace-checked path, in the trainer process (the same trust level as the trainer script today). Forward it from train\_participant.py only when set, exactly as --reward is handled, so custom trainers that do not know the flag are not broken.

**A5. Run identity.** Add the model file SHA-256 and actor parameter count to run\_identity.json and to the reference identity block. Changing the architecture then forces a new output directory, the same way changing ray angles does today.

**A6. Resume.** Rebuild the actor with build\_actor, then load\_state\_dict. reference\_checkpoint.py most likely assumes the fixed class (I did not read it), so expect changes to its publish and restore paths.

**A7. Hyperparameters as data.** The dashboard already writes reward\_config.json. Do the same for training knobs: write hparams.json (learning rate, update epochs, clip range, entropy coefficient, gamma, GAE lambda, max grad norm) and forward it as an optional --hparams argument. The README already lists learning rate and update epochs as tunable, but the form cannot set them. This extends the same pattern that makes reward weights UI-tunable.

**A8. Initialization guidance.** The reference model starts with a policy-mean bias of (0.0, 0.5), which biases toward throttle. A custom actor without it may sit still and trigger the stuck penalty. Put this in the template and the checker output as a hint.

### Example participant file

```python
# participant_code/model.py
import torch
import torch.nn as nn

def build_actor(obs_size: int) -> nn.Module:
    # Return PRE-tanh outputs: [B, obs_size] -> [B, 2]. SYNAPSE adds the final Tanh.
    net = nn.Sequential(
        nn.Linear(obs_size, 128), nn.Tanh(),
        nn.Linear(128, 64), nn.Tanh(),
        nn.Linear(64, 2),
    )
    with torch.no_grad():
        net[-1].bias.copy_(torch.tensor([0.0, 0.5]))   # mild throttle bias
    return net
```

### Acceptance

- A 128/64 actor trains two updates, saves, resumes, exports and loads through load\_onnx\_artifact.
- Changing model.py in an existing output directory is rejected with a clear message.
- The reference model still reproduces its current artifacts bit for bit.
- Participants who build a different architecture see their parameter count in the dashboard.

## 6. Workstream B: model checker (P0)

A command, make check-model MODEL=participant\_code/model.py, and a dashboard panel with the same output. It spends no allocation and writes nothing except an optional model\_check.json in a scratch directory.

**Checks, in order**

1. Import the model file in a subprocess with a timeout (it is participant code; the checker should not run it inside the dashboard server).
2. Build the actor with the current ray configuration, so obs\_size matches what training will use.
3. Forward pass on random and on zero observations: shape \[B, 2\], finite values.
4. Export with the generic exporter (workstream C2).
5. Run the existing validate\_model and load\_onnx\_artifact.
6. **Parity:** run 256 random observations through the torch actor plus tanh and through ONNX Runtime; fail above 1e-5 absolute difference. This catches silent export mismatches.
7. **Budgets:** report parameters against the 1,000,000 limit, node count against 128, and single-thread CPU latency against the 20 ms live budget. With a 1M parameter ceiling latency is unlikely to bind, but the checker should measure rather than assume.
8. **Behavior probe (optional):** a few zero-action and mean-action steps in the environment, reporting whether the car moves at all. This catches the stationary-start problem from A8.

**Layer-level messages.** The validator only knows what is in its whitelist: Gemm, MatMul, Add, Sub, Mul, Div, Min, Max, Relu, Tanh, Sigmoid, Clip, Identity, Cast. Map common PyTorch modules to that set so errors are actionable:

| Module | Result | Suggestion |
| --- | --- | --- |
| nn.Linear, Tanh, ReLU, Sigmoid | allowed | none |
| nn.GELU, SiLU, ELU, LeakyReLU | not in profile | use Tanh or ReLU, or ask the organizers to widen the profile |
| nn.LayerNorm, BatchNorm | not in profile | fold normalization into the weights, or drop it |
| nn.Softmax, Conv, LSTM, GRU | not in profile | the policy is stateless at batch size 1 |
| Skip connections via Add | allowed | residual dense networks are supported |

Sample output:

```text
model: participant_code/model.py   obs_size: 23 (9 rays)
parameters: 12,418 / 1,000,000     nodes: 9 / 128
export: ok (opset 17)              validator: ok
parity: max abs diff 3.1e-07       latency: 0.04 ms (budget 20 ms)
hint: final-layer throttle bias is 0.0; reference starts at 0.5
```

Optionally gate the dashboard Start button on a passing check for the current model hash.

## 7. Workstream C: ONNX in and out (P0)

**C1. tools/import\_onnx.py.** Input: a finished model.onnx and a run directory. It runs validate\_model, builds the manifest and canonical contract from the run run\_config.json, and writes the exact three-file artifact (manifest.json, training\_contract.json, model.onnx). Output must be a new directory, like every other exporter.

**C2. Generic export helper.** Used by the checker, the SDK and the PPO path. It calls torch.onnx.export with opset\_version=17, dynamo=False, a batch-one dummy input, input name observations and output name actions. Defaults differ between torch versions (newer releases default to the dynamo exporter and a higher opset), so set both explicitly. I have not tested which defaults torch 2.7.1 uses. Then post-process: the validator forbids Constant nodes, rank above 2 and any opset other than 17, so convert Constant nodes to initializers, set ir\_version to 10, strip metadata, and re-run the validator.

**C3. NumPy and non-torch path.** A save\_layers(list\_of\_(weights, bias, activation), out\_dir) helper wrapping the existing declarative artifact writer, for sklearn, JAX or hand-rolled models.

**C4. Replay, evaluate and race on ONNX.** The dashboard replay sources are Reference and NumPy artifact only. Extend loaders to detect an ONNX package so every path ends in the same flow. race.py and live\_race.py already run ONNX. I have not read export\_replay.py or evaluate\_participant.py, so the effort here is unknown until they are read.

**C5. Provenance for imported models.** The contract records training track ids, hashes and a config hash. An imported model was trained elsewhere, so the tool can only record the participant claim (public tracks, this ray config) and mark the package source as imported. Decide whether organizers accept that (Appendix B).

## 8. Workstream D: SDK for custom algorithms (P1)

Participants who want their own algorithm (evolution strategies, imitation, SAC) should not copy about 50 lines of internals. A small facade module over racing\_event:

```python
import synapse

args = synapse.parse_args()            # the standard launcher flags, incl. --reward, --hparams
env = synapse.make_env(args)           # reward weights and rays applied; budget counting built in
# ... any algorithm ...
synapse.save(actor, args.output_dir)   # ONNX export, contract, hashes, budget record
```

**D1. make\_env.** Builds VectorizedRacingEnv from the launcher arguments, applies the UI reward config, and returns a wrapper that counts budget.

**D2. Env-level budget.** A BudgetedEnv wrapper reserves active-lane steps before each step() and raises StepLimitExceeded. The RolloutCollector should then either use the wrapper or skip its own reservation, otherwise steps are counted twice. The check remains an honor system (a participant can still import the raw env), but it can no longer be bypassed by accident, and it makes the budget independent of which algorithm is used.

**D3. save().** Wraps C2 plus the contract and manifest writers. Also writes training\_report.md and the run identity so dashboard-created runs and SDK-created runs look the same.

**D4. Metrics protocol.** Today progress needs the exact line: update N: steps a/b return=... lap=... speed=... m/s crash=... off\_track=... Add a second, structured form modeled on the existing LIVE\_TELEMETRY prefix, for example SYNAPSE\_METRIC followed by a JSON object with free-form keys. The dashboard shows known keys as the progress bar and plots the rest. Keep the legacy regex so current trainers still work.

**D5. Examples.** Move the dummy trainers out of participant\_run into examples/. Add three short templates: random search with NumPy (about 30 lines), imitation from the scripted teacher in PyTorch, and a minimal PPO loop on the base class from A1.

**D6. Trainer argument contract.** Document that --reward, --model and --hparams are optional and may be absent. The README already says this for --reward; extend it.

## 9. Workstream E: the reward-tuning loop (P1)

Reward weights are meant to change often and cheaply. Today they cannot, because each change needs a new run from scratch.

**E1. Fork with new reward.** Add --init-from RUN\_DIR. It loads the source actor weights, starts a fresh optimizer and collector, and pairs them with a new reward file. The reference trainer already has a similar --warm-start for reference artifacts; generalize it to any run built with the pluggable actor.

**E2. Split the run identity.** Today one block pins config, reward hash, rays and observation size. Separate an architecture identity (model hash, rays, observation size) from a reward identity (reward hash). Resuming requires both to match. Forking requires only the architecture identity.

**E3. Best, not latest.** Selection on public maps exists only with --fine-tune; otherwise the dashboard shows the latest checkpoint and says so. Make selection the default. The existing rule (finish count, then off-track time, then lap time, strict improvement only) and its evaluation caps (at most 100,000 diagnostic steps per invocation, not charged to the training budget) can be reused.

**E4. Per-signal reward contribution.** Log how much each of the nine signals contributed to return per update, for example progress 71%, crash -18%. That tells a participant which weight to change. I did not check whether RolloutMetrics already records it.

**E5. Runs table.** One row per output directory: model hash, reward hash, seed, steps used, final finish, crash and off-track rates, lap time on each public map. Add a Clone with one change button that pre-fills the form from a row. This operationalizes the one-change-at-a-time loop in README section 7.1.

**E6. Weight sanity warnings.** Warn, do not block: all weights zero, no negative term, crash weight smaller in magnitude than a single step of progress reward, very large lap bonus relative to progress. Link each symptom in the README table to the knob.

**E7. Both-maps evaluation.** One button that evaluates the selected run on Monaco and Spa and shows both results side by side, because the README says a change that helps one map but hurts the other is not an improvement.

**E8. Allocation visibility.** A two-seed check or a fork consumes allocations from the 12. Show the cost before launching.

## 10. Workstream F: what the budget means (P1)

Ten thousand transitions is about 40 PPO updates at 256 transitions per update. A 64 by 64 policy is unlikely to learn laps from scratch in that budget (a guess; I did not train one). In that regime, data efficiency matters more than architecture. Two facts make the situation unclear:

- train\_scripted\_imitation.py collects teacher data from RacingEnv without touching any budget.
- Nothing stops a custom trainer from doing the same.

**F1. Decide the policy.** Either imitation and teacher data are free and supported (promote the scripted controller from smoke-test helper to a documented public API, with a few teacher demonstrations available), or they are counted (D2 then covers it). State the choice in the README.

**F2. Release allocations on early failure.** train\_participant.py reserves a slot before the trainer starts. A typo costs one of 12. Release it if the trainer exits non-zero before writing any checkpoint, or reserve on first progress.

**F3. Honest wording.** The client ledger is hash-chained but unkeyed; deleting .synapse or re-cloning resets it. The docstring already says so. Say the same thing to participants, and describe it as a guard against accidents.

## 11. Workstream G: dashboard (P1)

- **Model source selector:** Reference MLP, My model file, Import ONNX. Show parameter count and model hash beside the reward weights.
- **Checker panel** (B) with the layer table and the latest result.
- **Advanced hyperparameters** (A7), collapsed by default.
- **Persist form values** in localStorage. Tuned weights currently vanish on refresh.
- **Runs table** (E5) and a progress plot fed by the metrics protocol (D4).
- **Stop button label.** It says Stop after current process boundary but sends SIGTERM at once and SIGKILL after 2 s.
- **Report endpoint.** /api/report always reads participant\_run/training\_report.md rather than the selected run.
- **Validate before probing the environment.** \_ready\_python runs before cheap input validation, so a bad ray count surfaces as a torch readiness error. Reorder.
- **Default names.** Auto-increment output, package and race directories (run-001, run-002) and fall back to the next free port if 8766 or 8767 is busy. The race link hard-codes the renderer on 127.0.0.1:8765.
- **Resource sampling.** \_sample\_resources walks all of /proc every 250 ms per tracked process, and /api/status takes a file lock every 700 ms. Sample every 1 to 2 s, or use psutil, so monitoring does not compete with training.
- **Defaults.** 2048 steps and 4 envs conflict with the README first-run advice of 256 steps and 1 or 2 envs.

## 12. Workstream H: template and documentation (P2)

- A participant\_code/ template with model.py, a short README and the allowed-layers table from B.
- State plainly that observations are pre-normalized, that obs\_size depends on the ray count, and that the exported policy is deterministic (tanh of the mean).
- Fix README section 7.1, which says to run one map; section 4.2 requires both.
- Add the missing docs/state\_schema.md and docs/submission\_runtime.md, or remove the links.
- State up front that native Windows is unsupported (see Appendix A) and that Python 3.11 is required.
- A single make first-run: setup, validate maps, 256-step smoke train, print the dashboard URL.
- A security note: model.py and trainer scripts are participant code and run locally. The evaluator never imports them, only the validated ONNX.

## Appendix A: blocking first-run bugs (P0, all small)

1. **Default output directory fails on a fresh clone.** The form defaults to participant\_run, which is committed (99 tracked files including policy.pt) and has no run\_identity.json. Clicking Start returns: existing training artifacts have no run identity; choose a new output directory. I reproduced it. Fix: untrack participant\_run/ and ui-run/ (ui-run is already in .gitignore but tracked; participant\_run is only in .dockerignore), add both to .gitignore, and default the form to an auto-incremented path.
2. **Setup does not install ONNX or websockets.** setup\_participant.py installs only requirements.lock, which has no onnx, onnxruntime or websockets. Clicking Build ONNX package then raises ModuleNotFoundError. I reproduced it. do\_POST catches only ValueError, RuntimeError, OSError and similar, so the handler thread dies and the browser sees a dropped connection. Fix: install the evaluator and live locks during setup, and catch ImportError with a readable message.
3. **A failed trainer burns an allocation** (F2).
4. **Broken README links** to docs/state\_schema.md and docs/submission\_runtime.md.

**Smaller items**

- **Platform:** participant\_ui.py imports resource and client\_budget.py imports fcntl, so neither runs on native Windows. setup\_participant.py hard-codes .venv/bin/python. Fail early with a clear message.
- **Python pin:** requires-python is >=3.11,<3.12, so a machine with only 3.12 cannot set up. Detect and print an install hint.
- **Partial state on rejection:** \_prepare\_run\_inputs creates the output directory before the allocation check, so a rejected start can leave an empty run folder.
- **Seed:** zero is rejected by the launcher (positive integers only). Say so in the form.
- **Tests:** a missing torch masks validation errors in tests/test\_participant\_ui.py, which is the same ordering issue as in section 11.

## Appendix B: decisions needed from you

Status (Dec 2026): all six remain open and require organizer input. Security decisions made in the repository are recorded in docs/security_posture.md.

1. **Layer set.** Widen the ONNX whitelist (LeakyReLU, ELU, SiLU, LayerNorm), or keep it and document it? Each addition needs a determinism and security review for the isolated worker.
2. **Critic ownership.** Platform-owned and hidden (simplest), or overridable via build\_critic.
3. **Budget stance.** Is teacher or imitation data free (F1)?
4. **Imported-model provenance.** Accept a participant claim about training maps (C5), or require packages to come from SYNAPSE-run training?
5. **Profile parity.** Should the local checker enforce exactly the organizer evaluator profile? I recommend yes, so a model that passes locally cannot fail at submission.
6. **Fork cost.** Does a fork consume one of the 12 allocations? I would say yes.

## Appendix C: suggested order and tests

**Phase 1.** Appendix A, then A1 to A5, then B with C2 (they share the exporter). Done when: a custom 128/64 actor trains, resumes, exports, passes the checker and loads in the live runner; a fresh clone follows the README with no errors.

**Phase 2.** C1, C3, C4, then D. Done when: a model exported from PyTorch outside SYNAPSE imports, replays and races; a custom NumPy trainer in about 30 lines produces a valid package.

**Phase 3.** E, F, G and H. Done when: a participant can fork a run, change one reward weight, compare both maps in the runs table, and see which signal drove the change.

**Tests to add**

- Torch-versus-ONNX parity on random observations for the reference and a custom actor.
- Rejection of each non-whitelisted module with a named message.
- Run identity rejects a changed model file; fork accepts it.
- BudgetedEnv and RolloutCollector do not double count.
- The handler returns a JSON error (not a dropped connection) when onnx is missing.
- A fresh-clone test: setup, first-run, dashboard Start with default values.
