# Security posture

Decisions for the remaining security questions, recorded 23 December 2026. Companion to the bring-your-own-architecture roadmap. Organizer policy questions are collected at the end.

| ID | Question | Decision |
| --- | --- | --- |
| A | Live WebSocket Origin/auth | Keep the read-only protocol; require a token before multi-user or hosted use |
| B | Renderer supply chain and CSP | three.js is vendored; the arena server sends a CSP; other static servers do not |
| E | Online arena | Casual results only; isolate models by default; TLS and rate limits before public use |
| C | Artifact FIFO TOCTOU | Low risk; fix next time the file is touched |
| D | Worker dir mode, unkeyed ledger, ONNX IR | Accepted with the mitigations below |

## Trust model

- **Python is authoritative.** Environment, physics, budget accounting and evaluation live in the trusted Python process; the submission is only ever a policy.
- **The organizer evaluator treats the submitted model as untrusted.** Validated ONNX runs in a model-only Docker worker: `--network=none`, `--read-only`, `--cap-drop=ALL`, `no-new-privileges`, uid `65534:65534`, bounded memory/pids/tmpfs and one read-only artifact mount (`racing_event/isolated_policy.py:31-44`). This is containment, not a claim that Docker is a perfect boundary; dedicated, patched organizer hardware is still required.
- **Participant Python runs locally by design.** `model.py`, the trainer and reward callbacks execute in the participant's own process on their own machine. The organizer evaluator never imports them; it accepts only a validated ONNX artifact.
- **The client budget ledger is an honor-system guard, not organizer proof.** It is a hash-chained but unkeyed local file; deleting `.synapse` or re-cloning resets it (`racing_event/client_budget.py:1-7`). The organizer-side budget remains authoritative.
- **The dashboard and live server bind loopback only;** the arena server does so by default (Decision E). `participant_ui.py` rejects any `--host` other than `127.0.0.1`/`localhost` (`tools/participant_ui.py:2052-2062`), checks the Host header against a loopback allowlist (`:1814-1815`), and `LiveStatePublisher` rejects non-loopback hosts (`racing_event/live_protocol.py:119-123`).

## Decision A: live WebSocket Origin and authentication

**Context.** The live publisher is loopback-bound and read-only telemetry: any inbound message closes the connection with code 1008 (`racing_event/live_protocol.py:232-244`). It performs no Origin check and accepts any client that reaches the port. The renderer can be served from an arbitrary local port, and a `file://` page sends `Origin: null`, so a strict Origin allowlist would break the documented `?live=` flow.

**Options.** (1) No change. (2) Origin allowlist: `localhost`/`127.0.0.1` on any port plus the renderer's served origin. (3) Per-run bearer token in the query string, checked by the server.

**Decision.** Keep the read-only protocol as the primary control and accept the missing Origin check for local development. Before any multi-user or hosted use, require a per-run token (option 3), optionally combined with an Origin allowlist (option 2).

**Follow-up.** Not implemented yet because a token has no delivery channel beyond the URL the user pastes, and an Origin allowlist breaks `file://` and arbitrary renderer ports. To implement: generate a token in `run_live_onnx.py`, include it in the announced endpoint, validate it in `LiveStatePublisher._handler`, and pass it through from `renderer/app.js`. Also reject non-loopback `?live=` hosts in the renderer.

## Decision B: renderer supply chain and CSP

**Context.** three.js 0.170.0 is vendored in `renderer/vendor/`, so no viewer loads code from a CDN. `renderer/style.css` still imports fonts from Google. `?live=` auto-connects `renderer/index.html` to any WebSocket URL.

**Decision.** Pages that other people open are served only by the arena server, which sends a Content-Security-Policy limiting scripts, styles and images to its own origin (`racing_event/arena.py`). `renderer/index.html` stays a local tool opened from the participant's own machine and has no policy.

**Follow-up.** Check that a `?live=` host is loopback before connecting. The renderer is presentation-only, so a blocked connection degrades to a blank view, not a safety issue.

## Decision E: online arena

**Context.** `tools/arena.py serve` is the only part of the project meant to accept connections from other computers. It listens on loopback unless `--bind` says otherwise, never executes a model, and forwards entrants' packages to the computer that runs the race.

**Decision.** Room codes are invitations, not authentication: whoever has the link can join. Results are for fun. In races that players drive, each browser reports its own car and lap time; the server only checks that they are well-formed and refuses times much faster than its own clock. In races between models, the host computer runs the simulation, so it could falsify a result, and it receives every entrant's model. Models from other players run in the same Docker worker as organizer evaluation; `--trust-models` skips it and is only for groups who know each other.

**Follow-up.** Before a public deployment, put the server behind a TLS reverse proxy with per-address connection limits, and require accounts before keeping any ranking. Results that matter must be rerun by a trusted computer.

## Decision C: `_read_bounded_file` FIFO TOCTOU

**Context.** `_validate_paths` stats an artifact file for its size (`racing_event/model_artifact.py:255`), then `_read_bounded_file` opens it by path and reads a bounded number of bytes (`:216-224`). If the path is swapped for a FIFO between the stat and the open, the read blocks indefinitely. The same class is already fixed elsewhere with `O_NONBLOCK` + `fstat` + `O_NOFOLLOW` (`tools/participant_ui.py:1880-1890`, `racing_event/isolated_policy.py:57-62`).

**Options.** (1) Accept. (2) Fix now. (3) Fix next time the file is touched.

**Decision.** Low risk: artifact paths are local directories the participant already controls, and a blocked read only hangs the local process. Fix next time the file is touched (option 3).

**Follow-up.** Copy the established pattern: `os.open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW)`, `fstat`, reject anything that is not a regular file, read `limit + 1`, then verify the size. Do not open by path after a separate stat.

## Decision D: accepted risks

### D1. Worker snapshot directory mode 0755

**Context.** `_snapshot` writes the temporary model directory under `artifacts/isolated-inputs` and chmods it `0755` (`racing_event/isolated_policy.py:70-73`) because the worker runs as uid 65534 and must read the mount; files are `0444`.

**Decision.** Accepted. The snapshot holds the participant's own submitted artifact, is temporary, and is removed after the run.

**Follow-up.** If the parent tree ever holds other participants' models, tighten to a group shared with 65534 instead of world-readable.

### D2. Client budget ledger is unkeyed

**Context.** The ledger is a SHA-256 hash chain with no secret (`racing_event/client_budget.py:61-62,111,122`).

**Decision.** Accepted as an operational guard against accidental unlimited retraining, not proof of compliance. The README already states that deleting `.synapse` or re-cloning resets it.

**Follow-up.** None locally; the organizer-side budget is the real control.

### D3. ONNX IR is exactly 10 and opset 17

**Context.** `validate_model` rejects any other IR version or opset (`racing_event/onnx_artifact.py:53-58`); exporters normalize to this profile.

**Decision.** Accepted. The narrow profile keeps the worker deterministic and auditable.

**Follow-up.** Revisit when onnxruntime raises its minimum supported opset; the import and export tools already rewrite the profile in one place.

## Organizer policy questions (require organizer input)

These cannot be settled in the repository:

- **Imported-model provenance:** accept a participant claim about training maps, or require SYNAPSE-run training (roadmap C5, Appendix B4)?
- **Budget stance:** are teacher or imitation transitions free (roadmap F1, Appendix B3)?
- **Layer set:** widen the ONNX operator whitelist (Appendix B1)?
- **Critic ownership, checker parity, fork cost** (Appendix B2, B5, B6).
