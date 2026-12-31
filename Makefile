PYTHON ?= .venv/bin/python

.PHONY: test render e1 e2 participant-maps participant-ui evaluate-participant evaluate-both onnx-race live-onnx-race ui-browser-check check-model play

test:
	$(PYTHON) -m unittest discover -s tests -v

render:
	mkdir -p artifacts/replay
	$(PYTHON) tools/export_replay.py --scripted --track tracks/train/monaco.json --config config/simulation.json --steps 120 --participant-id pygame-smoke --output artifacts/replay/pygame-smoke.json
	SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy $(PYTHON) tools/run_pygame.py --replay artifacts/replay/pygame-smoke.json --headless

e1:
	$(PYTHON) tools/benchmark_vector_env.py --steps 10 --n-envs 1 2 4 8 16 --output reports/e1_vectorized_benchmark.md

e2:
	$(PYTHON) tools/run_e2_baseline.py --output reports/e2_baseline_convergence.md

participant-maps:
	$(PYTHON) tools/build_training_manifest.py

# The game and the Workshop together.
play:
	$(PYTHON) tools/play.py

participant-ui:
	$(PYTHON) tools/participant_ui.py

# Optional: install requirements-ui-qa.lock and Chromium before using this.
ui-browser-check:
	$(PYTHON) tools/check_ui_browser.py

check-model:
	@test -n "$(MODEL)" || (echo "MODEL is required: make check-model MODEL=path/to/model.onnx" >&2; exit 2)
	$(PYTHON) tools/check_model.py $(MODEL)

evaluate-participant:
	$(PYTHON) tools/evaluate_participant.py --artifact-dir submission --track tracks/train/monaco.json --config config/simulation.json --repeats 2

evaluate-both:
	@test -n "$(SOURCE)" || (echo "SOURCE is required: make evaluate-both SOURCE=path/to/run-or-artifact" >&2; exit 2)
	$(PYTHON) tools/evaluate_both.py --source $(SOURCE)

# Pass CLI options with: make onnx-race ARGS='--entrant team-a submission-a ...'
onnx-race:
	$(PYTHON) tools/run_onnx_race.py $(ARGS)

# Pass CLI options with: make live-onnx-race ARGS='--entrant team-a submission-a ...'
live-onnx-race:
	$(PYTHON) tools/run_live_onnx.py $(ARGS)
