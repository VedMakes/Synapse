"""Train the reference actor to imitate a teacher: the scripted driver, or laps a player drove.

This is a serious baseline improvement experiment, not an event submission
contract.  Every
sample still comes from the authoritative environment.  The resulting PPO
actor artifact can be evaluated with the same deterministic evaluator.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json
import shutil
import sys
import threading
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from racing_event.config import SimulationConfig
from racing_event.driven_laps import load_lap
from racing_event.observation import TrainingContract, build_observation_schema
from racing_event.parallel_env import ParallelRacingEnv
from racing_event.participant_model import build_policy_from_model
from racing_event.ppo import FixedMLPActorCritic, PPOHyperparameters
from racing_event.track import TrackGeometry
from tools.run_scripted import follow_lap, scripted_action


ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=ROOT / "tracks/train")
    parser.add_argument("--config", type=Path, default=ROOT / "config/simulation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="participant model.py exposing build_actor(obs_size); the reference network when omitted")
    parser.add_argument("--rounds", type=int, default=5, help="the teacher drives the first round, the student the rest")
    parser.add_argument("--epochs", type=int, default=10, help="passes over all samples after each round")
    parser.add_argument("--n-envs", type=int, default=32, help="cars driving each track at once")
    parser.add_argument("--steps", type=int, default=250, help="steps each car drives in every round")
    parser.add_argument("--margin", type=float, default=0.7, help="share of the car's grip the teacher uses; higher is faster")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--laps", type=Path, nargs="*", default=[], help="saved laps to teach from, at most one a track; the scripted driver teaches the other tracks")
    return parser.parse_args(argv)


def collect_labels(
    env: Any, observations: np.ndarray, steps: int, teacher: Callable[..., np.ndarray], student=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drive on from ``observations``, recording what the teacher would do in every state.

    The teacher drives when no student is given. Letting the student drive is
    what teaches it to recover from its own mistakes. Also returns the
    observations to continue from.
    """

    (track,) = env.tracks
    seen, labels = [], []
    for _ in range(steps):
        label = teacher(track, env.config.car, env.state).astype(np.float32)
        seen.append(observations)
        labels.append(label)
        observations, _, terminated, truncated, _ = env.step(label if student is None else student.act(observations, deterministic=True))
        ended = np.flatnonzero(terminated | truncated)
        if ended.size:
            observations, _ = env.reset(indices=ended)
    return np.concatenate(seen), np.concatenate(labels), observations


def train(args: argparse.Namespace, stop: threading.Event | None = None) -> dict[str, object]:
    """Teach a new student and save it; ``stop`` ends the lessons after the current round."""

    if min(args.rounds, args.epochs, args.n_envs, args.steps, args.margin) <= 0:
        raise ValueError("rounds, epochs, n-envs, steps and margin must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = SimulationConfig.from_file(args.config)
    track_paths = sorted(path for path in args.track_dir.glob("*.json") if path.name != "manifest.json")
    if not track_paths:
        raise ValueError("no training tracks found")
    tracks = tuple(TrackGeometry.from_file(path) for path in track_paths)
    teachers = {track.track_id: partial(scripted_action, margin=args.margin) for track in tracks}
    taught_by = dict.fromkeys(teachers, "scripted driver")
    for path in args.laps:
        lap = load_lap(path, config, tracks)
        if taught_by[lap.track_id] != "scripted driver":
            raise ValueError(f"choose one lap for {lap.track_id}, not several")
        teachers[lap.track_id] = partial(follow_lap, lap=lap, margin=args.margin)
        taught_by[lap.track_id] = path.name
    observation_size = build_observation_schema(config).size
    if args.model is None:
        policy = FixedMLPActorCritic(observation_size)
    else:
        policy, _ = build_policy_from_model(args.model, observation_size)
    # Each track drives in its own process, forked after the network's code is loaded.
    envs = [ParallelRacingEnv((track,), config, None, n_envs=args.n_envs, workers=1) for track in tracks]
    current = [env.reset(seed=args.seed)[0] for env in envs]
    optimizer = torch.optim.Adam(policy.parameters(), lr=2.0e-3)
    # Settle down over the run, so the final weights are not one noisy step among many.
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, total_iters=args.rounds * args.epochs)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    history: list[dict[str, float | int]] = []
    generator = torch.Generator().manual_seed(args.seed)
    for round_number in range(1, args.rounds + 1):
        student = None if round_number == 1 else policy

        def drive(env, start, track):
            return env.each(collect_labels, {0: (start, args.steps, teachers[track.track_id], student)})[0]

        with ThreadPoolExecutor(len(envs)) as drives:
            seen, labels, current = zip(*drives.map(drive, envs, current, tracks))
        observations.extend(seen)
        actions.extend(labels)
        inputs = torch.as_tensor(np.concatenate(observations))
        target = torch.as_tensor(np.concatenate(actions))
        for epoch in range(1, args.epochs + 1):
            losses: list[np.ndarray] = []
            for indices in torch.randperm(len(inputs), generator=generator).split(1024):
                means, _ = policy(inputs[indices])
                errors = (torch.tanh(means) - target[indices]).square().mean(dim=0)
                optimizer.zero_grad(set_to_none=True)
                errors.mean().backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                losses.append(errors.detach().numpy())
            schedule.step()
            history.append({"round": round_number, "epoch": epoch, "loss": float(np.mean(losses))})
        print(f"teacher round {round_number}/{args.rounds}: error={history[-1]['loss']:.4f}", file=sys.stderr, flush=True)
        if stop is not None and stop.is_set():
            break
    for env in envs:
        env.close()
    # Later training explores around the teacher's driving only as far as the student strays from it.
    with torch.no_grad():
        policy.log_std.copy_(torch.as_tensor(0.5 * np.log(np.mean(losses, axis=0))))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.model is not None:
        shutil.copyfile(args.model, output_dir / "model_source.py")
    contract = TrainingContract.for_config(
        config,
        track_ids=(track.track_id for track in tracks),
        track_hashes=(track.content_hash for track in tracks),
    )
    hyperparameters = PPOHyperparameters(rollout_length=64)
    policy.save_artifact(output_dir / "policy.pt", output_dir / "policy.json", hyperparameters=hyperparameters)
    contract.save(output_dir / "training_contract.json")
    report = {
        "architecture": policy.artifact_metadata()["format"],
        "teachers": taught_by,
        "tracks": [track.track_id for track in tracks],
        "samples": len(inputs),
        "margin": args.margin,
        "rounds": args.rounds,
        "epochs": args.epochs,
        "seed": args.seed,
        "final_loss": history[-1]["loss"],
        "history": history,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    report = train(args)
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
