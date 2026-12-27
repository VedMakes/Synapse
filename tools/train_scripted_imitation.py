"""Train the reference actor to imitate the deterministic racing teacher.

This is a serious baseline improvement experiment, not an event submission
contract.  The teacher is the existing Python scripted controller, so every
sample still comes from the authoritative environment.  The resulting PPO
actor artifact can be evaluated with the same deterministic evaluator.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import math
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from racing_event.config import SimulationConfig
from racing_event.observation import TrainingContract
from racing_event.ppo import FixedMLPActorCritic, PPOHyperparameters
from racing_event.track import TrackGeometry
from racing_event.vector_env import VectorizedRacingEnv
from tools.run_scripted import scripted_action


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=ROOT / "tracks/train")
    parser.add_argument("--config", type=Path, default=ROOT / "config/simulation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=14, help="the teacher drives the first round, the student the rest")
    parser.add_argument("--epochs", type=int, default=10, help="passes over all samples after each round")
    parser.add_argument("--n-envs", type=int, default=32, help="cars driving each track at once")
    parser.add_argument("--steps", type=int, default=250, help="steps each car drives in every round")
    parser.add_argument("--margin", type=float, default=0.6, help="share of the car's grip the teacher uses; higher is faster")
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def collect_labels(
    env: VectorizedRacingEnv, observations: np.ndarray, steps: int, margin: float, driver=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drive on from ``observations``, recording what the teacher would do in every state.

    The teacher drives when no driver is given. Letting the student drive is
    what teaches it to recover from its own mistakes. Also returns the
    observations to continue from.
    """

    (track,) = env.tracks
    seen, labels = [], []
    for _ in range(steps):
        label = scripted_action(track, env.config.car, env.state, margin).astype(np.float32)
        seen.append(observations)
        labels.append(label)
        observations, _, terminated, truncated, _ = env.step(label if driver is None else driver(observations))
        ended = np.flatnonzero(terminated | truncated)
        if ended.size:
            observations, _ = env.reset(indices=ended)
    return np.concatenate(seen), np.concatenate(labels), observations


def train(args: argparse.Namespace) -> dict[str, object]:
    if min(args.rounds, args.epochs, args.n_envs, args.steps, args.margin) <= 0:
        raise ValueError("rounds, epochs, n-envs, steps and margin must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = SimulationConfig.from_file(args.config)
    track_paths = sorted(path for path in args.track_dir.glob("*.json") if path.name != "manifest.json")
    if not track_paths:
        raise ValueError("no training tracks found")
    tracks = tuple(TrackGeometry.from_file(path) for path in track_paths)
    envs = [VectorizedRacingEnv(track, config, n_envs=args.n_envs) for track in tracks]
    current = [env.reset(seed=args.seed)[0] for env in envs]
    policy = FixedMLPActorCritic(envs[0].observation_size)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1.0e-3)
    # Settle down over the run, so the final weights are not one noisy step among many.
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.02, total_iters=args.rounds * args.epochs)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    history: list[dict[str, float | int]] = []
    generator = torch.Generator().manual_seed(args.seed)
    for round_number in range(1, args.rounds + 1):
        driver = None if round_number == 1 else lambda observation: policy.act(observation, deterministic=True)
        for index, env in enumerate(envs):
            seen, labels, current[index] = collect_labels(env, current[index], args.steps, args.margin, driver)
            observations.append(seen)
            actions.append(labels)
        inputs = torch.as_tensor(np.concatenate(observations))
        target = torch.as_tensor(np.concatenate(actions))
        for epoch in range(1, args.epochs + 1):
            losses: list[float] = []
            for indices in torch.randperm(len(inputs), generator=generator).split(256):
                means, _ = policy(inputs[indices])
                loss = torch.nn.functional.mse_loss(torch.tanh(means), target[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            schedule.step()
            history.append({"round": round_number, "epoch": epoch, "loss": float(np.mean(losses))})

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = TrainingContract.for_config(
        config,
        track_ids=(track.track_id for track in tracks),
        track_hashes=(track.content_hash for track in tracks),
    )
    hyperparameters = PPOHyperparameters(rollout_length=64)
    policy.save_artifact(output_dir / "policy.pt", output_dir / "policy.json", hyperparameters=hyperparameters)
    contract.save(output_dir / "training_contract.json")
    report = {
        "architecture": "fixed_mlp_actor_critic",
        "teacher": "tools.run_scripted.scripted_action",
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
