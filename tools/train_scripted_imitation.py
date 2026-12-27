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
from racing_event.env import RacingEnv
from tools.run_scripted import scripted_action


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=ROOT / "tracks/train")
    parser.add_argument("--config", type=Path, default=ROOT / "config/simulation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8, help="the teacher drives the first round, the student the rest")
    parser.add_argument("--epochs", type=int, default=10, help="passes over all samples after each round")
    parser.add_argument("--samples-per-track", type=int, default=5000, help="samples per track in each round")
    parser.add_argument("--margin", type=float, default=0.6, help="share of the car's grip the teacher uses; higher is faster")
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def collect_labels(env: RacingEnv, samples: int, margin: float, driver=None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Record what the teacher would do in every state the driver reaches.

    The teacher drives when no driver is given. Letting the student drive is
    what teaches it to recover from its own mistakes.
    """
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    observation, _ = env.reset(evaluation=True)
    for _ in range(samples):
        label = np.asarray(scripted_action(env, margin), dtype=np.float32)
        observations.append(np.asarray(observation, dtype=np.float32))
        actions.append(label)
        action = label if driver is None else driver(observation)
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset()
    return observations, actions


def train(args: argparse.Namespace) -> dict[str, object]:
    if min(args.rounds, args.epochs, args.samples_per_track, args.margin) <= 0:
        raise ValueError("rounds, epochs, samples-per-track and margin must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = SimulationConfig.from_file(args.config)
    track_paths = sorted(path for path in args.track_dir.glob("*.json") if path.name != "manifest.json")
    if not track_paths:
        raise ValueError("no training tracks found")
    tracks = tuple(TrackGeometry.from_file(path) for path in track_paths)
    envs = [RacingEnv(track, config) for track in tracks]
    for env in envs:
        env.reset(seed=args.seed)
    policy = FixedMLPActorCritic(envs[0].observation_size)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3.0e-4)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    history: list[dict[str, float | int]] = []
    generator = torch.Generator().manual_seed(args.seed)
    for round_number in range(1, args.rounds + 1):
        driver = None if round_number == 1 else lambda observation: policy.act(observation[None], deterministic=True)[0]
        for env in envs:
            seen, labels = collect_labels(env, args.samples_per_track, args.margin, driver)
            observations += seen
            actions += labels
        inputs = torch.as_tensor(np.stack(observations))
        target = torch.as_tensor(np.stack(actions))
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
        "samples": len(observations),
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
