"""Run ONNX policies live on a fixed-rate Python racing simulation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_event.config import SimulationConfig
from racing_event.live_protocol import LiveStatePublisher
from racing_event.live_race import LiveRaceOptions, run_live_onnx_race
from racing_event.race import MAX_ENTRANTS, RaceEntrant, _paths_overlap
from racing_event.track import TrackGeometry


def _labels(values: list[str] | None, ids: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError("--label must use PARTICIPANT_ID=DISPLAY_LABEL")
        participant_id, label = value.split("=", 1)
        if participant_id not in ids:
            raise ValueError(f"--label names an unknown participant: {participant_id!r}")
        if participant_id in result:
            raise ValueError(f"--label must name each participant at most once: {participant_id!r}")
        result[participant_id] = label
    return result


def _finite_positive(name: str, value: float | int | None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0")


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_run_args(args: argparse.Namespace) -> tuple[RaceEntrant, ...]:
    """Validate every CLI input that can be checked before a port is bound."""
    raw_entrants = list(args.entrants or [])
    if not 1 <= len(raw_entrants) <= MAX_ENTRANTS:
        raise ValueError(f"--entrant must be given 1 to {MAX_ENTRANTS} times")
    entries: list[tuple[str, Path]] = []
    for value in raw_entrants:
        participant_id, artifact_dir = value
        if not participant_id:
            raise ValueError("participant ID must not be empty")
        entries.append((participant_id, Path(artifact_dir)))
    ids = [participant_id for participant_id, _ in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("participant IDs must be unique")
    labels = _labels(args.label, set(ids))

    if isinstance(args.port, bool) or not isinstance(args.port, int) or not 0 <= args.port <= 65535:
        raise ValueError("--port must be an integer from 0 to 65535")
    if isinstance(args.control_hz, bool) or not isinstance(args.control_hz, int) or args.control_hz <= 0:
        raise ValueError("--control-hz must be a positive integer")
    _finite_positive("--policy-budget-ms", args.policy_budget_ms)
    for name, value in (
        ("--startup-timeout", args.startup_timeout),
        ("--action-timeout", args.action_timeout),
        ("--end-grace-seconds", args.end_grace_seconds),
    ):
        if value is not None:
            _finite_positive(name, value)
    if args.max_steps is not None:
        _positive_int("--max-steps", args.max_steps)
    if args.action_hold_ticks is not None:
        _positive_int("--action-hold-ticks", args.action_hold_ticks)
    if args.isolate:
        _positive_int("--worker-memory-mb", args.worker_memory_mb)

    for name, path in (("--config", args.config), ("--track", args.track)):
        if not path.is_file():
            raise ValueError(f"{name} must be an existing regular file: {path}")
    for participant_id, artifact_dir in entries:
        if artifact_dir.is_symlink() or not artifact_dir.is_dir():
            raise ValueError(f"entrant artifact directory must be a regular directory: {artifact_dir} ({participant_id})")
    output_dir = Path(args.output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"--output-dir must be a new directory: {output_dir}")
    if any(_paths_overlap(output_dir, artifact_dir) for _, artifact_dir in entries):
        raise ValueError("--output-dir must not overlap an entrant artifact directory")

    return tuple(
        RaceEntrant(participant_id, artifact_dir, labels.get(participant_id))
        for participant_id, artifact_dir in entries
    )


def run(args: argparse.Namespace):
    entrants = validate_run_args(args)
    config = SimulationConfig.from_file(args.config)
    track = TrackGeometry.from_file(args.track)
    options = LiveRaceOptions(
        control_hz=args.control_hz,
        policy_budget_ms=args.policy_budget_ms,
        max_steps=args.max_steps,
        late_policy=args.late_policy,
        pace=not args.no_pace,
        action_hold_ticks=args.action_hold_ticks,
        startup_timeout=args.startup_timeout,
        action_timeout=args.action_timeout,
    )
    options.resolve(config)
    publisher = LiveStatePublisher(host=args.host, port=args.port)

    def announce(endpoint: str) -> None:
        print(f"Live WebSocket endpoint: {endpoint}", flush=True)
        print(f"Open the renderer with ?live={endpoint}; the browser is presentation-only.", flush=True)

    def telemetry(value: dict[str, object]) -> None:
        if args.telemetry_stdout:
            print("LIVE_TELEMETRY " + json.dumps(value, sort_keys=True, separators=(",", ":")), flush=True)

    try:
        report = run_live_onnx_race(
            entrants,
            track,
            config,
            publisher=publisher,
            options=options,
            isolate=args.isolate,
            worker_image=args.worker_image,
            worker_memory_mb=args.worker_memory_mb,
            output_dir=args.output_dir,
            on_started=announce,
            on_telemetry=telemetry,
        )
        return report
    finally:
        publisher.close(grace_seconds=args.end_grace_seconds)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entrant", dest="entrants", action="append", nargs=2, required=True,
        metavar=("PARTICIPANT_ID", "ARTIFACT_DIR"),
        help="repeat for each ONNX artifact directory (1 to 4 entrants)",
    )
    parser.add_argument("--label", action="append", help="PARTICIPANT_ID=DISPLAY_LABEL")
    parser.add_argument("--track", type=Path, required=True, help="one explicit track for this live heat")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for live-race.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--control-hz", type=int, default=30)
    parser.add_argument("--policy-budget-ms", type=float, default=20.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--action-hold-ticks", type=int, default=None)
    parser.add_argument("--late-policy", choices=("strict_scored", "trusted_live"), default="strict_scored")
    parser.add_argument("--no-pace", action="store_true", help="run as fast as possible; not a live competition clock")
    parser.add_argument("--isolate", action="store_true", help="run each model in the model-only Docker worker")
    parser.add_argument("--worker-image", default="synapse-evaluator:v1")
    parser.add_argument("--worker-memory-mb", type=int, default=512)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument("--action-timeout", type=float, default=None)
    parser.add_argument("--end-grace-seconds", type=float, default=0.25)
    parser.add_argument("--telemetry-stdout", action="store_true", help="emit one bounded LIVE_TELEMETRY JSON line per simulation tick")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        report = run(args)
    except (OSError, ValueError, RuntimeError, TypeError, ImportError) as exc:
        raise SystemExit(f"Live ONNX race failed: {exc}") from exc
    print(json.dumps(report.to_dict(), sort_keys=True, indent=2, allow_nan=False))
    print(f"wrote {args.output_dir / 'live-race.json'}")


if __name__ == "__main__":
    main()
