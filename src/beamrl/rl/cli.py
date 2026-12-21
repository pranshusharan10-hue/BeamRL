"""PowerShell and notebook entry points for Phase 2."""

import argparse
import json
import tomllib
from pathlib import Path

from beamrl.rl.settings import Training
from beamrl.rl.training import metadata, train


def parser():
    root = argparse.ArgumentParser(prog="beamrl-rl")
    commands = root.add_subparsers(dest="command", required=True)
    start = commands.add_parser("train")
    start.add_argument("algorithm", choices=["dqn", "ppo"])
    start.add_argument("--profile", choices=["smoke", "pilot", "research"], default="pilot")
    start.add_argument("--config", type=Path)
    start.add_argument("--seed", type=int)
    start.add_argument("--workers", type=int)
    start.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=None)
    start.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=None)
    resume = commands.add_parser("resume")
    for cmd in (start, resume):
        cmd.add_argument("--steps", type=int, required=cmd is resume)
        cmd.add_argument("--seconds", type=float)
        cmd.add_argument("--checkpoint", type=int)
        cmd.add_argument("--device", choices=["cpu", "auto", "cuda"])
    inspect = commands.add_parser("inspect")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluate.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    for cmd in (start, resume, inspect, evaluate):
        cmd.add_argument("--run", type=Path, required=True)
    bench = commands.add_parser("benchmark")
    for name in ("dqn", "ppo", "output"):
        bench.add_argument("--" + name, type=Path, required=True)
    bench.add_argument("--adaptive", choices=["dqn", "ppo"], default="ppo")
    bench.add_argument("--split", choices=["validation", "test"], default="test")
    return root


def main():
    root = parser()
    args = vars(root.parse_args())
    command = args.pop("command")
    run = args.pop("run", None)
    try:
        if command == "inspect":
            result = metadata(run)
        elif command == "train":
            config = args.pop("config")
            options = tomllib.loads(config.read_text()) if config else {}
            options.update({k: v for k, v in args.items() if v is not None})
            cfg = Training.build(**options)
            result = train(run, cfg)
        elif command == "resume":
            cfg = metadata(run)["training"]
            cfg.update({k: v for k, v in args.items() if v is not None})
            result = train(run, Training.model_validate(cfg), resume=True)
        else:
            from beamrl.rl.benchmark import benchmark, evaluate

            result = evaluate(run, **args) if command == "evaluate" else benchmark(**args)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        root.error(str(exc))


if __name__ == "__main__":
    main()
