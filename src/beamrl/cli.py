"""JSON Lines CLI for validation and reproducible reference runs."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from beamrl.baselines import reference
from beamrl.config import load_scenario
from beamrl.environments import BeamEnv
from beamrl.evaluation import rollout, write_report
from beamrl.paired.serving import NAMES as PAIRED_NAMES
from beamrl.paired.serving import controller


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="beamrl")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    simulate = commands.add_parser("simulate")
    for sub in (check, simulate):
        sub.add_argument("--scenario", default="medium", help="preset name or TOML path")
        sub.add_argument("--seed", type=int, default=42)
    simulate.add_argument(
        "--policy", choices=("periodic", "hold", "random", *PAIRED_NAMES), default="periodic"
    )
    simulate.add_argument("--period", type=int, default=10)
    simulate.add_argument("--policy-seed", type=int, default=123)
    simulate.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        config = load_scenario(args.scenario)
        if args.command == "check":
            env = gym.make(BeamEnv.ID, config=config).unwrapped
            check_env(env)
            obs, _ = env.reset(seed=args.seed)
            env.step(config.radio.beams + 2)
            log(
                "gymnasium_passed",
                scenario=args.scenario,
                seed=args.seed,
                observation_size=obs.size,
                actions=int(env.action_space.n),
            )
            env.close()
        else:
            if args.policy in PAIRED_NAMES:
                policy = controller(args.policy, config)
            else:
                policy = reference(args.policy, config.radio.beams, args.policy_seed, args.period)
            rows = rollout(config, policy, args.seed)
            name = Path(args.scenario).stem
            directory = args.output or Path("artifacts") / f"{name}-{args.policy}-{args.seed}"
            run = dict(
                scenario=name,
                seed=args.seed,
                policy=args.policy,
                policy_seed=args.policy_seed,
                period=args.period,
            )
            metrics = write_report(directory, config, rows, run)
            log("simulation_complete", directory=str(directory), **run, metrics=metrics)
    except (OSError, ValueError) as error:
        print(json.dumps({"event": "error", "message": str(error)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
