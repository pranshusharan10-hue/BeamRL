"""CPU research runs. Distinct processes may run different arms concurrently."""

import argparse
import json
import shutil
from pathlib import Path

from beamrl.rl.settings import Training
from beamrl.rl.training import compatible, metadata, train

ROOT = Path("artifacts/study")
ARMS = {
    "dqn": ("dqn", {}),
    "slow": ("dqn", dict(dqn=dict(learning_rate=0.0002))),
    "scale": ("ppo", dict(reward_scale=0.1)),
    "short": ("ppo", dict(reward_scale=0.1, ppo=dict(gamma=0.9, ent_coef=0.03))),
    "continuation": ("dqn", {}),
}


def run(arm, seed, steps, seconds):
    algorithm, options = ARMS[arm]
    path = ROOT / f"{arm}-{seed}"
    if arm == "continuation":
        if seed != 7:
            raise ValueError("pilot continuation is seed 7 only")
        if not path.exists():
            pilot = Path("artifacts/pilot/dqn")
            checkpoint = metadata(pilot)["checkpoint"]
            shutil.copytree(pilot / checkpoint, path / checkpoint)
            for name in ("latest.json", "events.jsonl", "manifest.json"):
                shutil.copyfile(pilot / name, path / name)
    cfg = Training.build(
        algorithm, "pilot", steps=steps, seconds=seconds, seed=seed, checkpoint=16384, **options
    )
    resume = (path / "latest.json").exists()
    if resume:
        meta = metadata(path)
        compatible(meta, cfg)
        if meta["steps"] >= steps:
            print("reused", path, flush=True)
            return
    result = train(path, cfg, resume=resume)
    print(
        json.dumps(dict(run=str(path), steps=result["steps"], elapsed=result["duration_s"])),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--seconds", type=int, default=300)
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.arm, seed, args.steps, args.seconds)
