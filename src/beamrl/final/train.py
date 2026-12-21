"""Reproducible PPO candidate experiment. Select checkpoints only by validation return."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from beamrl.evaluation import rollout
from beamrl.final.candidate import Candidate, Proposal
from beamrl.rl.policies import Public
from beamrl.rl.settings import SPLITS, Training
from beamrl.rl.training import TrainingEnv, provenance, publish

ROOT = Path("artifacts/final")
SEEDS = (43, 53, 63)


class ChoiceEnv(gym.Wrapper):
    def __init__(self, seed):
        super().__init__(
            TrainingEnv(Training.build("ppo", "pilot", seed=seed, reward_scale=0.1, workers=1), 0)
        )
        self.observation_space = gym.spaces.Box(-1, 1, (12,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.encoder = Proposal(Public.from_config(self.env.inner.config))
        return self.encoder.encode(obs), info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("invalid high-level decision")
        obs, r, end, cut, info = self.env.step(self.encoder.actions[int(action)])
        return self.encoder.encode(obs), r, end, cut, info


def validate(model):
    samples = []
    for _, c, seed in SPLITS.episodes("validation"):
        agent = Candidate(Public.from_config(c), lambda x: model.predict(x, deterministic=True)[0])
        samples.extend(rollout(c, agent, seed))
    return dict(
        reward=float(np.mean([r["reward"] for r in samples])),
        effective_se=float(np.mean([r["effective_se"] for r in samples])),
        distribution=[
            float(np.mean([lo <= r["action"] <= hi for r in samples]))
            for lo, hi in [(0, 0), (1, 64), (65, 65), (66, 66)]
        ],
    )


def fit(seed, seconds):
    torch.set_num_threads(1)
    path = ROOT / f"candidate-{seed}"
    path.mkdir(exist_ok=True, parents=True)
    if (path / "run.json").exists():
        print("Reusing", path)
        return
    start = perf_counter()
    env = ChoiceEnv(seed)
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        gamma=0.94,
        n_steps=256,
        n_epochs=4,
        batch_size=64,
        ent_coef=0.02,
        learning_rate=0.0003,
        policy_kwargs=dict(net_arch=[32, 32]),
    )
    points = []
    for i in range(4):
        model.learn(
            8192, reset_num_timesteps=i == 0, callback=lambda *_: perf_counter() - start < seconds
        )
        model.save(path / f"{model.num_timesteps}.zip")
        row = dict(
            steps=model.num_timesteps,
            **validate(model),
            train_return=float(np.mean([e["r"] for e in model.ep_info_buffer]) * 10)
            if model.ep_info_buffer
            else None,
        )
        points.append(row)
        print(seed, row, flush=True)
        if perf_counter() - start >= seconds:
            break
    publish(
        path / "run.json",
        dict(
            seed=seed,
            elapsed_s=perf_counter() - start,
            points=points,
            selected=max(points, key=lambda r: r["reward"])["steps"],
            source=provenance(),
            split=SPLITS.fingerprint(),
            contract="candidate-v1",
        ),
    )


def load(seed):
    path = ROOT / f"candidate-{seed}"
    info = json.loads((path / "run.json").read_text())
    if info["split"] != SPLITS.fingerprint() or info["contract"] != "candidate-v1":
        raise ValueError("candidate contract mismatch")
    return PPO.load(path / f"{info['selected']}.zip", device="cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=1500, help="Combined PPO budget")
    args = parser.parse_args()
    for seed in SEEDS:
        fit(seed, args.seconds / len(SEEDS))
