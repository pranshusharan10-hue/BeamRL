"""Validation selection for fixed-budget, discrete all-action PPO runs."""

import json
from pathlib import Path

import numpy as np

from beamrl.paired.actor import PairedPPO
from beamrl.paired.bank import Bank
from beamrl.paired.engine import batch, roll
from beamrl.paired.features import WIDTH
from beamrl.paired.protocol import EPISODES, T
from beamrl.paired.sampled import Critic, update

ITERS = 48


def fit(args):
    cache, out, seed, h = args
    train = Bank.load(cache, "train")
    val = Bank.load(cache, "validation")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    actor = PairedPPO(WIDTH, 4, seed, prior=[1.1, -0.7, 0.0, -1.0])
    rng = np.random.default_rng([seed, 11])
    critic = Critic(900 + seed) if h == 0 else None
    logs = []
    best = -np.inf
    for it in range(1, ITERS + 1):
        if h:
            x, legal, q, cost = batch(train, actor, rng, EPISODES, h)
            row = actor.update(
                x, legal, q, epochs=6, batch=256, lr=0.003, entropy=0.006, max_kl=0.025
            )
            states = len(x)
        else:
            row = update(actor, critic, train, rng)
            cost = 0
            states = T * EPISODES
        row.update(iteration=it, trajectory_steps=T * EPISODES, branch_steps=cost, states=states)
        if it % 6 == 0:
            mean = roll(val, actor).mean(0)
            row["validation"] = mean.tolist()
            if mean[0] > best:
                best = mean[0]
                actor.save(out / f"h{h}_{seed}.npz")
            print(seed, h, it, mean.round(3), flush=True)
        logs.append(row)
    (out / f"h{h}_{seed}.json").write_text(json.dumps(logs, indent=2))
