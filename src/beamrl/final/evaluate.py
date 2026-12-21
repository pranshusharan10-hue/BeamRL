"""Score fixed policies in paired episodes, retaining every synthetic decision."""

import json

import numpy as np
import torch

from beamrl.final.candidate import Candidate
from beamrl.final.routes import NAMES, cases
from beamrl.final.train import ROOT, SEEDS, load
from beamrl.research.hybrid import Hybrid
from beamrl.research.synthetic import PILOT, choose
from beamrl.rl.benchmark import measure
from beamrl.rl.policies import Adaptive, Bandit, Classical, Learned, OfflineOracle, Public, Rules
from beamrl.rl.training import load_model, publish


def models():
    for policy in ("dqn", "ppo"):
        yield policy, 7, load_model(PILOT / policy / "step-000032768")
    for seed in SEEDS:
        yield "candidate", seed, load(seed)
    for seed in (17, 27, 37):
        yield "hybrid", seed, load_model(choose("dqn", seed))


def agents(p, seed, nets):
    for name in ("kalman", "periodic", "greedy"):
        yield name, 0, Classical(name, p, seed + 500000, 6)
    yield "bandit", 0, Bandit.load(PILOT / "comparison" / "bandit.npz", p)
    yield "matched", 0, Candidate(p)
    yield "proposal", 0, Candidate(p, lambda x: 1)
    for name, s, model in nets:
        base = Learned(name, model)
        if name == "hybrid":
            yield name, s, Hybrid(base, p)
        elif name == "candidate":
            yield name, s, Candidate(p, lambda x, m=model: m.predict(x, deterministic=True)[0])
        else:
            yield name, s, base
        if name == "dqn":
            yield "adaptive", s, Adaptive(base, p, Rules(weak_db=10))
            yield "rules_only", 0, Hybrid(base, p, "rules_only")


def run():
    torch.set_num_threads(1)
    nets = list(models())
    folder = ROOT / "traces"
    folder.mkdir(exist_ok=True)
    results = []
    for route, seed in cases():
        c = route.config()
        policies = list(agents(Public.from_config(c), seed, nets))
        assert set(NAMES) - {"oracle"} == {name for name, _, _ in policies}
        for name, s, agent in policies:
            path = folder / f"{seed}-{name}-{s}.json"
            if path.exists():
                rows = json.loads(path.read_text())
            else:
                _, rows, _ = measure(agent, route.id, c, seed)
                publish(path, rows)
            if name == "kalman":
                policies.append(("oracle", 0, OfflineOracle(tuple(r["oracle_beam"] for r in rows))))
            results.append(
                dict(
                    policy=name,
                    scenario=route.id,
                    seed=seed,
                    training=s,
                    file=path.name,
                    mbps=float(np.mean([r["throughput_mbps"] for r in rows])),
                )
            )
        print(route.id, seed, flush=True)
    publish(ROOT / "episodes.json", dict(episodes=results))


if __name__ == "__main__":
    run()
