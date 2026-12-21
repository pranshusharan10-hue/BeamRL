"""Frozen Phase 3 evaluation. No selection on any test episode."""

import argparse
from pathlib import Path

import numpy as np
import torch

from beamrl.config import Scenario
from beamrl.research.hybrid import Hybrid
from beamrl.rl.benchmark import measure, write_csv
from beamrl.rl.policies import Adaptive, Bandit, Classical, Learned, OfflineOracle, Public, Rules
from beamrl.rl.settings import SPLITS, Route, contract
from beamrl.rl.training import load_model, metadata, publish, validate

ROOT = Path("artifacts/study")
PILOT = Path("artifacts/pilot")
# New route families and environment seeds, fixed before scoring.
ROUTES = (
    Route(
        id="avenue",
        preset="low",
        x=-39,
        y=6,
        kmh=34,
        ghz=28,
        clusters=1,
        bend=0,
        gps=0.6,
        noise=1,
        probability=0,
        duration=12,
    ),
    Route(
        id="serpentine",
        preset="random",
        x=-77,
        y=-9,
        kmh=72,
        ghz=28,
        clusters=6,
        bend=-0.006,
        gps=3.5,
        noise=4,
        probability=0.008,
        duration=18,
    ),
    Route(
        id="barrier",
        preset="blockage",
        x=-109,
        y=5,
        kmh=98,
        ghz=28,
        clusters=3,
        bend=0,
        gps=1,
        noise=2,
        probability=0,
        duration=22,
    ),
    Route(
        id="motorway",
        preset="high",
        x=-139,
        y=-7,
        kmh=125,
        ghz=60,
        clusters=4,
        bend=0.002,
        gps=2,
        noise=3,
        probability=0.012,
        duration=24,
    ),
)
SEEDS = {"dqn": [17, 27, 37], "scale": [7, 17, 27]}
VARIANTS = ("hybrid", "no_recovery", "no_motion", "no_probing", "rules_only")


def frozen():
    for i, route in enumerate(ROUTES):
        for j in range(2):
            c = route.config()
            if contract(c) != contract(SPLITS.train[0].config()):
                raise ValueError("unexpected synthetic contract")
            yield route.id, c, 410000 + i * 2 + j


def choose(arm, seed):
    path = ROOT / f"{arm}-{seed}"
    if metadata(path)["steps"] != 65536:
        raise ValueError(f"unfinished run {path}")
    candidates = [metadata(p) for p in sorted(path.glob("step-*"))]
    best = max(candidates, key=lambda m: m["validation"]["mean_return"])
    return path / best["checkpoint"]


def record(agent, route, c, seed, training_seed, folder):
    result, rows, events = measure(agent, route, c, seed)
    counts = np.bincount([r["action"] for r in rows], minlength=c.radio.beams + 3)
    result.update(
        training_seed=training_seed,
        dt_s=c.dt_s,
        hold=counts[0] / len(rows),
        direct=counts[1:-2].sum() / len(rows),
        probe=counts[-2] / len(rows),
        sweep=counts[-1] / len(rows),
        events=events,
    )
    file = folder / f"{route}-{seed}-{agent.name}-{training_seed}.csv"
    write_csv(file, rows)
    return result, tuple(r["oracle_beam"] for r in rows)


def sensitivity():
    records = []
    for factor in (1, 2, 4):
        data = ROUTES[2].config().model_dump()
        data["dt_s"] /= factor
        data["road"]["segments"] = [dict(steps=400 * factor)]
        for event in data["blockage"]["events"]:
            event["start"] *= factor
            event["steps"] *= factor
        # Same physical path and obstructions. Remove sampled random shadow innovations.
        data["radio"]["shadow_std_db"] = 0
        c = Scenario.model_validate(data)
        for policy in ("periodic", "kalman", "greedy", "geometry"):
            a = Classical(policy, Public.from_config(c), period=6 * factor)
            row, _, _ = measure(a, "timing", c, 420000)
            records.append(dict(**row, interval_ms=c.dt_s * 1000, duration_s=c.dt_s * c.horizon))
    return records


def run(arm, seed):
    torch.set_num_threads(1)
    dest = ROOT / f"scores-{arm}-{seed}.json"
    if dest.exists():
        print("cached", dest)
        return
    folder = ROOT / "traces"
    folder.mkdir(exist_ok=True, parents=True)
    selected = None
    if arm != "classical":
        selected = choose(arm, seed)
        base = Learned("dqn" if arm == "dqn" else "ppo", load_model(selected))
    else:
        historical = Learned("pilot_dqn", load_model(PILOT / "dqn" / "step-000032768"))
    rows = []
    for route, c, s in frozen():
        p = Public.from_config(c)
        if arm == "classical":
            agents = [
                Classical(k, p, seed=s + 500000, period=6)
                for k in ("hold", "random", "periodic", "geometry", "kalman", "greedy")
            ]
            agents.append(Bandit.load(PILOT / "comparison" / "bandit.npz", p))
            old = Adaptive(historical, p, Rules(weak_db=10))
            old.name = "pilot_adaptive"
            agents.extend([old, Hybrid(historical, p, "rules_only")])
        elif arm == "scale":
            agents = [base]
        else:
            agents = [base, Adaptive(base, p, Rules(weak_db=10))]
            agents.extend(Hybrid(base, p, k) for k in VARIANTS if k != "rules_only")
        truth = None
        for agent in agents:
            summary, labels = record(agent, route, c, s, seed, folder)
            if truth is not None and labels != truth:
                raise ValueError("mismatched latent trajectory")
            truth = labels
            rows.append(summary)
        if arm == "classical":
            rows.append(record(OfflineOracle(truth), route, c, s, seed, folder)[0])
        print(route, s, len(rows), flush=True)
    publish(
        dest,
        dict(
            source="synthetic",
            rows=rows,
            checkpoint=None if selected is None else selected.as_posix(),
        ),
    )
    if arm == "classical":
        publish(ROOT / "sensitivity.json", dict(rows=sensitivity()))
        ppo = PILOT / "ppo" / "step-000032768"
        publish(ROOT / "pilot-validation.json", validate(load_model(ppo), False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["classical", "scale", "dqn"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.arm, args.seed)
