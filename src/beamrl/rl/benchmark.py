"""Validation-only selection and matched synthetic episode evaluation."""

import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from beamrl.environments import BeamEnv
from beamrl.evaluation import rollout, summarize
from beamrl.rl.policies import (
    Adaptive,
    Agent,
    Bandit,
    Classical,
    Learned,
    OfflineOracle,
    Public,
    Rules,
)
from beamrl.rl.settings import SPLITS
from beamrl.rl.training import load_model, metadata, provenance, publish


def restore_policy(
    name: str, public: Public, output: Path, runs: dict[str, Path], seed: int = 123
) -> Agent:
    """Restore the frozen policy selected for a comparison, even after further training."""
    protocol = json.loads((output / "selection.json").read_text(encoding="utf8"))
    if protocol["split_id"] != SPLITS.fingerprint():
        raise ValueError("policy split mismatch")
    if name == "bandit":
        return Bandit.load(output / "bandit.npz", public)
    if name not in ("dqn", "ppo", "adaptive", "no_recovery"):
        return Classical(name, public, seed, protocol["period"])
    algo = name if name in ("dqn", "ppo") else protocol["adaptive"]
    spec = protocol["models"][algo]
    if spec["contract"]["beams"] != public.beams or spec["contract"]["layout"] != {
        k: [v.start, v.stop] for k, v in public.fields.items()
    }:
        raise ValueError("policy observation mismatch")
    path = runs[algo] / spec["checkpoint"]
    if metadata(path)["training"] != spec["training"]:
        raise ValueError("policy checkpoint mismatch")
    base = Learned(algo, load_model(path))
    if name == algo:
        return base
    rules = replace(Rules(**protocol["rules"]), recovery=name == "adaptive")
    return Adaptive(base, public, rules)


def calibrate(path: Path, episodes: int = 12):
    started = perf_counter()
    learner = Bandit(Public.from_config(SPLITS.train[0].config()), learning=True)
    for index in range(episodes):
        _, config, seed = SPLITS.training_case(index, True, False)
        learner.public = Public.from_config(config)
        learner.reset()
        env = BeamEnv(config)
        obs, _ = env.reset(seed=seed)
        for step in range(config.horizon):
            obs, reward, end, cut, _ = env.step(learner(obs, step))
            learner.update(reward)
            if end or cut:
                break
    learner.save(path)
    return dict(
        episodes=episodes,
        duration_s=perf_counter() - started,
        first_seed=SPLITS.train_base,
        alpha=learner.alpha,
    )


def select(factory, options):
    """Maximise mean validation return, with deterministic first-candidate tie breaking."""
    scores = {}
    for choice in options:
        totals = []
        for _, config, seed in SPLITS.episodes("validation"):
            agent = factory(Public.from_config(config), choice)
            rows = rollout(config, agent, seed)
            totals.append(sum(row["reward"] for row in rows))
        scores[choice] = float(np.mean(totals))
    return max(scores, key=scores.get), scores


def measure(agent: Agent, name, config, seed):
    agent.reset()
    calls = []

    def act(obs, t):
        start = perf_counter_ns()
        a = agent(obs, t)
        elapsed = (perf_counter_ns() - start) / 1000
        calls.append((agent.reason, getattr(agent, "raw", a), elapsed))
        return a

    rows = rollout(config, act, seed)
    for row, (reason, raw, latency) in zip(rows, calls, strict=True):
        row.update(
            reason=reason, raw_action=raw, latency_us=None if agent.name == "oracle" else latency
        )
    summary = summarize(rows, config.dt_s)
    events = summary.pop("events")
    recoveries = [e["recovery_s"] for e in events if e["recovery_s"] is not None]
    summary.update(
        policy=agent.name,
        scenario=name,
        seed=seed,
        mean_kmh=float(np.mean([r["speed_mps"] for r in rows]) * 3.6),
        episode_return=sum(r["reward"] for r in rows),
        cpu_us=None if agent.name == "oracle" else float(np.mean([r["latency_us"] for r in rows])),
        recovery_s=float(np.mean(recoveries)) if recoveries else None,
        recovered=len(recoveries),
        censored=sum(e["censored"] for e in events),
        switches_s=summary["switches"] / (len(rows) * config.dt_s),
        oracle_snr_gap_db=float(np.mean([r["oracle_snr_db"] - r["snr_db"] for r in rows])),
        overrides=sum(r["action"] != r["raw_action"] for r in rows),
    )
    return summary, rows, events


def aggregate(episodes: list[dict]) -> dict:
    result = {}
    for policy in dict.fromkeys(r["policy"] for r in episodes):
        records = [e for e in episodes if e["policy"] == policy]
        result[policy] = {}
        for k in records[0].keys() - {"scenario", "policy", "seed"}:
            values = [r[k] for r in records if r[k] is not None]
            result[policy][k] = dict(
                n=len(values),
                mean=float(np.mean(values)) if values else None,
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            )
    return result


def evaluate(run: Path, split: str = "validation", device: str = "cpu"):
    torch.set_num_threads(1)
    model = load_model(run, device)
    name = metadata(run)["training"]["algorithm"]
    episodes = []
    for route, c, seed in SPLITS.episodes(split):
        row, _, _ = measure(Learned(name, model), route, c, seed)
        if str(model.device) != "cpu":
            row["cpu_us"] = None
        episodes.append(row)
    result = dict(
        source="synthetic",
        split=split,
        device=str(model.device),
        checkpoint=metadata(run)["checkpoint"],
        episodes=episodes,
        metrics=aggregate(episodes),
    )
    publish(run / f"evaluation-{split}.json", result)
    return result["metrics"]


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(dqn: Path, ppo: Path, output: Path, adaptive: str = "ppo", split: str = "test"):
    torch.set_num_threads(1)
    runs = dict(dqn=dqn, ppo=ppo)
    meta = {name: metadata(run) for name, run in runs.items()}
    for name, m in meta.items():
        if m["training"]["algorithm"] != name:
            raise ValueError(f"expected {name} checkpoint")
    if meta["dqn"]["training"]["profile"] != meta["ppo"]["training"]["profile"]:
        raise ValueError("do not mix smoke, pilot and research profiles")
    profile = meta["dqn"]["training"]["profile"]
    models = {name: load_model(run) for name, run in runs.items()}
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose a new output directory to preserve previous results")
    traces = output / "traces"
    traces.mkdir(parents=True)
    bandit_path = output / "bandit.npz"
    calibration = calibrate(bandit_path)
    period, period_scores = select(lambda p, x: Classical("periodic", p, period=x), [3, 6, 10, 20])
    base = Learned(adaptive, models[adaptive])
    weak, weak_scores = select(lambda p, x: Adaptive(base, p, Rules(weak_db=x)), [3, 6, 10])
    rules = Rules(weak_db=weak)
    protocol = dict(
        source="synthetic",
        profile=profile,
        split=split,
        split_id=SPLITS.fingerprint(),
        provenance=provenance(),
        models=meta,
        adaptive=adaptive,
        periodic_validation=period_scores,
        period=period,
        rules=asdict(rules),
        adaptive_validation=weak_scores,
        calibration=calibration,
    )
    publish(output / "selection.json", protocol)
    summaries = []
    events = []
    reasons = Counter()
    for route, c, seed in SPLITS.episodes(split):
        p = Public.from_config(c)
        agents = [
            Classical(k, p, seed + 500000, period)
            for k in ("hold", "random", "periodic", "greedy", "geometry", "kalman")
        ]
        agents.append(Bandit.load(bandit_path, p))
        agents.extend(Learned(k, m) for k, m in models.items())
        agents.extend([Adaptive(base, p, replace(rules, recovery=False)), Adaptive(base, p, rules)])
        labels = ()
        for agent in agents:
            summary, rows, recoveries = measure(agent, route, c, seed)
            if agent.name == "hold":
                labels = tuple(r["oracle_beam"] for r in rows)
            if agent.name == "adaptive":
                reasons.update(r["reason"] for r in rows)
            summaries.append(summary)
            write_csv(traces / f"{route}-{seed}-{agent.name}.csv", rows)
            events.extend(
                dict(policy=agent.name, scenario=route, seed=seed, **e) for e in recoveries
            )
        oracle, rows, recoveries = measure(OfflineOracle(labels), route, c, seed)
        if not all(r["aligned"] for r in rows):
            raise ValueError("oracle replay mismatch")
        write_csv(traces / f"{route}-{seed}-oracle.csv", rows)
        summaries.append(oracle)
        events.extend(dict(policy="oracle", scenario=route, seed=seed, **e) for e in recoveries)
        print(json.dumps(dict(event="paired_episode", route=route, seed=seed)), flush=True)
    metrics = aggregate(summaries)
    write_csv(output / "episodes.csv", summaries)
    publish(
        output / "report.json",
        dict(
            **protocol,
            metrics=metrics,
            events=events,
            episodes=summaries,
            adaptive_reasons=dict(reasons),
        ),
    )
    from beamrl.rl.charts import charts

    charts(runs, output)
    return dict(output=str(output), episodes=len(summaries), period=period, weak_db=weak)
