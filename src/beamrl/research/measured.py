"""Train and evaluate only within the recorded measurement contract."""

import csv
import json
from time import perf_counter

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import DQN

from beamrl.research.data import DT, OUT, ingest
from beamrl.research.replay import Replay, check_contract, contract
from beamrl.rl.training import provenance, publish


def train_recorded(parts, signature, steps=16384, seconds=180):
    env = Replay(parts["train"], signature["median"])
    check_env(env, skip_render_check=True)
    path = OUT / "dqn.zip"
    if not path.exists():
        start = perf_counter()
        model = DQN(
            "MlpPolicy",
            env,
            device="cpu",
            seed=41,
            learning_starts=256,
            learning_rate=0.0005,
            batch_size=64,
            buffer_size=20000,
            gamma=0.9,
            train_freq=4,
            target_update_interval=500,
            exploration_fraction=0.45,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(
            total_timesteps=steps, callback=lambda local, glob: perf_counter() - start < seconds
        )
        model.save(OUT / "stage.zip")
        publish(
            OUT / "dqn.json",
            dict(
                contract=signature,
                seed=41,
                steps=model.num_timesteps,
                target=steps,
                duration_s=perf_counter() - start,
                source=provenance(),
            ),
        )
        (OUT / "stage.zip").replace(path)
    meta = json.loads((OUT / "dqn.json").read_text())
    check_contract(meta["contract"], signature)
    if meta["target"] != steps:
        raise ValueError("incompatible recorded run budget")
    model = DQN.load(path, env=env, device="cpu")
    if model.num_timesteps != meta["steps"]:
        raise ValueError("incompatible recorded model")
    return model


class MeasuredBandit:
    """LinUCB over hold, probe and sweep. Calibration sees only returned utility."""

    def __init__(self):
        self.precision = np.repeat(np.eye(5)[None], 3, axis=0)
        self.b = np.zeros((3, 5))

    def act(self, x, learning):
        z = self.precision @ x
        scores = (z * self.b).sum(axis=1)
        if learning:
            scores += 0.08 * np.sqrt(np.maximum(0, z @ x))
        arm = int(scores.argmax())
        if learning:
            self.pending = (arm, x, z[arm])
        return (0, 65, 66)[arm]

    def update(self, reward):
        arm, x, z = self.pending
        self.precision[arm] -= np.outer(z, z) / (1 + x @ z)
        self.b[arm] += reward * x


def greedy(obs, layout):
    power, valid, age = np.split(obs[layout["measurements"]], 3)
    keep = (valid == 1) & (age <= 0.12)
    ranking = np.argsort(-np.where(keep, power - 0.25 * age, -np.inf))[: int(keep.sum())]
    if not len(ranking):
        return 66, ranking
    beam = int(round(obs[layout["active"]][0] * 63))
    if len(ranking) < 3 or obs[layout["trend"]][0] < -0.015:
        return 65, ranking
    return (int(ranking[0]) + 1 if ranking[0] != beam else 0), ranking


def measure(track, median, policy, model=None, bandit=None, period=1, learn=False):
    env = Replay([track], median)
    obs, _ = env.reset(seed=0)
    rows = []
    lost = None
    for t in range(len(track.rows)):
        start = perf_counter()
        ranking = ()
        if policy == "periodic":
            action = 66 if t % period == 0 else 0
        elif policy == "greedy":
            action, ranking = greedy(obs, env.layout)
        elif policy == "bandit":
            signal, valid = np.split(obs[env.layout["signal"]], 2)
            seen = np.split(obs[env.layout["measurements"]], 3)[1].mean()
            x = np.array([1, signal[-1], valid[-1], obs[env.layout["trend"]][0], seen])
            action = bandit.act(x, learn)
        elif policy == "dqn":
            action = int(model.predict(obs, deterministic=True)[0])
        elif policy in ("ranker", "anchor"):
            ranking = model.rank(obs, env.layout, t) if policy == "ranker" else ()
            action = 66 if t % period == 0 else (int(ranking[0]) + 1 if len(ranking) else 0)
        else:
            raise ValueError("unknown recorded policy")
        us = (perf_counter() - start) * 1e6
        obs, reward, end, _, info = env.step(action)
        if learn:
            bandit.update(reward)
            continue
        d = env.diagnostics()
        ratio = d.selected / d.maximum
        recovery = None
        if ratio < 0.5 and lost is None:
            lost = t
        if ratio >= 0.9 and lost is not None:
            recovery = (t - lost) * DT
            lost = None
        rows.append(
            dict(
                track=track.key,
                scenario=track.scenario,
                sequence=track.seq,
                row=d.row,
                t=t,
                policy=policy,
                action=action,
                beam=info["beam"],
                best=d.best,
                selected=d.selected,
                strongest=d.maximum,
                retention=ratio,
                near=ratio >= 0.9,
                top1=info["beam"] == d.best,
                **(dict(prior_top1=int(ranking[0]) == d.best) if policy == "ranker" else {}),
                prior_top3=d.best in ranking[:3] if len(ranking) >= 3 else None,
                reward=reward,
                scan=info["measurement_s"] / DT,
                switch=info["switching_s"] / DT,
                switched=info["switched"],
                latency_us=us,
                recovery_s=recovery,
                censored=end and lost is not None,
            )
        )
    return rows


def summary(rows):
    result = {
        key: float(np.mean([r[key] for r in rows]))
        for key in (
            "top1",
            "retention",
            "selected",
            "near",
            "reward",
            "scan",
            "switch",
            "latency_us",
            "switched",
        )
    }
    result.update(
        samples=len(rows),
        tracks=len({r["track"] for r in rows}),
        censored=sum(r["censored"] for r in rows),
        switches_s=result["switched"] / DT,
    )
    for field in ("recovery_s", "prior_top3"):
        vals = [r[field] for r in rows if r[field] is not None]
        result[field] = float(np.mean(vals)) if vals else None
        result[field + "_n"] = len(vals)
    means = {}
    for row in rows:
        means.setdefault(row["track"], []).append(row["retention"])
    vals = [np.mean(x) for x in means.values()]
    result["track_mean"] = float(np.mean(vals))
    result["track_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return result


def run():
    torch.set_num_threads(1)
    parts, quality = ingest()
    median = quality["training_median"]
    signature = contract(median, quality["split_id"])
    model = train_recorded(parts, signature)
    bandit = MeasuredBandit()
    for track in parts["train"]:
        measure(track, median, "bandit", bandit=bandit, learn=True)
    np.savez(OUT / "bandit.npz", precision=bandit.precision, b=bandit.b)
    scores = {}
    for period in (1, 2, 4, 8):
        validation = [
            r
            for track in parts["validation"]
            for r in measure(track, median, "periodic", period=period)
        ]
        scores[period] = summary(validation)["reward"]
    chosen = max(scores, key=scores.get)
    policies = ("periodic", "greedy", "bandit", "dqn")
    report = dict(
        source="recorded-counterfactual",
        signature=signature,
        period=chosen,
        validation=scores,
        metrics={},
    )
    with (OUT / "decisions.csv").open("w", newline="") as stream:
        writer = None
        for policy in policies:
            rows = [
                r
                for track in parts["test"]
                for r in measure(track, median, policy, model, bandit, chosen)
            ]
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            report["metrics"][policy] = {
                "all": summary(rows),
                **{str(i): summary([r for r in rows if r["scenario"] == i]) for i in (8, 9)},
            }
            print(policy, report["metrics"][policy]["all"], flush=True)
    publish(OUT / "results.json", report)


if __name__ == "__main__":
    run()
