"""Fixed 5-row sweep cadence. Compare learned inter-sweep ranking to holding."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from beamrl.final.external import external
from beamrl.final.train import ROOT
from beamrl.research.data import OUT, PARTS, ingest
from beamrl.research.measured import MeasuredBandit, measure, summary, train_recorded
from beamrl.research.replay import Replay, contract
from beamrl.rl.training import publish

PERIOD = 5


class Features:
    def encode(self, obs, layout, t):
        # At t=1 mod 5 the preceding paid sweep is now visible.
        if not t:
            self.anchor = np.zeros(64)
        elif t % PERIOD == 1:
            self.anchor = np.eye(64)[round(obs[layout["active"]][0] * 63)]
        return np.concatenate(
            (
                self.anchor,
                obs[layout["position"]],
                obs[layout["velocity"]],
                [(t - 1) % PERIOD / PERIOD],
            )
        ).astype("float32")


class Ranking(Features):
    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def rank(self, obs, layout, t):
        x = torch.from_numpy(self.encode(obs, layout, t))
        return self.net(x).argsort(descending=True).numpy()


def examples(tracks, median, partition):
    if partition not in ("train", "validation"):
        raise ValueError("evaluation tracks excluded")
    x, y = [], []
    for track in tracks:
        if track.scenario not in PARTS[partition]:
            raise ValueError("wrong split")
        env = Replay([track], median)
        obs, _ = env.reset(seed=0)
        f = Features()
        for t in range(len(track.rows)):
            x.append(f.encode(obs, env.layout, t))
            obs, *_ = env.step(0 if t % PERIOD else 66)
            y.append(env.diagnostics().best)
    return torch.from_numpy(np.stack(x)), torch.tensor(y, dtype=torch.long)


def fit(parts, signature, seconds):
    start = perf_counter()
    torch.manual_seed(73)
    net = nn.Sequential(nn.Linear(69, 96), nn.ReLU(), nn.Linear(96, 64))
    path = ROOT / "rank.json"
    weights = ROOT / "rank.pt"
    if path.exists():
        if json.loads(path.read_text())["contract"] != signature:
            raise ValueError("incompatible ranker")
    else:
        x, y = examples(parts["train"], signature["median"], "train")
        vx, vy = examples(parts["validation"], signature["median"], "validation")
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        points = []
        best = -1
        for _epoch in range(40):
            for idx in torch.randperm(len(x)).split(128):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                acc = float((net(vx).argmax(1) == vy).float().mean())
            points.append(acc)
            if acc > best:
                torch.save(net.state_dict(), weights)
                best = acc
            if perf_counter() - start > seconds:
                break
        publish(
            path,
            dict(
                seed=73,
                period=PERIOD,
                contract=signature,
                validation=points,
                selected=points.index(best) + 1,
                elapsed_s=perf_counter() - start,
            ),
        )
    net.load_state_dict(torch.load(weights, weights_only=True))
    return Ranking(net.eval())


def run(seconds):
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    parts, info = ingest()
    median = info["training_median"]
    signature = contract(median, info["split_id"])
    ranker = fit(parts, signature, seconds)
    model = train_recorded(parts, signature)
    bandit = MeasuredBandit()
    with np.load(OUT / "bandit.npz", allow_pickle=False) as data:
        bandit.precision, bandit.b = data["precision"], data["b"]
    new, quality = external()
    report = dict(quality=quality, external={}, followup={})
    for split, tracks, policies in [
        ("followup", parts["test"], ["ranker", "anchor"]),
        ("external", new, ["ranker", "anchor", "bandit", "dqn", "greedy", "periodic"]),
    ]:
        for name in policies:
            rows = [
                r
                for track in tracks
                for r in measure(
                    track,
                    median,
                    name,
                    ranker if name == "ranker" else model,
                    bandit,
                    1 if name == "periodic" else PERIOD,
                )
            ]
            with (ROOT / f"{split}-{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result = summary(rows)
            if name == "ranker":
                result["prior_top1"] = float(np.mean([r["prior_top1"] for r in rows]))
            report[split][name] = result
            print(split, name, result["top1"], result["retention"], flush=True)
    publish(ROOT / "replay.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=300)
    run(parser.parse_args().seconds)
