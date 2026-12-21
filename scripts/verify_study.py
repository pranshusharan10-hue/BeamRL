"""Audit frozen runs and create a restricted-data-free aggregate for downstream use."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from beamrl.environments import BeamEnv
from beamrl.research.data import OUT, ingest
from beamrl.research.measured import summary as measured_summary
from beamrl.research.replay import Replay, contract
from beamrl.research.report import read, summarize
from beamrl.research.synthetic import ROOT, SEEDS, choose, frozen
from beamrl.rl.training import load_model, metadata, publish


def verify_synthetic():
    report = read(ROOT / "summary.json")
    paths = [choose(arm, seed) for arm in SEEDS for seed in SEEDS[arm]]
    assert report["selected"] == [p.as_posix() for p in paths]
    for path in paths:
        model = load_model(path)
        obs, _ = BeamEnv().reset(seed=42)
        assert model.action_space.contains(model.predict(obs, deterministic=True)[0])
        assert int(path.parent.name.split("-")[-1]) == metadata(path)["training"]["seed"]
    rows = [row for path in ROOT.glob("scores-*.json") for row in read(path)["rows"]]
    assert len(rows) == 248
    stats = summarize(rows)
    for k, v in stats.items():
        for field in ("mean_throughput_mbps", "outage_rate", "measurement_fraction"):
            np.testing.assert_allclose(v[field]["mean"], report["metrics"][k][field]["mean"])
    for name, c, seed in frozen():
        reference = None
        for row in [r for r in rows if r["seed"] == seed]:
            path = ROOT / "traces" / f"{name}-{seed}-{row['policy']}-{row['training_seed']}.csv"
            with path.open() as stream:
                entries = list(csv.DictReader(stream))
            assert len(entries) == c.horizon
            trace = [
                (e["x_m"], e["y_m"], e["oracle_snr_db"], e["oracle_beam"], e["blockage_db"])
                for e in entries
            ]
            if reference is None:
                reference = trace
            assert trace == reference
            np.testing.assert_allclose(
                row["mean_throughput_mbps"], np.mean([float(r["throughput_mbps"]) for r in entries])
            )
            for field in ("measurement_s", "switching_s"):
                key = field.removesuffix("_s") + "_fraction"
                np.testing.assert_allclose(
                    row[key], np.mean([float(r[field]) for r in entries]) / c.dt_s
                )
    assert all(row["duration_s"] == 8 for row in report["intervals"])
    return dict(
        source="synthetic",
        episodes=8,
        training_seeds=SEEDS,
        selected=report["selected"],
        policies={
            k: {
                field: m[field]
                for field in (
                    "mean_throughput_mbps",
                    "outage_rate",
                    "measurement_fraction",
                    "switching_fraction",
                    "alignment_accuracy",
                    "training_sd",
                    "scenario_mbps",
                )
            }
            for k, m in stats.items()
        },
    )


def verify_measured():
    parts, quality = ingest()
    report = read(OUT / "results.json")
    assert report["signature"] == contract(quality["training_median"], quality["split_id"])
    assert read(OUT / "dqn.json")["contract"] == report["signature"]
    tracks = {t.key: t for t in parts["test"]}
    with (OUT / "decisions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for name, metrics in report["metrics"].items():
        entries = [r for r in rows if r["policy"] == name]
        assert len(entries) == sum(len(t.rows) for t in tracks.values()) == 10007
        assert len({(r["scenario"], r["row"]) for r in entries}) == len(entries)
        for row in entries:
            track = tracks[row["track"]]
            t = int(row["t"])
            p = track.power[t]
            assert track.rows[t] == int(row["row"])
            assert p.argmax() == int(row["best"]) and p.max() == float(row["strongest"])
            assert p[int(row["beam"])] == float(row["selected"])
            assert float(row["retention"]) == float(row["selected"]) / p.max()
            for key in ("retention", "reward", "selected", "scan", "switch", "latency_us"):
                row[key] = float(row[key])
            for key in ("near", "top1", "switched", "censored", "prior_top3"):
                row[key] = None if not row[key] else row[key] == "True"
            row["recovery_s"] = float(row["recovery_s"]) if row["recovery_s"] else None
        assert measured_summary(entries) == metrics["all"]
    env = Replay(parts["test"], quality["training_median"])
    env.reset(seed=0)
    assert env.step(66)[4]["beam"] == env.diagnostics().best
    return dict(
        source=report["source"],
        split_id=quality["split_id"],
        quality=quality["quality"],
        period=report["period"],
        policies=report["metrics"],
    )


def main():
    torch.set_num_threads(1)
    for name in ("learning", "synthetic", "recorded"):
        with Image.open(ROOT / f"{name}.png") as image:
            image.verify()
    dashboard = dict(
        schema="beamrl.aggregate.v1", simulation=verify_synthetic(), replay=verify_measured()
    )
    publish(Path("docs/results.json"), dashboard)
    print("Verified six selected models, 248 synthetic traces and 40,028 recorded decisions.")


if __name__ == "__main__":
    main()
