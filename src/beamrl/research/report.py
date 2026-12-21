"""Aggregate matched episodes first. Repeated models on a route are paired replicates."""

import csv
import json

import numpy as np
from matplotlib.figure import Figure

from beamrl.research.synthetic import PILOT, ROOT, SEEDS, frozen
from beamrl.rl.benchmark import write_csv
from beamrl.rl.training import publish


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stats(xs):
    return dict(
        mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else None, n=len(xs)
    )


def summarize(rows):
    names = sorted({r["policy"] for r in rows})
    ids = sorted({r["seed"] for r in rows})
    summary = {}
    fields = (
        "mean_throughput_mbps",
        "mean_effective_se",
        "episode_return",
        "outage_rate",
        "measurement_fraction",
        "switching_fraction",
        "alignment_accuracy",
        "switches_s",
        "hold",
        "direct",
        "probe",
        "sweep",
    )
    for name in names:
        group = [r for r in rows if r["policy"] == name]
        seeds = sorted({r["training_seed"] for r in group})
        pairs = {(r["seed"], r["training_seed"]): r for r in group}
        if len(pairs) != len(group) or len(group) != len(seeds) * len(ids):
            raise ValueError("unpaired model runs")
        estimates = {
            k: [float(np.mean([pairs[i, s][k] for s in seeds])) for i in ids] for k in fields
        }
        by_seed = {
            s: float(np.mean([pairs[i, s]["mean_throughput_mbps"] for i in ids])) for s in seeds
        }
        recovery = [r["recovery_s"] for r in group if r["recovery_s"] is not None]
        summary[name] = dict(
            **{k: stats(v) for k, v in estimates.items()},
            paired_mbps=estimates["mean_throughput_mbps"],
            seed_means=by_seed,
            training_sd=stats(list(by_seed.values()))["sd"],
            recovery_s=stats(recovery) if recovery else None,
            censored=sum(r["censored"] for r in group),
            scenario_mbps={
                r["scenario"]: float(
                    np.mean(
                        [x["mean_throughput_mbps"] for x in group if x["scenario"] == r["scenario"]]
                    )
                )
                for r in group
            },
        )
    for row in summary.values():
        for control in ("kalman", "adaptive", "rules_only", "hybrid"):
            delta = np.subtract(row["paired_mbps"], summary[control]["paired_mbps"])
            row["vs_" + control] = dict(
                **stats(delta), wins=int((delta > 0).sum()), delta=delta.tolist()
            )
    return summary


def draw(fig, file, title):
    fig.suptitle(title, color="#153554", fontsize=16, fontweight="bold")
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / file, dpi=125)


def training_plot(history):
    fig = Figure(figsize=(14, 10), layout="constrained")
    axes = fig.subplots(3, 2)
    for col, arm in enumerate(("dqn", "scale")):
        for seed in SEEDS[arm]:
            name = f"{arm}-{seed}"
            items = history[name]
            episode = [r for r in items if r["event"] == "episode"]
            points = [r for r in items if r["event"] == "checkpoint"]
            train_returns = [r["episode_return"] for r in episode]
            smoothed = np.convolve(train_returns, np.ones(6) / 6, "valid")
            axes[0, col].plot([e["steps"] for e in episode[5:]], smoothed, label=f"seed {seed}")
            for ax, k in [(axes[1, col], "mean_se"), (axes[2, col], "sweep_fraction")]:
                ax.plot(
                    [r["steps"] for r in points],
                    [r["validation"][k] for r in points],
                    marker="o",
                    label=str(seed),
                )
        axes[0, col].legend()
        axes[0, col].set_title("DQN" if not col else "PPO · training reward × 0.1")
        axes[0, col].set_ylabel("Return · last six episodes")
        axes[1, col].set_ylabel("Validation bit/s/Hz")
        axes[2, col].set_ylabel("Full sweep fraction")
        axes[2, col].set_xlabel("Training steps")
        axes[2, col].set_ylim(-0.04, 1.1)
    axes[2, 1].scatter(
        [32768],
        [read(ROOT / "pilot-validation.json")["sweep_fraction"]],
        marker="X",
        s=100,
        color="black",
        label="Phase 2 PPO",
    )
    axes[2, 1].legend()
    draw(fig, "learning.png", "BeamRL   /   Synthetic training and validation")


def synthetic_plot(metrics):
    fig = Figure(figsize=(16, 13), layout="constrained")
    actions, outage, speed, efficiency, seeds, recovery = fig.subplots(3, 2).flat
    names = [
        "periodic",
        "greedy",
        "kalman",
        "bandit",
        "dqn",
        "ppo",
        "pilot_adaptive",
        "adaptive",
        "hybrid",
        "no_probing",
        "no_recovery",
        "no_motion",
        "rules_only",
    ]
    left = np.zeros(len(names))
    for key, color in zip(
        ["hold", "direct", "probe", "sweep"],
        ["#234968", "#cca553", "#068579", "#c85a51"],
        strict=True,
    ):
        counts = np.array([metrics[k][key]["mean"] for k in names])
        actions.barh(names, counts, left=left, label=key, color=color)
        left += counts
    actions.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    outage.barh(names, [100 * metrics[k]["outage_rate"]["mean"] for k in names], color="#b85842")
    outage.set_title("Outage (%)")
    for k in names[:6] + ["adaptive", "hybrid"]:
        v = metrics[k]
        speed.plot(
            [34, 72, 98, 125],
            [v["scenario_mbps"][r] for r in ("avenue", "serpentine", "barrier", "motorway")],
            marker=".",
            label=k,
        )
        efficiency.scatter(
            100 * v["measurement_fraction"]["mean"], v["mean_effective_se"]["mean"], label=k, s=70
        )
    speed.legend(fontsize=8, ncols=2)
    speed.set(xlabel="Initial km/h · other conditions vary", ylabel="Estimated Mbit/s")
    efficiency.set(
        xlabel="Measurement time (%) · log scale", xscale="log", ylabel="Effective bit/s/Hz"
    )
    efficiency.legend(fontsize=8, ncols=2)
    for k in names[4:]:
        vals = list(metrics[k]["seed_means"].values())
        seeds.scatter(vals, [k] * len(vals), alpha=0.8)
    seeds.set_xlabel("Mean Mbit/s per fitted model or fixed control")
    keys = [k for k in names if metrics[k]["recovery_s"]]
    recovery.barh(keys, [metrics[k]["recovery_s"]["mean"] * 1000 for k in keys], color="#167e76")
    recovery.set_xlabel("Post-clearance delay (ms) · observed episode means")
    draw(fig, "synthetic.png", "BeamRL   /   Held-out synthetic comparison and ablations")


def measured_plot(measured, quality):
    fig = Figure(figsize=(14, 9), layout="constrained")
    counts, dist, ratios, trajectory = fig.subplots(2, 2).flat
    counts.bar([s["scenario"] for s in quality], [s["accepted"] for s in quality], color="#197d77")
    counts.set(xlabel="DeepSense scenario", ylabel="Valid measurements")
    with (ROOT / "measured/decisions.csv").open() as file:
        rows = list(csv.DictReader(file))
    for j, (name, values) in enumerate(measured.items()):
        subset = [r for r in rows if r["policy"] == name]
        x = np.sort([float(r["retention"]) for r in subset])
        dist.step(x, np.arange(1, len(x) + 1) / len(x), label=name)
        ratios.bar(
            np.arange(2) + j * 0.18,
            [values[str(i)]["retention"] for i in (8, 9)],
            width=0.17,
            label=name,
        )
        if name == "dqn":
            first = [r for r in subset if r["track"] == subset[0]["track"]]
            for field in ("best", "beam"):
                trajectory.step(range(len(first)), [int(r[field]) for r in first], label=field)
            trajectory.set(
                xlabel=f"Sample in track {first[0]['track']}",
                ylabel="Beam index",
                title="Replay DQN and strongest recorded beam",
            )
            trajectory.legend()
    ratios.set_xticks([0.27, 1.27], ["Scenario 8", "Scenario 9"])
    ratios.set_ylabel("Mean power retention")
    ratios.legend()
    dist.set(xlabel="Selected / strongest raw power", ylabel="Empirical cumulative fraction")
    dist.legend()
    draw(
        fig, "recorded.png", "DeepSense 6G   /   Recorded measurement replay · hypothetical timing"
    )


def build():
    runs = [ROOT / f"scores-{a}-{s}.json" for a, group in SEEDS.items() for s in group]
    records = [read(p) for p in runs] + [read(ROOT / "scores-classical-0.json")]
    rows = [row for run in records for row in run["rows"]]
    metrics = summarize(rows)
    write_csv(
        ROOT / "episodes.csv", [{k: v for k, v in row.items() if k != "events"} for row in rows]
    )
    history = {
        p.parent.name: [json.loads(line) for line in p.read_text().splitlines()]
        for p in ROOT.glob("*/events.jsonl")
    }
    history["pilot-ppo"] = [
        json.loads(s) for s in (PILOT / "ppo/events.jsonl").read_text().splitlines()
    ]
    durations = {k: events[-1]["duration_s"] for k, events in history.items() if k != "pilot-ppo"}
    durations["continuation-7"] -= read(PILOT / "dqn/step-000032768/metadata.json")["duration_s"]
    measured = read(ROOT / "measured/results.json")
    quality = read(ROOT / "measured/quality.json")
    summary = dict(
        schema="beamrl.study.v1",
        source="synthetic",
        training_seconds=durations,
        selected=[r["checkpoint"] for r in records if r["checkpoint"]],
        episodes=[
            dict(route=id, seed=s, config=c.model_dump(mode="json")) for id, c, s in frozen()
        ],
        metrics=metrics,
        intervals=read(ROOT / "sensitivity.json")["rows"],
    )
    publish(ROOT / "summary.json", summary)
    training_plot(history)
    synthetic_plot(metrics)
    measured_plot(measured["metrics"], quality["quality"])
    print("Reports built", len(rows), "policy episodes")


if __name__ == "__main__":
    build()
