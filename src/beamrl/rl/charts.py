"""Rebuild figures using only recorded synthetic runs."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

PALETTE = {
    "dqn": "#1269ac",
    "ppo": "#e07b25",
    "adaptive": "#008573",
    "no_recovery": "#9b61a2",
    "kalman": "#283959",
    "periodic": "#756531",
    "oracle": "#9c382c",
}


def finish(fig, path, title):
    fig.suptitle(title, color="#152e4a", fontsize=16, fontweight="bold")
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.17)
    fig.savefig(path, dpi=130)


def charts(runs: dict[str, Path], output: Path):
    report = json.loads((output / "report.json").read_text(encoding="utf8"))
    title = f"BeamRL    /    Synthetic {report['profile']}    ·    {report['split']}"
    metrics = report["metrics"]
    rows = report["episodes"]
    fig = Figure(figsize=(13, 10), layout="constrained")
    axes = fig.subplots(3, 2)
    for col, (name, run) in enumerate(runs.items()):
        limit = report["models"][name]["steps"]
        records = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
        episodes = [r for r in records if r["event"] == "episode" and r["steps"] <= limit]
        checks = [r for r in records if r["event"] == "checkpoint" and r["steps"] <= limit]
        for ax, items, field, label in (
            (axes[0, col], episodes, "episode_return", "Training return"),
            (axes[1, col], episodes, "length", "Episode length (steps)"),
            (axes[2, col], checks, "mean_se", "Validation efficiency (bit/s/Hz)"),
        ):
            ax.set_ylabel(label)
            if items:
                ax.plot(
                    [e["steps"] for e in items],
                    [e.get("validation", e)[field] for e in items],
                    color=PALETTE[name],
                    marker=".",
                    lw=1.4,
                )
            else:
                ax.text(0.5, 0.5, "No completed episodes", ha="center")
        axes[0, col].set_title(name.upper())
        axes[2, col].set_xlabel("Environment steps")
    finish(fig, output / "learning.png", title + "    /    Training history")
    fig = Figure(figsize=(15, 12), layout="constrained")
    names = list(metrics)
    for ax, (field, label, scale) in zip(
        fig.subplots(2, 3).flat,
        [
            ("mean_throughput_mbps", "Estimated Mbit/s", 1),
            ("outage_rate", "Outage (%)", 100),
            ("alignment_accuracy", "Exact alignment (%)", 100),
            ("measurement_fraction", "Measurement time (%)", 100),
            ("switches_s", "Switches per second", 1),
            ("recovery_s", "Recovery (ms, observed only)", 1000),
        ],
        strict=True,
    ):
        for i, name in enumerate(names):
            info = metrics[name][field]
            if info["n"]:
                mean = info["mean"] * scale
                ax.barh(
                    i,
                    mean,
                    color=PALETTE.get(name, "#728499"),
                    xerr=(info["sd"] or 0) * scale,
                    error_kw={"alpha": 0.5, "capsize": 2},
                )
                if field == "recovery_s":
                    ax.text(
                        mean + (info["sd"] or 0) * scale,
                        i,
                        f"  {mean:.1f} (n={info['n']})",
                        va="center",
                        fontsize=8,
                    )
            else:
                ax.text(0, i, "unobserved", va="center", fontsize=8)
        ax.set_yticks(range(len(names)), names)
        if field == "recovery_s":
            ax.margins(x=0.3)
        ax.invert_yaxis()
        ax.set_title(label)
    finish(fig, output / "comparison.png", title + "    /    Episode means ± one sample SD")
    fig = Figure(figsize=(15, 10), layout="constrained")
    speed, overhead, outage, beams = fig.subplots(2, 2).flat
    routes = list(dict.fromkeys(e["scenario"] for e in rows))
    selected = list(PALETTE)
    example = next((r for r in rows if r["scenario"] == "blocked"), rows[0])
    for j, name in enumerate(selected):
        subset = [e for e in rows if e["policy"] == name]
        color = PALETTE[name]

        def route_means(k, subset=subset):
            return np.array([np.mean([e[k] for e in subset if e["scenario"] == r]) for r in routes])

        x = route_means("mean_kmh")
        order = x.argsort()
        speed.plot(
            x[order],
            route_means("mean_throughput_mbps")[order],
            marker="o",
            color=color,
            label=name,
        )
        overhead.scatter(
            [e["measurement_fraction"] * 100 for e in subset],
            [e["mean_effective_se"] for e in subset],
            color=color,
            alpha=0.75,
        )
        outage.bar(
            np.arange(len(routes)) + (j - 3) * 0.11,
            route_means("outage_rate") * 100,
            width=0.105,
            color=color,
        )
        if name in ("adaptive", "oracle", report["adaptive"]):
            trace = output / "traces" / f"{example['scenario']}-{example['seed']}-{name}.csv"
            with trace.open() as file:
                data = list(csv.DictReader(file))
            times = [float(e["time_s"]) for e in data]
            beams.step(
                times,
                [int(e["beam"]) for e in data],
                where="post",
                lw=1.3,
                color=color,
                label=name,
                alpha=0.85,
            )
            if name == "oracle":
                beams.fill_between(
                    times,
                    0,
                    report["models"]["dqn"]["contract"]["beams"],
                    where=[float(e["blockage_db"]) > 0 for e in data],
                    alpha=0.08,
                    color="red",
                    step="post",
                )
    speed.set(xlabel="Mean speed by route (km/h)", ylabel="Estimated throughput (Mbit/s)")
    speed.legend(ncols=2, fontsize=8)
    overhead.set(xlabel="Measurement time (%)", ylabel="Effective efficiency (bit/s/Hz)")
    outage.set_xticks(range(len(routes)), routes)
    outage.set_ylabel("Outage (%)")
    beams.set(
        xlabel=f"{example['scenario']} · seed {example['seed']} · time (s)", ylabel="Beam index"
    )
    beams.legend()
    finish(fig, output / "routes.png", title + "    /    Route variation and decisions")
