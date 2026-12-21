"""Offline, privileged metrics. Every row uses the same pre-advance channel as the reward."""

import csv
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from beamrl.baselines import Policy
from beamrl.config import Scenario
from beamrl.environments import BeamEnv


def rollout(config: Scenario, policy: Policy, seed: int) -> list[dict]:
    env = BeamEnv(config)
    obs, _ = env.reset(seed=seed)
    rows = []
    while True:
        action = policy(obs, len(rows))
        obs, reward, ended, truncated, info = env.step(action)
        d = env.diagnostics()
        s = d.snapshot
        b, best = d.budget.beam, s.oracle
        angles = env.array.angles_deg
        rows.append(
            {
                "step": d.step,
                "time_s": d.step * config.dt_s,
                "x_m": float(d.pose.xy[0]),
                "y_m": float(d.pose.xy[1]),
                "speed_mps": float(d.pose.speed_mps),
                "action": int(action),
                **info,
                **asdict(d.reward),
                "reward": reward,
                "throughput_mbps": d.reward.effective_se * config.radio.bandwidth_hz / 1e6,
                "power_dbm": float(s.power_dbm[b]),
                "snr_db": float(s.snr_db[b]),
                "gain_db": s.gain_db(b),
                "oracle_beam": best,
                "oracle_snr_db": float(s.snr_db[best]),
                "aligned": b == best,
                "misalignment_deg": float(abs(angles[b] - angles[best])),
                "blockage_db": s.blockage_db,
                "shadow_db": s.shadow_db,
                "terminated": ended,
                "truncated": truncated,
            }
        )
        if ended or truncated:
            env.close()
            return rows


def recovery_events(rows: list[dict], dt_s: float) -> list[dict]:
    """Time after clearance to usable data for events with an observed outage."""
    events = []
    i = 0
    while i < len(rows):
        if not rows[i]["blockage_db"]:
            i += 1
            continue
        start = i
        while i < len(rows) and rows[i]["blockage_db"]:
            i += 1
        affected = any(row["outage"] for row in rows[start:i])
        recovered = None
        if affected:
            for j in range(i, len(rows)):
                if rows[j]["blockage_db"]:
                    break
                if not rows[j]["outage"] and rows[j]["data_fraction"] > 0:
                    recovered = (j - i) * dt_s
                    break
        events.append(
            {
                "start_s": start * dt_s,
                "end_exclusive_s": i * dt_s,
                "had_outage": affected,
                "recovery_s": recovered,
                "censored": affected and recovered is None,
            }
        )
    return events


def summarize(rows: list[dict], dt_s: float) -> dict:
    if not rows:
        raise ValueError("cannot summarize an empty episode")
    totals = {
        k: sum(row[k] for row in rows)
        for k in ("switched", "pilot_count", "measurement_s", "switching_s", "outage", "aligned")
    }
    means = {
        f"mean_{key}": float(np.mean([r[key] for r in rows]))
        for key in (
            "raw_se",
            "effective_se",
            "throughput_mbps",
            "power_dbm",
            "snr_db",
            "gain_db",
            "misalignment_deg",
            "reward",
            "data_fraction",
        )
    }
    n = len(rows)
    return {
        "steps": n,
        **means,
        "switches": totals["switched"],
        "pilots": totals["pilot_count"],
        "measurement_fraction": totals["measurement_s"] / (n * dt_s),
        "switching_fraction": totals["switching_s"] / (n * dt_s),
        "outage_rate": totals["outage"] / n,
        "alignment_accuracy": totals["aligned"] / n,
        "events": recovery_events(rows, dt_s),
    }


def write_report(directory: Path, config: Scenario, rows: list[dict], run: dict) -> dict:
    from beamrl.plots import plot_episode

    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, config.dt_s)
    report = {
        "source": "Simulated BeamRL episode",
        "version": version("beamrl"),
        "run": run,
        "config": config.model_dump(mode="json"),
        "metrics": summary,
    }
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    with (directory / "trace.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_episode(directory / "episode.png", config, rows, run, summary["events"])
    return summary
