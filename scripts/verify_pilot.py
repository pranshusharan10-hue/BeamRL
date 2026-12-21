"""Check episode summaries against traces and regenerate charts without fitting models."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beamrl.evaluation import summarize
from beamrl.rl.benchmark import aggregate
from beamrl.rl.charts import charts
from beamrl.rl.settings import SPLITS
from beamrl.rl.training import load_model

root = Path("artifacts/pilot")
out = root / "comparison"


def main():
    runs = {name: root / name for name in ("dqn", "ppo")}
    report = json.loads((out / "report.json").read_text(encoding="utf8"))
    episodes = report["episodes"]
    assert report["metrics"] == aggregate(episodes)
    assert report["split_id"] == SPLITS.fingerprint()
    assert len(episodes) == 96
    for name, path in runs.items():
        folder = path / report["models"][name]["checkpoint"]
        assert load_model(folder).num_timesteps == report["models"][name]["steps"]
    for scenario, c, seed in SPLITS.episodes("test"):
        paired = [e for e in episodes if e["scenario"] == scenario and e["seed"] == seed]
        assert len({r["policy"] for r in paired}) == 12
        oracle = None
        for row in paired:
            file = out / "traces" / f"{scenario}-{seed}-{row['policy']}.csv"
            with file.open() as stream:
                data = list(csv.DictReader(stream))
            assert len(data) == c.horizon
            for r in data:
                for key in ("switched", "outage", "aligned"):
                    r[key] = r[key] == "True"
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
                    "pilot_count",
                    "measurement_s",
                    "switching_s",
                    "blockage_db",
                ):
                    r[key] = float(r[key])
            summary = summarize(data, c.dt_s)
            for key, value in summary.items():
                if key != "events":
                    np.testing.assert_allclose(row[key], value)
            series = [
                (r["oracle_beam"], r["oracle_snr_db"], r["x_m"], r["y_m"], r["blockage_db"])
                for r in data
            ]
            if oracle is None:
                oracle = series
            assert oracle == series
    charts(runs, out)
    for name in ("learning", "routes", "comparison"):
        with Image.open(out / f"{name}.png") as im:
            im.verify()
    print("Verified two pilot checkpoints, 96 matched traces, aggregates and three figures.")


if __name__ == "__main__":
    main()
