"""Portable release consistency checks, no local research outputs required."""

import json

import numpy as np

from beamrl import registry as reg
from beamrl.final.routes import NAMES, ROUTES
from beamrl.registry.trace import COLUMNS, Trace


def verify():
    index = json.loads((reg.ASSETS / "index.json").read_bytes())
    report = json.loads(reg.checked(reg.ASSETS, "report.json", index["report"]["sha256"]))
    assert index["columns"] == COLUMNS and index["version"] == report["version"] == "1.0.0-rc.1"
    assert index["models"] == reg.metadata()
    for name in reg.MODELS:
        reg.arrays(name, ROUTES[0].config())
    assert report["simulation"]["source"] == "synthetic"
    assert report["replay"]["source"] == "recorded-counterfactual"
    assert report["provenance"] == index["provenance"]
    assert sum(report["provenance"]["counts"].values()) == 22828
    sim = report["simulation"]
    for row in sim["rows"]:
        trials = sim["trials"][row["id"]]
        assert len(trials) == 8 * len(row["training"])
        assert abs(sum(row["actions"]) - 1) < 1e-9
        for k in ("mbps", "actions", "se", "aligned", "scan", "switch", "switches", "outage"):
            assert np.allclose(np.mean([t[k] for t in trials], axis=0), row[k])
        episodes = [
            np.mean([t["mbps"] for t in trials if t["seed"] == seed])
            for seed in range(510000, 510008)
        ]
        assert np.allclose(row["episodes"], episodes)
        assert np.isclose(row["sd"], np.std(episodes, ddof=1))
    expected = {(r.id, p) for r in ROUTES for p in NAMES}
    for entry in index["traces"]:
        t = Trace.model_validate_json(reg.checked(reg.ASSETS, entry["file"], entry["sha256"]))
        expected.remove((t.scenario, t.policy))
        assert t.mode == "replay" and t.seed == entry["seed"]
        assert t.scenario == entry["scenario"] and t.policy == entry["policy"]
        assert entry["file"] == f"{t.scenario}-{t.policy}.json"
        (trial,) = [
            r
            for r in sim["trials"][t.policy]
            if r["seed"] == t.seed and r["training"] == entry["training"]
        ]
        assert len(t.frames) == 400 and t.dt == 0.02
        a = np.array(t.frames)
        assert np.all((a[:, 2:4] >= 0) & (a[:, 2:4] < 64))
        assert np.allclose(a[:, 5], 100 * a[:, 6], atol=0.00006)
        assert np.isclose(a[:, 5].mean(), trial["mbps"])
        assert np.isclose(a[:, 9].mean() / t.dt, trial["scan"])
        assert np.isclose(a[:, 10].mean() / t.dt, trial["switch"])
        assert np.isclose((a[:, 2] == a[:, 3]).mean(), trial["aligned"])
    assert not expected
    print("Verified 52 traces, 136 trial summaries, 5 numeric exports and release report.")


if __name__ == "__main__":
    verify()
