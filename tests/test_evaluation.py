import csv
import json
import sys

import numpy as np
import pytest
from PIL import Image

from beamrl.baselines import reference
from beamrl.cli import main
from beamrl.config import Scenario
from beamrl.evaluation import recovery_events, rollout, summarize


def test_reject_fractional_policy_action():
    with pytest.raises(ValueError, match="invalid action"):
        rollout(Scenario(max_steps=1), lambda obs, t: 1.5, 1)


def test_recovery_censoring():
    rows = [
        dict(blockage_db=b, outage=o, data_fraction=f)
        for b, o, f in [
            (32, True, 1),
            (0, True, 1),
            (0, False, 0),
            (0, False, 1),
            (18, False, 1),
            (0, False, 1),
            (18, True, 1),
            (0, True, 1),
            (18, True, 1),
        ]
    ]
    events = recovery_events(rows, 0.02)
    assert events[0]["recovery_s"] == 0.04
    assert not events[1]["had_outage"] and events[1]["recovery_s"] is None
    assert events[2]["censored"] and events[3]["censored"]


def test_analytical_metrics_and_alignment():
    cfg = Scenario(
        max_steps=2,
        road=dict(speed_kmh=0, start_m=(0, 0), rsu_m=(50, 50 * np.sqrt(3))),
        radio=dict(elements=2, beams=2, clusters=0, shadow_std_db=0),
        control=dict(initial_beam=0),
    )
    rows = rollout(cfg, lambda obs, t: 0 if t == 0 else 2, 1)
    summary = summarize(rows, cfg.dt_s)
    assert summary["alignment_accuracy"] == 0.5
    assert summary["switches"] == 1
    assert summary["mean_misalignment_deg"] == pytest.approx(30)
    assert summary["outage_rate"] == 0.5
    assert summary["switching_fraction"] == pytest.approx(0.0125)
    assert summary["mean_throughput_mbps"] == pytest.approx(100 * summary["mean_effective_se"])
    assert rows[1]["truncated"]


@pytest.mark.parametrize("name", ["random", "hold", "periodic"])
def test_reference_policies(name):
    cfg = Scenario(max_steps=21)

    def run():
        return rollout(cfg, reference(name, 64, 22), 5)

    rows = run()
    assert rows == run()
    if name == "periodic":
        assert [r["step"] for r in rows if r["action"] == 66] == [0, 10, 20]
        summary = summarize(rows, 0.02)
        assert summary["measurement_fraction"] == pytest.approx(3 * 64 * 0.0002 / (21 * 0.02))
    if name == "hold":
        assert all(r["beam"] == 32 and r["action"] == 0 for r in rows)
    if name == "random":
        assert all(1 <= r["action"] <= 64 for r in rows)


def test_cli_and_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["beamrl", "simulate", "--scenario", "blockage", "--output", str(tmp_path)]
    )
    assert main() == 0
    log = json.loads(capsys.readouterr().out)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf8"))
    assert report["metrics"] == log["metrics"]
    assert len(report["metrics"]["events"]) == 2
    assert Scenario.model_validate(report["config"]).horizon == 400
    with (tmp_path / "trace.csv").open() as file:
        trace = list(csv.DictReader(file))
    assert len(trace) == 400 and trace[-1]["terminated"] == "True"
    with Image.open(tmp_path / "episode.png") as image:
        assert image.width > 1000
        image.verify()
