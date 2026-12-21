"""Compile release data from the checked historical and final runs, offline."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from beamrl.evaluation import summarize
from beamrl.final.external import external
from beamrl.final.routes import NAMES, ROUTES, cases
from beamrl.final.train import ROOT, SEEDS
from beamrl.registry import ASSETS, metadata, sha
from beamrl.registry.trace import COLUMNS, Trace, frame
from beamrl.research.acquire import REV
from beamrl.research.data import PARTS, ingest
from beamrl.research.synthetic import PILOT
from beamrl.research.synthetic import ROOT as STUDY


def read(path):
    return json.loads(path.read_bytes())


def recorded(history):
    tracks, info = ingest()
    extra, quality = external()
    report = read(ROOT / "replay.json")
    assert quality == report["quality"] and info["split_id"] == history["split_id"]
    result = {}
    fields = (
        "top1",
        "retention",
        "scan",
        "switched",
        "switch",
        "prior_top3",
        "prior_top1",
        "samples",
        "tracks",
        "prior_top3_n",
    )
    for key, group in [("external", extra), ("followup", tracks["test"])]:
        source = {t.key: t for t in group}
        entries = {}
        for name, metrics in report[key].items():
            with (ROOT / f"{key}-{name}.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == metrics["samples"] == sum(len(t.rows) for t in group)
            assert len({(r["track"], r["t"]) for r in rows}) == len(rows)
            for row in rows:
                t = source[row["track"]]
                i = int(row["t"])
                p = t.power[i]
                b = int(row["beam"])
                assert int(t.rows[i]) == int(row["row"]) and int(row["best"]) == p.argmax()
                assert p[b] / p.max() == float(row["retention"])
                assert (row["top1"] == "True") == (b == p.argmax())
            for k in (
                "top1",
                "retention",
                "scan",
                "switched",
                "switch",
                "prior_top1",
                "prior_top3",
            ):
                vals = [
                    float(r[k]) if k in ("retention", "scan", "switch") else r[k] == "True"
                    for r in rows
                    if r.get(k)
                ]
                if vals:
                    assert np.isclose(np.mean(vals), metrics[k])
            entries[name] = metrics
        if key == "followup":
            entries.update({k: v["all"] for k, v in history["policies"].items()})
        result[key] = {name: {k: m.get(k) for k in fields} for name, m in entries.items()}
    counts = {q["scenario"]: q["accepted"] for q in quality + info["quality"]}
    return dict(source="recorded-counterfactual", **result), dict(
        revision=REV,
        split=info["split_id"],
        counts=counts,
        groups=dict(**PARTS, external=[1, 2, 3]),
        interval=1 / 9.2,
        restrictions="Aggregates only. No raw samples or recorded weights.",
    )


def synthetic(save):
    records = read(ROOT / "episodes.json")["episodes"]
    trials = defaultdict(list)
    traces = []
    seeds = {r.id: s for r, s in cases() if s % 2 == 0}
    for route, seed in cases():
        c = route.config()
        same = [e for e in records if e["seed"] == seed]
        assert len(same) == 17 and {e["policy"] for e in same} == set(NAMES)
        truth = None
        for e in same:
            name = e["policy"]
            rows = read(ROOT / "traces" / e["file"])
            assert len(rows) == c.horizon == 400
            exogenous = [
                (r["x_m"], r["y_m"], r["oracle_beam"], r["blockage_db"], r["oracle_snr_db"])
                for r in rows
            ]
            if truth is None:
                truth = exogenous
            assert truth == exogenous
            active = c.radio.beams // 2
            for i, r in enumerate(rows):
                a = r["action"]
                pilots = (
                    64
                    if a == 66
                    else (min(63, active + 2) - max(0, active - 2) + 1 if a == 65 else 0)
                )
                assert i == r["step"] and r["pilot_count"] == pilots
                assert r["measurement_s"] == pilots * c.control.pilot_s
                assert r["switching_s"] == c.control.switch_s * (active != r["beam"])
                if a <= 64:
                    assert r["beam"] == (a - 1 if a else active)
                active = r["beam"]
                fraction = 1 - (r["switching_s"] + r["measurement_s"]) / c.dt_s
                expected = fraction * np.log2(1 + 10 ** (r["snr_db"] / 10))
                assert abs(expected - r["effective_se"]) < 1e-10
                assert abs(expected * c.radio.bandwidth_hz / 1e6 - r["throughput_mbps"]) < 1e-8
                assert r["aligned"] == (active == r["oracle_beam"])
            summary = summarize(rows, c.dt_s)
            assert summary["mean_throughput_mbps"] == e["mbps"]
            action = np.array([r["action"] for r in rows])
            dist = [
                np.mean(test)
                for test in [
                    action == 0,
                    (action >= 1) & (action <= 64),
                    action == 65,
                    action == 66,
                ]
            ]
            trials[name].append(
                dict(
                    seed=seed,
                    training=e["training"],
                    mbps=e["mbps"],
                    se=summary["mean_effective_se"],
                    outage=summary["outage_rate"],
                    scan=summary["measurement_fraction"],
                    switch=summary["switching_fraction"],
                    aligned=summary["alignment_accuracy"],
                    switches=summary["switches"],
                    actions=dist,
                )
            )
            if seed == seeds[route.id] and e["training"] in (0, 7, 17, 43):
                trace = Trace(
                    mode="replay",
                    scenario=route.id,
                    policy=name,
                    seed=seed,
                    dt=c.dt_s,
                    rsu=c.road.rsu_m,
                    frames=[frame(row) for row in rows],
                )
                file = f"{route.id}-{name}.json"
                digest = save(file, trace.model_dump())
                traces.append(
                    dict(
                        file=file,
                        policy=name,
                        scenario=route.id,
                        seed=seed,
                        training=e["training"],
                        sha256=digest,
                        kind="synthetic",
                        type="trace",
                    )
                )
    board = []
    for name, label in NAMES.items():
        samples = trials[name]
        train = sorted({r["training"] for r in samples})
        assert len(samples) == len(train) * 8

        def means(k, samples=samples):
            return [
                float(np.mean([r["mbps"] for r in samples if r[k] == v]))
                for v in sorted({r[k] for r in samples})
            ]

        board.append(
            dict(
                id=name,
                name=label,
                sd=float(np.std(means("seed"), ddof=1)),
                training_sd=float(np.std(means("training"), ddof=1)) if len(train) > 1 else None,
                episodes=means("seed"),
                training=train,
                **{
                    k: np.mean([r[k] for r in samples], axis=0).tolist()
                    for k in (
                        "se",
                        "mbps",
                        "outage",
                        "scan",
                        "switch",
                        "switches",
                        "aligned",
                        "actions",
                    )
                },
            )
        )
    return dict(source="synthetic", rows=board, trials=trials), traces


def history():
    curves = {}
    for root, name in [(PILOT, "dqn"), (PILOT, "ppo"), (STUDY, "scale-17"), (STUDY, "dqn-17")]:
        events = [
            json.loads(line) for line in (root / name / "events.jsonl").read_text().splitlines()
        ]
        curves[name] = [
            dict(steps=e["steps"], effective_se=e["validation"]["mean_se"])
            for e in events
            if e["event"] == "checkpoint"
        ]
    runs = []
    for seed in SEEDS:
        d = read(ROOT / f"candidate-{seed}" / "run.json")
        runs.append({k: d[k] for k in ("points", "seed", "selected", "elapsed_s")})
    controls = read(STUDY / "controls.json")
    rank = read(ROOT / "rank.json")
    return dict(
        curves=curves,
        runs=runs,
        rank={k: rank[k] for k in ("validation", "selected", "seed", "period", "elapsed_s")},
        controls={k: v["actions"] for k, v in controls.items() if k in ("pilot", "scaled")},
    )


def build(check):
    def save(file, data):
        buf = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        path = ASSETS / file
        if check:
            assert path.read_bytes() == buf, file
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(buf)
        return sha(buf)

    old = read(Path("docs/results.json"))
    replay, provenance = recorded(old["replay"])
    simulation, traces = synthetic(save)
    timing = [
        {k: r[k] for k in ("interval_ms", "policy", "mean_throughput_mbps")}
        for r in read(STUDY / "sensitivity.json")["rows"]
    ]
    ablation = {
        name: dict(
            mbps=m["mean_throughput_mbps"]["mean"], sd=m["training_sd"], routes=m["scenario_mbps"]
        )
        for name, m in old["simulation"]["policies"].items()
    }
    report = dict(
        version="1.0.0-rc.1",
        scenarios=[r.model_dump() for r in ROUTES],
        simulation=simulation,
        replay=replay,
        provenance=provenance,
        history=history(),
        ablations=dict(historical=ablation, timing=timing),
    )
    digest = save("report.json", report)
    save(
        "index.json",
        dict(
            version=report["version"],
            columns=COLUMNS,
            traces=traces,
            experiment="Phase 4 paired synthetic | Phase 3 historical | DeepSense replay",
            split="final-510000-510007",
            units=dict(
                mbps="Mbps",
                se="bit/s/Hz",
                scan="fraction",
                switch="fraction",
                retention="ratio",
                positions="m",
                snr="dB",
                dt="s",
            ),
            report=dict(
                file="report.json",
                sha256=digest,
                type="aggregate",
                kind=["synthetic", "recorded-counterfactual"],
            ),
            provenance=provenance,
            models=metadata(),
        ),
    )
    print(len(traces), digest)
    for r in simulation["rows"]:
        print(
            r["id"],
            *[round(r[k], 4) for k in ("mbps", "sd", "outage", "scan", "aligned")],
            r["training_sd"],
            r["actions"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
