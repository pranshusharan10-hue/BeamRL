"""Build and verify the separate paired study's portable replay and aggregates."""

import argparse
import json
from pathlib import Path

from beamrl.evaluation import rollout
from beamrl.final.routes import cases
from beamrl.paired import serving
from beamrl.registry import checked, sha
from beamrl.registry.trace import Trace, frame

ROOT = Path("frontend/public/paired")


def read(name):
    return json.loads((serving.ROOT / name).read_bytes())


def report():
    summary = read("summary.json")
    confirmation = read("confirmation_summary.json")
    measured = read("measured.json")
    selection = serving.metadata()
    return dict(
        schema="beamrl.paired.v1",
        source="synthetic",
        controllers=[
            dict(id=name, name=label, model=serving.chosen_model(name, selection))
            for name, label in serving.NAMES.items()
        ],
        synthetic={
            key: dict(
                episodes=section["episodes"],
                policies={name: row["mean"] for name, row in section["policies"].items()},
                comparisons=section["comparisons"],
            )
            for key, section in (
                ("history", summary["history"]),
                ("fresh", summary["fresh"]),
                ("confirmation", confirmation),
            )
        },
        recorded=dict(
            source="recorded-counterfactual",
            **{
                key: dict(
                    samples=measured[key]["samples"],
                    tracks=measured[key]["tracks"],
                    policies={
                        "anchor": measured[key]["anchor"],
                        "learned": measured[key]["paired"],
                        "ten_row": measured[key]["schedules"]["10"],
                    },
                )
                for key in ("external", "followup")
            },
        ),
    )


def save(name, value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (ROOT / name).write_bytes(data)
    return sha(data)


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    index = dict(
        source="synthetic",
        split="historical-route demonstration",
        report={"sha256": save("report.json", report())},
        traces=[],
    )
    selection = serving.metadata()
    for route, seed in cases():
        if seed % 2:
            continue
        config = route.config()
        for name in serving.NAMES:
            rows = rollout(config, serving.controller(name, config), seed)
            trace = Trace(
                mode="replay",
                scenario=route.id,
                policy=name,
                seed=seed,
                dt=config.dt_s,
                rsu=config.road.rsu_m,
                frames=[frame(r) for r in rows],
            )
            filename = f"{route.id}-{name}.json"
            index["traces"].append(
                dict(
                    file=filename,
                    scenario=route.id,
                    policy=name,
                    seed=seed,
                    model=serving.chosen_model(name, selection),
                    kind="synthetic",
                    type="trace",
                    sha256=save(filename, trace.model_dump()),
                )
            )
    save("index.json", index)
    verify()


def verify():
    index = json.loads((ROOT / "index.json").read_bytes())
    assert json.loads(checked(ROOT, "report.json", index["report"]["sha256"])) == report()
    expected = {
        (route.id, name, seed) for route, seed in cases() if seed % 2 == 0 for name in serving.NAMES
    }
    selection = serving.metadata()
    for entry in index["traces"]:
        trace = Trace.model_validate_json(checked(ROOT, entry["file"], entry["sha256"]))
        assert trace.mode == "replay" and trace.dt == 0.02 and len(trace.frames) == 400
        assert entry["file"] == f"{trace.scenario}-{trace.policy}.json"
        assert (trace.scenario, trace.policy, trace.seed) == (
            entry["scenario"],
            entry["policy"],
            entry["seed"],
        )
        assert entry["model"] == serving.chosen_model(trace.policy, selection)
        expected.remove((trace.scenario, trace.policy, trace.seed))
    assert not expected
    print(f"Verified paired study aggregates and {len(index['traces'])} synthetic display traces.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    (build if args.build else verify)()
