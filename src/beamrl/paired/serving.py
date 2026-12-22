"""Frozen, validation-selected synthetic controllers for the release registry."""

import json
from pathlib import Path

from beamrl.paired.features import Tracker
from beamrl.paired.protocol import FITS
from beamrl.rl.policies import Public
from beamrl.rl.settings import SPLITS, contract

ROOT = Path("docs/paired")
NAMES = {
    "paired1": "Paired1 PPO",
    "paired6": "Paired6 PPO",
    "paired_recovery": "Paired1 with recovery",
    "sampled": "Sampled PPO",
    "direct": "Filtered position",
    "tuned": "Tuned classical rule",
    "tuned_recovery": "Tuned rule with recovery",
}


def metadata():
    return json.loads((ROOT / "models/selection.json").read_bytes())


def chosen_model(name, info):
    variant = "paired1" if name == "paired_recovery" else name
    if variant not in ("paired1", "paired6", "sampled"):
        return None
    # The fit is selected by validation throughput, with ordered seed tie breaking.
    return max(
        (f"{variant}_{seed}.json" for seed in FITS),
        key=lambda key: info["models"][key]["validation_mbps"],
    )


def controller(name, config):
    from beamrl.paired.score import load_actor

    if name not in NAMES or contract(config) != contract(SPLITS.train[0].config()):
        raise ValueError("Unsupported paired policy or incompatible synthetic contract")
    info = metadata()
    recovery = None
    if name.endswith("_recovery"):
        recovery = tuple(json.loads((ROOT / "recovery.json").read_bytes())["params"])
    if name == "direct":
        actor = 0
    elif name in ("tuned", "tuned_recovery"):
        actor = tuple(info["tuned"]["params"])
    else:
        filename = chosen_model(name, info)
        spec = info["models"][filename]
        actor = load_actor(ROOT / "models" / filename, expected_sha256=spec["sha256"])
    agent = Tracker(Public.from_config(config), actor, recovery)
    agent.name = name
    return agent
