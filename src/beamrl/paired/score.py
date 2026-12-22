"""Score frozen weights with the unchanged BeamRL Gymnasium rollout, never the training cache."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from beamrl.evaluation import rollout
from beamrl.paired.actor import PairedPPO
from beamrl.paired.features import WIDTH, Tracker
from beamrl.paired.protocol import FITS, T, episodes
from beamrl.registry import policy
from beamrl.rl.policies import Public

COLUMNS = (
    "mbps",
    "outage_pct",
    "scan_pct",
    "switch_pct",
    "alignment_pct",
    "reward",
    "hold_pct",
    "select_pct",
    "probe_pct",
    "sweep_pct",
)
VARIANTS = {0: "sampled", 1: "paired1", 6: "paired6"}
CONTROLS = ("kalman", "proposal", "candidate", "direct", "tuned")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_actor(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Changed weights")
    data = json.loads(raw)
    actor = PairedPPO(WIDTH, 4, 0)
    for dest, w in zip(actor.weights, data, strict=True):
        a = np.asarray(w, dtype=float)
        if a.shape != dest.shape or not np.isfinite(a).all():
            raise ValueError("Invalid actor weights")
        dest[:] = a
    return actor


def freeze(source, folder):
    """Select each checkpoint and the primary horizon using only validation throughput."""
    source, folder = Path(source), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tuning = json.loads((source / "rules.json").read_text())
    selection = {
        "tuned": tuning["best"],
        "grid_size": len(tuning["grid"]),
        "models": {},
        "validation": {},
    }
    for h, name in VARIANTS.items():
        means = []
        for seed in FITS:
            key = f"h{h}_{seed}"
            hist = json.loads((source / f"{key}.json").read_text())
            points = [r for r in hist if "validation" in r]
            best = max(points, key=lambda r: r["validation"][0])
            actor = PairedPPO.load(source / f"{key}.npz")
            filename = f"{name}_{seed}.json"
            path = folder / filename
            path.write_text(json.dumps([v.tolist() for v in actor.weights], separators=(",", ":")))
            selection["models"][filename] = dict(
                seed=seed,
                variant=name,
                sha256=digest(path),
                selected_iteration=best["iteration"],
                validation_mbps=best["validation"][0],
                curve=[(r["iteration"], r["validation"]) for r in points],
                rollout_steps=sum(r["trajectory_steps"] for r in hist),
                branch_steps=sum(r["branch_steps"] for r in hist),
            )
            means.append(best["validation"][0])
        selection["validation"][name] = float(np.mean(means))
    primary = max(("paired1", "paired6"), key=lambda n: selection["validation"][n])
    selection["primary"] = primary
    selection["demo"] = max(
        (f"{primary}_{s}.json" for s in FITS),
        key=lambda n: selection["models"][n]["validation_mbps"],
    )
    (folder / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Locked on validation:", selection["validation"], primary, selection["demo"], flush=True)


def selected(folder):
    folder = Path(folder)
    info = json.loads((folder / "selection.json").read_text())
    for filename, spec in info["models"].items():
        if (
            filename != f"{spec['variant']}_{spec['seed']}.json"
            or spec["variant"] not in VARIANTS.values()
            or spec["seed"] not in FITS
        ):
            raise ValueError("Unexpected checkpoint name")
        if digest(folder / filename) != spec["sha256"]:
            raise ValueError("Changed weights")
    if info["demo"] not in info["models"] or len(info["models"]) != len(FITS) * 3:
        raise ValueError("Incomplete or invalid selection")
    return info


def metrics(rows, dt):
    rates = np.array([r["throughput_mbps"] for r in rows])
    actions = np.array([r["action"] for r in rows])
    if len(rows) != T:
        raise ValueError("Unexpected horizon")
    vals = [
        rates.mean(),
        100 * np.mean([r["outage"] for r in rows]),
        100 * np.mean([r["measurement_s"] for r in rows]) / dt,
        100 * np.mean([r["switched"] for r in rows]),
        100 * np.mean([r["aligned"] for r in rows]),
        np.mean([r["reward"] for r in rows]),
        100 * np.mean(actions == 0),
        100 * np.mean((actions > 0) & (actions <= 64)),
        100 * np.mean(actions == 65),
        100 * np.mean(actions == 66),
    ]
    return {k: float(v) for k, v in zip(COLUMNS, vals, strict=True)}


def evaluate_case(args):
    folder, split, case = args
    route, c, seed = case
    info = selected(folder)
    p = Public.from_config(c)
    records = []
    channel = None
    for key in [*CONTROLS, *info["models"]]:
        training = None
        name = key
        if key == "direct":
            agent = Tracker(p, 0)
        elif key == "tuned":
            agent = Tracker(p, tuple(info["tuned"]["params"]))
        elif key in CONTROLS:
            agent = policy(key, c)
            if key == "candidate":
                training = 43
        else:
            spec = info["models"][key]
            name = spec["variant"]
            training = spec["seed"]
            agent = Tracker(p, load_actor(Path(folder) / key))
        rows = rollout(c, agent, seed)
        fingerprint = np.array(
            [
                [
                    r["x_m"],
                    r["y_m"],
                    r["oracle_beam"],
                    r["oracle_snr_db"],
                    r["blockage_db"],
                    r["shadow_db"],
                ]
                for r in rows
            ],
            dtype="<f8",
        )
        if channel is None:
            channel = fingerprint
        else:
            np.testing.assert_array_equal(fingerprint, channel)
        records.append(
            dict(
                split=split,
                route=route,
                seed=seed,
                policy=name,
                fit=training,
                **metrics(rows, c.dt_s),
            )
        )
    return records


def evaluate(folder, out, jobs):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    inputs = [(folder, split, case) for split in ("history", "fresh") for case in episodes(split)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = []
        for i, block in enumerate(pool.map(evaluate_case, inputs)):
            records.extend(block)
            if (i + 1) % 8 == 0:
                print("Paired episodes:", i + 1, flush=True)
    (out / "episodes.json").write_text(json.dumps(records, separators=(",", ":")))
    return records
