"""Follow-up reliability arm. Fit safeguards on validation, then use new channel seeds."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from beamrl.paired.bank import Bank
from beamrl.paired.engine import roll
from beamrl.paired.protocol import FITS, NEW
from beamrl.paired.score import load_actor, selected

OPTIONS = list(product((0, 2, 4, 6), (-80, -3, 0, 2), (0, 16, 70)))
OPTIONS = [r for r in OPTIONS if r[1] <= r[0]]


def followup():
    for i, r in enumerate(NEW):
        for j in range(20):
            yield r.id, r.config(), 710000 + 20 * i + j


def validate(args):
    models, cache, seed = args
    b = Bank.load(cache, "validation")
    primary = selected(models)["primary"]
    actor = load_actor(Path(models) / f"{primary}_{seed}.json")
    return np.array([roll(b, actor, recovery=p).mean(0) for p in OPTIONS])


def choose(models, cache, out, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        stats = np.stack(list(pool.map(validate, [(models, cache, s) for s in FITS])))
    b = Bank.load(cache, "validation")
    base = roll(b, (2, 2, -1)).mean(0)
    means = stats.mean(0)
    # Seek a safety margin on validation outage while preserving a rate gain.
    eligible = np.flatnonzero((means[:, 1] <= base[1] - 0.25) & (means[:, 0] > base[0]))
    if len(eligible):
        best = eligible[means[eligible, 0].argmax()]
    else:
        eligible = np.flatnonzero(means[:, 0] > base[0])
        if not len(eligible):
            raise RuntimeError("No recovery configuration improved validation throughput")
        best = eligible[means[eligible, 1].argmin()]
    lock = dict(
        params=OPTIONS[best],
        mean=means[best].tolist(),
        kalman=base.tolist(),
        grid=[dict(params=p, mean=v.tolist()) for p, v in zip(OPTIONS, means, strict=True)],
    )
    (Path(out) / "recovery.json").write_text(json.dumps(lock, indent=2))
    print("Recovery validation", lock["params"], lock["mean"], lock["kalman"], flush=True)


def assess(args):
    from beamrl.evaluation import rollout
    from beamrl.paired.features import Tracker
    from beamrl.paired.score import metrics
    from beamrl.registry import policy
    from beamrl.rl.policies import Public

    models, params, case = args
    info = selected(models)
    name, c, seed = case
    p = Public.from_config(c)
    agents = [
        ("kalman", None, policy("kalman", c)),
        ("tuned", None, Tracker(p, tuple(info["tuned"]["params"]))),
        ("tuned_recovery", None, Tracker(p, tuple(info["tuned"]["params"]), params)),
    ]
    for fit in FITS:
        actor = load_actor(Path(models) / f"{info['primary']}_{fit}.json")
        agents.extend(
            [("original", fit, Tracker(p, actor)), ("recovery", fit, Tracker(p, actor, params))]
        )
    rows = []
    original = None
    for key, fit, agent in agents:
        trial = rollout(c, agent, seed)
        profile = np.array(
            [
                [
                    r["oracle_beam"],
                    r["oracle_snr_db"],
                    r["x_m"],
                    r["y_m"],
                    r["shadow_db"],
                    r["blockage_db"],
                ]
                for r in trial
            ]
        )
        if original is None:
            original = profile
        else:
            np.testing.assert_array_equal(profile, original)
        rows.append(dict(route=name, seed=seed, policy=key, fit=fit, **metrics(trial, c.dt_s)))
    return rows


def confirmation(models, lock, out, jobs):
    params = json.loads((Path(lock) / "recovery.json").read_text())["params"]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for block in pool.map(assess, [(models, params, case) for case in followup()]):
            rows.extend(block)
            if len(rows) % 260 == 0:
                print("Follow-up runs", len(rows), flush=True)
    (Path(out) / "confirmation.json").write_text(json.dumps(rows, separators=(",", ":")))


def summarize(folder, save=True):
    from beamrl.paired.report import compare
    from beamrl.paired.score import COLUMNS

    path = Path(folder)
    raw = json.loads((path / "confirmation.json").read_text())
    lookup = {(r["route"], r["seed"], r["policy"], r["fit"]): r for r in raw}
    cases = [(route, seed) for route, _, seed in followup()]
    n = len(cases) * (3 + 2 * len(FITS))
    if len(raw) != n or len(lookup) != n:
        raise ValueError("Incomplete or duplicate recovery records")
    result = dict(episodes=len(cases), policies={}, comparisons={})
    mats = {}

    def fields(a):
        return dict(zip(COLUMNS, a.tolist(), strict=True))

    for name in ("kalman", "tuned", "tuned_recovery", "original", "recovery"):
        fits = FITS if name in ("original", "recovery") else [None]
        a = np.array(
            [
                [[lookup[route, seed, name, s][k] for k in COLUMNS] for route, seed in cases]
                for s in fits
            ]
        ).reshape(len(fits), len(NEW), -1, len(COLUMNS))
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite results")
        np.testing.assert_allclose(a[..., 6:].sum(axis=-1), 100, atol=1e-9)
        mats[name] = a
        result["policies"][name] = dict(
            mean=fields(a.mean((0, 1, 2))),
            by_fit={str(s): fields(v) for s, v in zip(fits, a.mean((1, 2)), strict=True)},
            routes={r.id: fields(v) for r, v in zip(NEW, a.mean((0, 2)), strict=True)},
        )
    for key, a in mats.items():
        if key != "recovery":
            result["comparisons"][key] = compare(mats["recovery"] - a, True)
    if save:
        (path / "confirmation_summary.json").write_text(json.dumps(result, indent=2))
    return result
