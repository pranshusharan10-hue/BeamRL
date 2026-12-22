"""Run from the BeamRL repository root with python -m beamrl.paired."""

import os

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    import argparse
    import json
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    from beamrl.evaluation import rollout
    from beamrl.paired.bank import build
    from beamrl.paired.features import Tracker
    from beamrl.paired.protocol import FITS
    from beamrl.paired.recovery import choose, confirmation, followup, summarize
    from beamrl.paired.report import report
    from beamrl.paired.score import evaluate, freeze, load_actor, metrics, selected
    from beamrl.paired.train import fit
    from beamrl.paired.tune import tune
    from beamrl.registry import policy
    from beamrl.rl.policies import Public

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=("verify", "demo", "evaluate", "retrain"), nargs="?", default="verify"
    )
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    root = Path("docs/paired")
    models = root / "models"
    info = selected(models)
    if args.action == "verify":
        for name in info["models"]:
            load_actor(models / name)
        for file, data in [
            ("summary", report(root, info["primary"], False)),
            ("confirmation_summary", summarize(root, False)),
        ]:
            expected = json.loads((root / f"{file}.json").read_text())
            if json.dumps(expected, sort_keys=True, default=float) != json.dumps(
                data, sort_keys=True, default=float
            ):
                # Floating-point reductions may differ across BLAS versions and platforms.
                compare_values(expected, data)
        print("Verified weights, historical trials, episode summaries and paired intervals.")
        return
    if args.action == "demo":
        route, c, seed = list(followup())[20]
        print("One simulated episode", route, seed, "single model", info["demo"])
        actor = load_actor(models / info["demo"])
        p = Public.from_config(c)
        rule = json.loads((root / "recovery.json").read_text())["params"]
        for name, agent in [
            ("kalman", policy("kalman", c)),
            ("paired", Tracker(p, actor)),
            ("recovery", Tracker(p, actor, rule)),
        ]:
            rec = metrics(rollout(c, agent, seed), c.dt_s)
            print(name, {k: round(v, 4) for k, v in rec.items()})
        return
    if args.jobs < 1 or args.out is None or args.out.exists():
        ap.error("Use a new --out path and at least one worker.")
    out = args.out
    out.mkdir(parents=True)
    lock = root
    if args.action == "retrain":
        cache = out / "cache"
        raw = out / "raw"
        for split in ("train", "validation"):
            build(cache, split, args.jobs)
        with ProcessPoolExecutor(args.jobs) as pool:
            task = pool.submit(tune, cache, raw)
            list(pool.map(fit, [(cache, raw, s, h) for h in (6, 1, 0) for s in FITS]))
            task.result()
        models = out / "models"
        freeze(raw, models)
        info = selected(models)
        lock = out
        choose(models, cache, out, args.jobs)
    evaluate(models, out, args.jobs)
    report(out, info["primary"])
    confirmation(models, lock, out, args.jobs)
    v = summarize(out)
    print("Recovery minus Kalman", v["comparisons"]["kalman"])


def compare_values(expected, actual):
    import math

    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("Unexpected result keys")
        for k, v in expected.items():
            compare_values(v, actual[k])
    elif isinstance(expected, list):
        for x, y in zip(expected, actual, strict=True):
            compare_values(x, y)
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError(f"Inconsistent metric {expected} vs {actual}")
    elif expected != actual:
        raise ValueError("Inconsistent metadata")


if __name__ == "__main__":
    main()
