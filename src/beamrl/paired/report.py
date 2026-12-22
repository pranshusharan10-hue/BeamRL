"""Analyze paired episodes. A repeated fit is not an independent test location."""

import json
from pathlib import Path

import numpy as np

from beamrl.paired.protocol import FITS, episodes
from beamrl.paired.score import COLUMNS, CONTROLS, VARIANTS


def compare(diff, bootstrap):
    # [fit,route,channel,metric], aligned on the same episode and fit seed.
    n, g, k, m = diff.shape
    delta = diff.mean((0, 1, 2))
    out = dict(
        delta=dict(zip(COLUMNS, delta.tolist(), strict=True)),
        wins=int((diff[..., 0].mean(0) > 0).sum()),
        count=g * k,
    )
    if bootstrap:
        rng = np.random.default_rng(19071)
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
        z = rng.multinomial(k, np.full(k, 1 / k), size=(10000, g)) / (k * g)
        draws = np.einsum(
            "bi,bj,ijm->bm", w, z.reshape(-1, k * g), diff.reshape(n, g * k, m), optimize=True
        )
        out["ci95"] = dict(
            zip(COLUMNS, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(), strict=True)
        )
    return out


def analyze(records, primary):
    summary = {}
    for split in ("history", "fresh"):
        subset = [r for r in records if r["split"] == split]
        rows = {(r["policy"], r["fit"], r["route"], r["seed"]): r for r in subset}
        cases = [(name, seed) for name, c, seed in episodes(split)]
        routes = list(dict.fromkeys(name for name, _ in cases))
        if len(rows) != len(subset) or len(rows) != len(cases) * (
            len(CONTROLS) + len(FITS) * len(VARIANTS)
        ):
            raise ValueError("Missing or duplicated evaluation records")
        values = {}
        entries = {}
        for key in [*CONTROLS, *VARIANTS.values()]:
            fits = FITS if key in VARIANTS.values() else [43 if key == "candidate" else None]
            a = np.array(
                [
                    [[rows[key, fit, name, seed][m] for m in COLUMNS] for name, seed in cases]
                    for fit in fits
                ]
            )
            a = a.reshape(len(fits), len(routes), -1, len(COLUMNS))
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite result")
            np.testing.assert_allclose(a[..., 6:].sum(axis=-1), 100, atol=1e-9)
            values[key] = a

            def asdict(v):
                return dict(zip(COLUMNS, v.tolist(), strict=True))

            entries[key] = dict(
                mean=asdict(a.mean((0, 1, 2))),
                routes={r: asdict(v) for r, v in zip(routes, a.mean((0, 2)), strict=True)},
                by_fit={str(s): asdict(v) for s, v in zip(fits, a.mean((1, 2)), strict=True)},
            )
        summary[split] = dict(
            episodes=len(cases),
            policies=entries,
            comparisons={
                name: compare(values[primary] - a, split == "fresh")
                for name, a in values.items()
                if name != primary
            },
        )
    return summary


def reconcile(records):
    table = json.loads(Path("frontend/public/release/report.json").read_text())["simulation"]
    checks = 0
    for row in records:
        if row["split"] != "history" or row["policy"] not in ("kalman", "proposal", "candidate"):
            continue
        trials = table["trials"][row["policy"]]
        (old,) = [
            r for r in trials if r["seed"] == row["seed"] and r["training"] == (row["fit"] or 0)
        ]
        np.testing.assert_allclose(
            [
                row[k]
                for k in [
                    "mbps",
                    "outage_pct",
                    "scan_pct",
                    "alignment_pct",
                    "switch_pct",
                    "hold_pct",
                    "select_pct",
                    "probe_pct",
                    "sweep_pct",
                ]
            ],
            [
                old["mbps"],
                100 * old["outage"],
                100 * old["scan"],
                100 * old["aligned"],
                old["switches"] / 4,
                *[100 * a for a in old["actions"]],
            ],
            rtol=0,
            atol=1e-8,
        )
        checks += 1
    if checks != 24:
        raise ValueError("Historical baselines incomplete")
    return checks


def report(folder, primary, save=True):
    folder = Path(folder)
    records = json.loads((folder / "episodes.json").read_text())
    stats = analyze(records, primary)
    stats["reconciled_trials"] = reconcile(records)
    stats["primary"] = primary
    if save:
        (folder / "summary.json").write_text(json.dumps(stats, indent=2))
    for split in ("history", "fresh"):
        print(split)
        for name, record in stats[split]["policies"].items():
            print(name, np.round(list(record["mean"].values()), 4))
        for name, v in stats[split]["comparisons"].items():
            print(
                primary,
                "minus",
                name,
                round(v["delta"]["mbps"], 3),
                v.get("ci95", {}).get("mbps"),
                v["wins"],
                "/",
                v["count"],
            )
    return stats
