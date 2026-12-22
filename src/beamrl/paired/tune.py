"""Validation-only sweep for a competitive classical alternative."""

import itertools
import json
from pathlib import Path

from beamrl.paired.bank import Bank
from beamrl.paired.engine import roll


def tune(cache, out):
    b = Bank.load(cache, "validation")
    rows = []
    for p in itertools.product(
        [-80, -6, -2, 0, 2, 4, 6, 8, 10], [0.5, 1.0, 2.0, 5.0], [-1, 0.25, 0.5, 1.0, 2.0]
    ):
        scores = roll(b, p).mean(0).tolist()
        rows.append(dict(params=p, validation=scores))
    rule = max(rows, key=lambda r: r["validation"][0])
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "rules.json").write_text(json.dumps(dict(best=rule, grid=rows), indent=2))
    print("Tuned", rule, flush=True)
