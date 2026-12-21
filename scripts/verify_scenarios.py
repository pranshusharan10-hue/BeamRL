"""Replay every preset and reference policy twice with independent fixed seeds."""

import json
from itertools import product
from pathlib import Path

from beamrl.baselines import reference
from beamrl.config import PRESETS, Scenario, load_scenario
from beamrl.evaluation import rollout, summarize

SEED, POLICY_SEED, PERIOD = 42, 123, 10


def simulate(config: Scenario, name: str) -> list[dict]:
    policy = reference(name, config.radio.beams, POLICY_SEED, PERIOD)
    return rollout(config, policy, SEED)


def main() -> None:
    results = []
    for path, name in product(sorted(PRESETS.glob("*.toml")), ("hold", "random", "periodic")):
        config = load_scenario(path.stem)
        rows = simulate(config, name)
        if not rows or rows != simulate(config, name):
            raise RuntimeError(f"empty or inconsistent rollout for {path.stem}/{name}")
        results.append(dict(scenario=path.stem, policy=name, **summarize(rows, config.dt_s)))
    output = Path("artifacts/matrix.json")
    output.parent.mkdir(exist_ok=True)
    report = dict(
        source="Simulated BeamRL paired runs",
        seed=SEED,
        policy_seed=POLICY_SEED,
        period=PERIOD,
        results=results,
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(dict(event="paired_runs_identical", pairs=len(results), path=str(output))))


if __name__ == "__main__":
    main()
