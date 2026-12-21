import json

import numpy as np
import pytest
import torch

from beamrl.environments import BeamEnv
from beamrl.final.candidate import Candidate
from beamrl.final.external import DIRECTORY, external
from beamrl.final.rank import Ranking, examples
from beamrl.final.routes import ROUTES, cases
from beamrl.registry import ASSETS
from beamrl.research.data import Track, ingest
from beamrl.research.replay import Replay
from beamrl.research.synthetic import ROUTES as historical
from beamrl.rl.policies import Public
from beamrl.rl.settings import SPLITS


def test_frozen_routes():
    old = SPLITS.train + SPLITS.validation + SPLITS.test + historical
    assert not {r.y for r in old} & {r.y for r in ROUTES}
    assert {s for _, s in cases()} == set(range(510000, 510008))
    assert all(route.config().horizon == 400 for route in ROUTES)


@pytest.mark.parametrize("choice", range(4))
def test_choice_maps_to_primitive_costs(choice):
    env = BeamEnv(ROUTES[0].config())
    obs, _ = env.reset(seed=599)
    agent = Candidate(Public.from_config(env.config), lambda _: choice)
    a = agent(obs, 0)
    assert (0, agent.encoder.actions[1], 65, 66)[choice] == a
    assert 1 <= agent.encoder.actions[1] <= 64
    info = env.step(a)[-1]
    assert info["pilot_count"] == (0, 0, 5, 64)[choice]
    assert info["measurement_s"] == info["pilot_count"] * 0.0002


def test_ranker_paid_history_causal():
    torch.manual_seed(9)
    model = Ranking(torch.nn.Linear(69, 64))

    def sequence(last):
        power = np.ones((3, 64))
        power[0, 4] = 9
        power[1:, last] = 5
        track = Track(1, 1, np.arange(3), np.zeros((3, 2)), power)
        with pytest.raises(ValueError):
            examples([track], 1, "train")
        env = Replay([track], 1)
        obs, _ = env.reset(seed=0)
        cold = model.rank(obs, env.layout, 0)
        assert not model.anchor.any()
        obs, *_ = env.step(66)
        warm = model.rank(obs, env.layout, 1)
        assert model.anchor[4] == 1
        return np.stack((cold, warm))

    assert np.array_equal(sequence(1), sequence(40))


@pytest.mark.skipif(
    not (DIRECTORY / "source.json").exists()
    or not (DIRECTORY.parent / "deepsense" / "source.json").exists(),
    reason="optional local data",
)
def test_final_real_integrity():
    from pathlib import Path

    from beamrl.final.package import recorded

    parts, _ = ingest()
    new, _ = external()
    assert not {t.key for t in new} & {t.key for g in parts.values() for t in g}
    assert sum(len(t.rows) for t in new) == 6883
    if Path("artifacts/final/replay.json").exists():
        result, _ = recorded(json.loads(Path("docs/results.json").read_bytes())["replay"])
        assert result == json.loads((ASSETS / "report.json").read_bytes())["replay"]
