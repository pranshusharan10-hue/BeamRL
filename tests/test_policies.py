from dataclasses import asdict, replace

import numpy as np
import pytest

from beamrl.config import Scenario
from beamrl.environments import BeamEnv
from beamrl.rl.benchmark import aggregate, measure
from beamrl.rl.policies import (
    Adaptive,
    Bandit,
    Classical,
    MotionFilter,
    OfflineOracle,
    Public,
    Rules,
    direction,
    greedy,
)
from beamrl.rl.settings import SPLITS, Splits, contract


@pytest.mark.parametrize("name", ["hold", "random", "periodic", "geometry", "kalman", "greedy"])
def test_tracker_reset_and_costs(name):
    c = Scenario(max_steps=12, radio=dict(beams=11, elements=8))
    agent = Classical(name, Public.from_config(c))
    row, steps, _ = measure(agent, "fixture", c, 33)
    repeated, _, _ = measure(agent, "fixture", c, 33)
    assert row["steps"] == 12 and row["episode_return"] == repeated["episode_return"]
    for step in steps:
        assert 0 <= step["action"] <= 13
        assert step["measurement_s"] == pytest.approx(c.control.pilot_s * step["pilot_count"])
        assert step["switching_s"] == pytest.approx(c.control.switch_s * step["switched"])
        assert step["reward"] == pytest.approx(step["effective_se"] - step["penalty"])


def test_geometry_and_filter():
    p = Public.from_config(Scenario())
    assert direction([0, -5], 64) == 32
    assert direction([-5, 0], 64) == 63
    assert direction([5, 0], 64) == 0
    f = MotionFilter(p)
    for i in range(50):
        result, sigma = f.update([i * 0.2 + (-1) ** i * 0.5, 2])
    assert abs(result[0] - 9.8) < 0.15
    assert sigma < 0.25
    assert f.x[2] == pytest.approx(10, abs=0.2)


def test_mask_and_age():
    env = BeamEnv()
    p = Public.from_config(env.config)
    s = p.read(env.reset(seed=4)[0])
    s.snr[3] = 60
    assert greedy(s, 64) == 66
    s.valid[3] = True
    s.age[3] = 9
    assert greedy(s, 64) == 66
    s.age[3] = 1
    assert greedy(s, 64) == 4
    assert not {"road", "blockage", "radio", "seed", "snapshot"} & asdict(p).keys()


def test_bandit_feedback_and_frozen_inference(tmp_path):
    env = BeamEnv()
    obs, _ = env.reset(seed=1)
    p = Public.from_config(env.config)
    learner = Bandit(p, learning=True)
    first = learner(obs, 0)
    learner.update(-9)
    assert learner(obs, 1) != first
    learner.save(tmp_path / "weights.npz")
    frozen = Bandit.load(tmp_path / "weights.npz", p)
    old = frozen.inverse.copy()
    assert frozen(obs, 0) == frozen(obs, 0)
    with pytest.raises(ValueError):
        frozen.update(99)
    np.testing.assert_array_equal(frozen.inverse, old)


def test_adaptive_overrides_and_ablation():
    env = BeamEnv()
    p = Public.from_config(env.config)
    agent = Adaptive(Classical("periodic", p, period=1), p, Rules())
    obs, _ = env.reset(seed=11)
    assert agent(obs, 0) == 66 and agent.reason == "acquire"
    assert agent(obs, 1) == 65 and agent.reason == "stale"
    obs = env.step(0)[0]
    signal = obs[p.fields["signal"]]
    signal[3:5] = 0.5
    signal[-2:] = 1
    assert agent(obs, 2) == 0 and agent.reason == "stable"
    signal[4] = -0.1
    assert agent(obs, 3) == 65 and agent.reason == "degradation"
    signal[3] = -0.1
    assert agent(obs, 4) == 66 and agent.reason == "persistent_loss"
    assert agent(obs, 5) == 65
    ablation = Adaptive(Classical("hold", p), p, replace(agent.rules, recovery=False))
    assert ablation(obs, 4) == 0 and ablation.reason == "network"


def test_paired_oracle_and_aggregate():
    c = Scenario(max_steps=9)
    a, trace, _ = measure(Classical("hold", Public.from_config(c)), "x", c, 1)
    b, _, _ = measure(OfflineOracle(tuple(r["oracle_beam"] for r in trace)), "x", c, 1)
    assert b["alignment_accuracy"] == 1 and b["oracle_snr_gap_db"] == 0
    assert b["cpu_us"] is None and b["switching_fraction"] > 0
    result = aggregate([a, dict(a, episode_return=a["episode_return"] + 2), b])
    assert result["hold"]["episode_return"]["sd"] == pytest.approx(np.sqrt(2))
    assert result["oracle"]["episode_return"]["sd"] is None
    assert result["oracle"]["cpu_us"]["n"] == 0


def test_manifest_and_contract():
    train = {SPLITS.training_case(i, True, False)[2] for i in range(100)}
    val = {s for _, _, s in SPLITS.episodes("validation")}
    held = {s for _, _, s in SPLITS.episodes("test")}
    assert not train & val and not val & held and not train & held
    assert len(held) == 8 and len(val) == 3
    assert SPLITS.training_case(3, True, True) == SPLITS.training_case(3, True, True)
    with pytest.raises(ValueError):
        SPLITS.training_case(SPLITS.validation_base - SPLITS.train_base, False, False)
    with pytest.raises(ValueError):
        Splits.model_validate(dict(SPLITS.model_dump(), test_base=100))
    values = SPLITS.model_dump(mode="json")
    values["test"][0]["y"] = values["train"][0]["y"]
    with pytest.raises(ValueError):
        Splits.model_validate(values)
    assert contract(Scenario()) != contract(Scenario(sensors=dict(features=["signal"])))


def test_policy_independent_blockage_and_motion():
    _, config, seed = list(SPLITS.episodes("test"))[4]
    a, b = BeamEnv(config), BeamEnv(config)
    a.reset(seed=seed)
    b.reset(seed=seed)
    for t in range(125):
        a.step(0)
        b.step(66 if t % 2 else 65)
        left, right = a.diagnostics(), b.diagnostics()
        np.testing.assert_array_equal(left.pose.xy, right.pose.xy)
        np.testing.assert_array_equal(left.snapshot.channel, right.snapshot.channel)
        assert left.snapshot.blockage_db == right.snapshot.blockage_db
        assert (left.snapshot.blockage_db > 0) == (90 <= t < 118)
