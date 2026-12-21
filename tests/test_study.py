import numpy as np
import pytest

from beamrl.environments import BeamEnv
from beamrl.research.report import summarize
from beamrl.research.synthetic import Hybrid, frozen
from beamrl.rl.benchmark import measure
from beamrl.rl.policies import Classical, Public
from beamrl.rl.settings import SPLITS, Training
from beamrl.rl.training import TrainingEnv


def test_statistics_use_episode_pairs():
    fields = (
        "mean_effective_se",
        "episode_return",
        "outage_rate",
        "measurement_fraction",
        "switching_fraction",
        "alignment_accuracy",
        "switches_s",
        "hold",
        "direct",
        "probe",
        "sweep",
    )
    rows = []
    for name in ("kalman", "adaptive", "rules_only", "hybrid"):
        for seed in (1, 2):
            for training in (1, 2, 3) if name == "hybrid" else (0,):
                rows.append(
                    dict(
                        policy=name,
                        seed=seed,
                        scenario="fixed",
                        training_seed=training,
                        mean_throughput_mbps=10 * seed + training,
                        recovery_s=None,
                        censored=0,
                        **dict.fromkeys(fields, 0),
                    )
                )
    result = summarize(rows)["hybrid"]
    assert result["vs_kalman"]["n"] == 2
    assert result["vs_kalman"]["mean"] == 2
    assert result["training_sd"] == 1
    with pytest.raises(ValueError):
        summarize(rows[:-1])


def test_frozen_episodes_are_new_and_paired():
    episodes = list(frozen())
    assert episodes == list(frozen()) and len(episodes) == 8
    old = {s for _, _, s in SPLITS.episodes("test")}
    assert not old & {s for _, _, s in episodes}
    old_routes = {r.y for r in SPLITS.test + SPLITS.train + SPLITS.validation}
    assert not old_routes & {c.road.start_m[1] for _, c, _ in episodes}
    route, c, seed = episodes[0]
    c = c.model_copy(update=dict(max_steps=20))
    p = Public.from_config(c)

    def run():
        return measure(Hybrid(Classical("hold", p), p), route, c, seed)[0]

    assert run()["episode_return"] == run()["episode_return"]


def test_reward_scale_only_changes_training_signal():
    a, b = [TrainingEnv(Training.build("ppo", "smoke", reward_scale=f), 0) for f in (1, 0.1)]
    np.testing.assert_array_equal(a.reset()[0], b.reset()[0])
    for action in (66, 0, 65, 3):
        x, y = a.step(action), b.step(action)
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1] * 0.1 == pytest.approx(y[1]) and x[2:] == y[2:]
        assert a.inner.diagnostics().reward == b.inner.diagnostics().reward


def test_hybrid_motion_recovery_and_learning_control():
    env = BeamEnv()
    p = Public.from_config(env.config)
    obs, _ = env.reset(seed=4)

    def agent(mode):
        return Hybrid(Classical("periodic", p, period=1), p, mode)

    assert agent("hybrid")(obs, 0) == 66
    obs = env.step(0)[0]
    obs[p.fields["signal"]][4] = 0
    h = agent("hybrid")
    assert 0 < h(obs, 1) <= 64 and h.reason == "motion_recover"
    assert agent("no_motion")(obs, 1) == 65
    obs[p.fields["signal"]][4] = 0.25
    obs[p.fields["trend"]][0] = 0
    obs[p.fields["position"]] = [0, -0.1]
    assert agent("no_probing")(obs, 2) == 66
    assert agent("hybrid")(obs, 2) == 65
    assert agent("rules_only")(obs, 2) == 0
