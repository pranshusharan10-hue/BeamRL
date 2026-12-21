import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from beamrl.config import Scenario, load_scenario
from beamrl.environments import BeamEnv
from beamrl.simulation import decide, score
from beamrl.wireless.channel import Snapshot


def test_gym_contract():
    check_env(gym.make(BeamEnv.ID).unwrapped)


@pytest.mark.parametrize("name", ["low", "medium", "high", "blockage", "noisy", "random"])
def test_scenario_episode(name):
    env = BeamEnv(load_scenario(name))
    obs, info = env.reset(seed=2)
    assert not info
    assert env.observation_space.contains(obs)
    for i in range(env.config.horizon):
        obs, r, term, trunc, info = env.step([0, 1, 65, 66][i % 4])
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
        assert term == (i == env.config.horizon - 1)
        assert not trunc
        assert info["measurement_s"] + info["switching_s"] <= env.config.dt_s + 1e-15
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def test_time_limit_and_reset():
    env = BeamEnv(Scenario(max_steps=2))
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    first, _ = env.reset(seed=112)
    with pytest.raises(gym.error.ResetNeeded):
        env.diagnostics()
    step = env.step(66)
    assert step[2:4] == (False, False)
    assert env.step(0)[2:4] == (False, True)
    np.testing.assert_array_equal(env.reset(seed=112)[0], first)
    repeated = env.step(66)
    np.testing.assert_array_equal(repeated[0], step[0])
    assert repeated[1:] == step[1:]


def test_natural_end_wins_tie():
    env = BeamEnv(Scenario(max_steps=1, road=dict(segments=[dict(steps=1)])))
    env.reset()
    assert env.step(0)[2:4] == (True, False)


@pytest.mark.parametrize("action", [-1, 67, 1.25, True, np.array([1])])
def test_invalid_actions(action):
    env = BeamEnv()
    env.reset(seed=7)
    with pytest.raises(ValueError):
        env.step(action)
    env.step(np.int64(1))
    assert env.diagnostics().step == 0


def test_timing_and_outage():
    cfg = Scenario(control=dict(outage_penalty=4))
    a = score(0, 0.5, cfg)
    assert (a.raw_se, a.value, a.outage) == (1, 0.5, False)
    assert score(-10, 0, cfg).value == -4
    assert score(10, 0.75, cfg).value == pytest.approx(0.75 * np.log2(11))
    env = BeamEnv(cfg)
    env.reset(seed=42)
    for action, delay in [(0, 0), (1, 0.0005), (1, 0), (64, 0.0005)]:
        _, r, _, _, info = env.step(action)
        assert info["switching_s"] == delay
        assert info["measurement_s"] == 0
        d = env.diagnostics()
        assert r == pytest.approx(d.reward.raw_se * (1 - delay / 0.02) - d.reward.penalty)


def test_local_scan_clips_at_edge_and_excludes_best_unmeasured():
    cfg = Scenario(radio=dict(beams=5), sensors=dict(snr_std_db=0))
    budget, indices, measured = decide(
        cfg, 0, 6, np.array([3, 4, 1, 100, 70]), np.random.default_rng(1)
    )
    assert list(indices) == [0, 1, 2]
    assert list(measured) == [3, 4, 1]
    assert budget.beam == 1
    assert budget.data_fraction == pytest.approx(1 - (3 * 0.0002 + 0.0005) / 0.02)


@pytest.mark.parametrize(
    ("pilot", "count", "fraction", "selected"),
    [
        (0.003, 3, 0, 0),
        (0.01, 1, 0, 0),
        (0.02, 0, 0, 0),
        (0.0025, 4, 0, 0),
        (0.0024, 4, 0.04, 0),
        (0.002, 4, 0.1, 3),
        (0, 4, 0.9, 3),
    ],
)
def test_full_sweep_budget(pilot, count, fraction, selected):
    cfg = Scenario(
        dt_s=0.01,
        radio=dict(beams=4),
        control=dict(pilot_s=pilot, switch_s=0.001),
        sensors=dict(snr_std_db=0),
    )
    b, idx, _ = decide(cfg, 0, 6, np.arange(4), np.random.default_rng())
    assert b.pilot_count == len(idx) == count
    assert b.beam == selected
    assert b.data_fraction == pytest.approx(fraction)
    assert b.measurement_s + b.switching_s + b.data_fraction * 0.01 == pytest.approx(0.01)


def test_masks_ages_stale_zeroing_and_no_data_feedback():
    cfg = Scenario(
        dt_s=0.01,
        radio=dict(beams=4),
        control=dict(pilot_s=0.005, initial_beam=3),
        sensors=dict(features=["measurements", "signal"], history=2, age_limit=1),
    )
    env = BeamEnv(cfg)
    obs, _ = env.reset(seed=13)
    assert obs.shape == (16,)
    assert np.all(obs[:8] == 0)
    obs, _, _, _, _ = env.step(6)
    np.testing.assert_array_equal(obs[4:8], [1, 1, 0, 0])
    assert np.all(obs[8:12] == 1)
    assert np.all(obs[12:] == 0)
    obs, _, _, _, _ = env.step(0)
    np.testing.assert_array_equal(obs[4:8], [0, 0, 0, 1])
    assert np.all(obs[:3] == 0)
    assert obs[-1] == 1


def test_no_privileged_values_or_dependency_on_oracle(monkeypatch):
    def forbidden(self):
        raise AssertionError("ordinary step read the oracle")

    monkeypatch.setattr(Snapshot, "oracle", property(forbidden))
    env = BeamEnv()
    obs, _ = env.reset(seed=42)
    assert obs.shape == (218,)
    obs, _, _, _, info = env.step(0)
    assert set(info) == {
        "beam",
        "pilot_count",
        "measurement_s",
        "switching_s",
        "switched",
        "data_fraction",
    }
    cache, mask, age = np.split(obs[env.layout["measurements"]], 3)
    assert mask.sum() == 1 and mask[32] == 1
    assert np.all(cache[mask == 0] == 0) and np.all(age[mask == 0] == 1)
    assert age[32] == pytest.approx(1 / 50)
    assert cache[32] != pytest.approx(env.diagnostics().snapshot.snr_db[32] / 60)


def test_unmeasured_beams_cannot_affect_observation_or_reward(monkeypatch):
    a, b = BeamEnv(), BeamEnv()
    for env in (a, b):
        env.reset(seed=9)
    original = b._channel.snapshot

    def altered(t, pose):
        snapshot = original(t, pose)
        snapshot.snr_db[0] = 500
        return snapshot

    monkeypatch.setattr(b._channel, "snapshot", altered)
    for action in (0, 65, 35):
        left, right = a.step(action), b.step(action)
        np.testing.assert_array_equal(left[0], right[0])
        assert left[1:] == right[1:]
        assert b.diagnostics().snapshot.oracle == 0


def test_future_trajectory_and_blockage_do_not_change_past():
    road = dict(segments=[dict(steps=5), dict(steps=10, curvature_per_m=0.05)])
    a, b = BeamEnv(), BeamEnv(Scenario(road=road, blockage=dict(events=[dict(start=5, steps=4)])))
    np.testing.assert_array_equal(a.reset(seed=1)[0], b.reset(seed=1)[0])
    for action in (0, 65, 66, 3, 10):
        left, right = a.step(action), b.step(action)
        np.testing.assert_array_equal(left[0], right[0])
        assert left[1:] == right[1:]
    assert a.step(0)[1] != b.step(0)[1]


def test_actions_do_not_change_latent_process_or_gps():
    a, b = BeamEnv(load_scenario("random")), BeamEnv(load_scenario("random"))
    a.reset(seed=4)
    b.reset(seed=4)
    for _ in range(50):
        x = a.step(0)[0]
        y = b.step(66)[0]
        np.testing.assert_array_equal(x[a.layout["position"]], y[b.layout["position"]])
        np.testing.assert_array_equal(
            a.diagnostics().snapshot.snr_db, b.diagnostics().snapshot.snr_db
        )
