"""Small fabricated arrays for contract tests only. No acquired data required."""

from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from beamrl.research.acquire import FILES, acquire, verify
from beamrl.research.data import DT, fit, local_xy, parse, verify_partitions
from beamrl.research.measured import measure, summary
from beamrl.research.replay import Replay, check_contract, contract, replay_config


def arrays(n=8):
    seq = np.repeat([1, 2], n // 2)
    bs = np.tile([33.0, -111.0], (n, 1))
    gps = bs + np.arange(n)[:, None] * 1e-6
    power = np.ones((n, 64))
    power[:, 4] = np.arange(n) + 2
    return seq, bs, power, gps


def track():
    return parse(6, *arrays())[0][0]


def test_budget_and_digest():
    with pytest.raises(ValueError):
        acquire(1)
    with pytest.raises(ValueError):
        verify(next(iter(FILES)), b"bad")


def test_recorded_schema():
    seq, base, p, gps = arrays()
    with pytest.raises(ValueError):
        parse(6, seq, base, p[:, :63], gps)
    with pytest.raises(ValueError):
        parse(6, seq[::-1], base, p, gps)
    with pytest.raises(ValueError):
        parse(6, seq, base, p, gps, times=np.zeros(len(seq)))
    tracks, quality = parse(6, seq, base, p, gps, times=np.arange(len(seq)) * DT)
    assert quality["timestamps"] and len(tracks) == 2
    np.testing.assert_array_equal(tracks[0].rows, [1, 2, 3, 4])


def test_invalid_duplicate_and_jumps_split():
    seq, base, p, gps = arrays()
    p[2, 3] = np.nan
    p[0, 2] = -1
    p[6], gps[6] = p[5], gps[5]
    gps[4] += 0.001
    tracks, q = parse(6, seq, base, p, gps)
    assert q["missing"] == 1 and q["duplicates"] == 1 and q["rejected"] == 3
    assert q["jumps"] == 1
    assert sum(len(t.rows) for t in tracks) == 5
    assert all(np.all(np.diff(t.rows) == 1) for t in tracks)


def test_local_units_and_index_mapping():
    xy = local_xy(np.array([[0, 0.001], [0.001, 0]]), np.zeros(2))
    np.testing.assert_allclose(xy, np.eye(2) * 111.195, atol=0.001)
    env = Replay([track()], 1.0)
    env.reset(seed=1)
    _, _, _, _, info = env.step(5)
    assert info["beam"] == env.diagnostics().best == 4
    assert env.diagnostics().selected == 2


def test_train_only_and_partition_isolation():
    a = track()
    b = replace(a, scenario=9, power=a.power * 10)
    verify_partitions(dict(train=[a], test=[b]))
    assert fit([a]) == 1
    with pytest.raises(ValueError):
        fit([a, b])
    with pytest.raises(ValueError):
        verify_partitions(dict(train=[a], test=[a]))
    with pytest.raises(ValueError):
        verify_partitions(dict(train=[a, a]))


def test_replay_gym_and_terminal():
    env = Replay([track()], 1.0)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    with pytest.raises(ValueError):
        env.step(67)
    for i in range(4):
        obs, r, done, cut, _ = env.step(66)
        assert env.observation_space.contains(obs) and 0 <= r <= 1
        assert done == (i == 3) and not cut


def test_replay_utility_costs_and_mask():
    env = Replay([track()], 1.0)
    env.reset(seed=1)
    obs, reward, _, _, info = env.step(66)
    assert info["pilot_count"] == 64
    assert reward == pytest.approx((1 - (0.0002 * 64 + 0.0005) / DT) * np.log(3) / 6)
    assert "best" not in info
    env.reset(seed=1)
    obs, _, _, _, _ = env.step(0)
    values, mask, age = np.split(obs[env.layout["measurements"]], 3)
    assert mask.sum() == 1 and mask[32] and values[4] == 0 and age[4] == 1
    obs, *_ = env.step(5)
    assert obs[env.layout["measurements"]][128 + 32] == pytest.approx(0.04)


def test_replay_budget_exhaustion():
    env = Replay([track()], 1.0, replay_config(dt=0.001, pilot=0.0005))
    env.reset(seed=0)
    obs, r, _, _, info = env.step(66)
    assert r == 0 and info["pilot_count"] == 2
    assert obs[env.layout["measurements"]][64:128].sum() == 2


def test_hidden_power_and_future_causal_velocity():
    a = track()
    b = replace(a, xy=a.xy.copy(), power=a.power.copy())
    b.xy[2:] += 999
    b.power[:, 60] = 999
    left, right = (Replay([t], 1.0) for t in (a, b))
    np.testing.assert_array_equal(left.reset(seed=1)[0], right.reset(seed=1)[0])
    x, y = left.step(0), right.step(0)
    assert x[1:] == y[1:]
    np.testing.assert_array_equal(x[0], y[0])
    assert left.diagnostics().best != right.diagnostics().best
    np.testing.assert_allclose(
        x[0][left.layout["velocity"]], 0.2 * (a.xy[1] - a.xy[0]) / DT / 60, rtol=1e-6
    )


def test_replay_contract_and_metrics():
    from beamrl.config import Scenario

    with pytest.raises(ValueError):
        Replay([track()], 1.0, Scenario())
    spec = contract(1, "abc")
    check_contract(spec, spec)
    for changed in (dict(schema="synthetic-v1"), dict(spec, median=2), dict(spec, codebook="ula")):
        with pytest.raises(ValueError):
            check_contract(changed, spec)
    rows = measure(track(), 1, "periodic", period=1)
    result = summary(rows)
    assert result["top1"] == result["retention"] == 1
    assert result["scan"] == pytest.approx(64 * 0.0002 / DT)
    assert result["prior_top3"] is None
    assert not any(k in result for k in ("outage", "snr_db", "throughput_mbps"))


def test_real_data_if_installed():
    from beamrl.research.data import ROOT, ingest

    if not (ROOT / "source.json").exists():
        pytest.skip("optional DeepSense acquisition unavailable")
    parts, quality = ingest()
    assert sum(len(t.rows) for t in parts["test"]) == 10007
    assert sum(len(t.rows) for t in parts["train"] if t.scenario == 6) == 915
    env = Replay(parts["test"], quality["training_median"])
    check_env(env, skip_render_check=True)
    env.reset(seed=3)
    _, _, _, _, info = env.step(66)
    assert info["beam"] == env.diagnostics().best
