import numpy as np
import pytest

from beamrl.config import Blockage, Radio, Scenario
from beamrl.core import C_MPS, Streams, dbm, decibels, linear, watts
from beamrl.mobility import trajectory
from beamrl.wireless.array import ULA
from beamrl.wireless.channel import Channel, blockage_trace, path_loss_db, thermal_noise_w


def snapshots(config, seed=0):
    streams = Streams.from_seed(seed)
    poses = trajectory(config, streams.road)
    channel = Channel(config, ULA(config.radio), poses, streams)
    return [channel.snapshot(i, poses[i]) for i in range(3)]


def test_power_conversions():
    assert watts(30) == 1
    assert dbm(1e-3) == 0
    assert decibels(0.01) == -20
    assert linear(10) == 10
    np.testing.assert_allclose(watts(dbm([1e-12, 0.5, 1])), [1e-12, 0.5, 1], rtol=1e-12)
    assert np.isfinite(decibels(0))


def test_friis_and_noise():
    assert path_loss_db(100, 28) == pytest.approx(101.39, abs=0.01)
    assert path_loss_db(20, 60) - path_loss_db(10, 60) == pytest.approx(6.0206, abs=1e-4)
    assert path_loss_db(100, 28, 3) - path_loss_db(10, 28, 3) == pytest.approx(30)
    assert dbm(thermal_noise_w(100e6, 7)) == pytest.approx(-86.975, abs=0.01)


@pytest.mark.parametrize(("n", "b", "spacing"), [(64, 64, 0.5), (8, 32, 0.3), (16, 8, 0.5)])
def test_array(n, b, spacing):
    a = ULA(Radio(elements=n, beams=b, spacing_lambda=spacing))
    assert a.weights.shape == (b, n)
    np.testing.assert_allclose(np.linalg.norm(a.weights, axis=1), 1)
    u = a.directions[2]
    assert np.degrees(np.arcsin(u)) == pytest.approx(a.angles_deg[2])
    assert np.argmax(a.gain(u)) == 2
    assert a.gain(u)[2] == pytest.approx(n)
    if b == n:
        np.testing.assert_allclose(a.weights.conj() @ a.weights.T, np.eye(n), atol=1e-12)


def test_complex_phase_sign_and_los_link_budget():
    a = ULA(Radio(elements=2, beams=2))
    np.testing.assert_allclose(a.steering(0.5), [1 / np.sqrt(2), 1j / np.sqrt(2)], atol=1e-14)
    config = Scenario(
        road=dict(start_m=(0, 0), rsu_m=(50, 50 * np.sqrt(3))),
        radio=dict(elements=2, beams=2, clusters=0, shadow_std_db=0),
    )
    s = snapshots(config)[0]
    assert s.oracle == 1
    assert s.gain_db(1) == pytest.approx(3.0103, abs=0.001)
    assert s.power_dbm[1] == pytest.approx(20 - 101.39 + 3.0103, abs=0.01)
    assert s.snr_db[1] == pytest.approx(20 - 101.39 + 3.0103 + 86.975, abs=0.01)


@pytest.mark.parametrize("direction", [1, -1])
def test_phase_derivative_matches_doppler(direction):
    config = Scenario(
        dt_s=1e-5,
        road=dict(start_m=(0, 0), rsu_m=(direction * 50, 0), speed_kmh=36),
        radio=dict(clusters=0, frequency_ghz=60, shadow_std_db=0),
    )
    a, b, _ = snapshots(config)
    expected = direction * 10 * 60e9 / C_MPS
    assert a.doppler_hz[0] == pytest.approx(expected)
    assert np.angle(b.coefficients[0] / a.coefficients[0]) == pytest.approx(
        expected * 2 * np.pi * config.dt_s, abs=1e-9
    )


@pytest.mark.parametrize("los", [False, True])
def test_stationary_multipath_is_persistent(los):
    config = Scenario(road=dict(speed_kmh=0), radio=dict(los=los, elements=15, beams=24))
    a, b, c = snapshots(config)
    assert a.channel.shape == (15,)
    assert a.snr_db.shape == (24,)
    assert len(a.coefficients) == 9 + int(los)
    np.testing.assert_array_equal(a.channel, b.channel)
    np.testing.assert_array_equal(b.channel, c.channel)
    np.testing.assert_array_equal(a.doppler_hz, 0)
    assert not np.array_equal(a.channel, snapshots(config, seed=2)[0].channel)


def test_path_specific_blockage_recovery():
    cfg = Scenario(
        road=dict(speed_kmh=0),
        blockage=dict(events=[dict(start=1, steps=1, loss_db=30)], reflected_fraction=0.2),
    )
    a, b, c = snapshots(cfg)
    delta = decibels(abs(b.coefficients / a.coefficients) ** 2)
    assert delta[0] == pytest.approx(-30)
    np.testing.assert_allclose(delta[1:], -6)
    np.testing.assert_array_equal(a.snr_db, c.snr_db)


def test_seeded_random_blockage():
    model = Blockage(probability=0.1, duration_steps=3, loss_db=24)

    def trace(seed):
        return blockage_trace(model, 200, Streams.from_seed(seed).blockage)

    a = trace(3)
    assert set(a) == {0, 24}
    np.testing.assert_array_equal(a, trace(3))
    assert not np.array_equal(a, trace(4))
    for start in np.where(np.diff(a) > 0)[0] + 1:
        assert np.all(a[start : start + 3] == 24)
