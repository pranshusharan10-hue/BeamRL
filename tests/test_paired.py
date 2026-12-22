"""Regression checks for the paired PPO follow-up."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from beamrl.evaluation import rollout
from beamrl.final.routes import ROUTES
from beamrl.paired.actor import PairedPPO, branch_returns, loss_gradient, sample
from beamrl.paired.bank import Bank
from beamrl.paired.engine import roll
from beamrl.paired.features import Tracker, begin, features
from beamrl.paired.physical import cache_one
from beamrl.paired.protocol import NEW, episodes
from beamrl.paired.report import compare
from beamrl.paired.sampled import gae
from beamrl.paired.score import load_actor, selected
from beamrl.registry import policy
from beamrl.rl.policies import Public
from beamrl.rl.settings import SPLITS


class ActorTests(unittest.TestCase):
    def setUp(self):
        self.agent = PairedPPO(2, 3, 27, width=4)
        self.x = np.array([[1.0, -0.3], [-0.2, -0.2], [0.6, 0.4]])
        self.mask = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)

    def test_invalid_is_never_sampled(self):
        p = self.agent.probabilities(self.x, self.mask)
        self.assertTrue((p[~self.mask] == 0.0).all())
        np.testing.assert_allclose(p.sum(1), 1.0)
        for r in [0.0, 0.5, np.nextafter(1.0, 0.0)]:
            self.assertTrue(self.mask[np.arange(3), sample(p, np.full(3, r))].all())
        with self.assertRaises(ValueError):
            self.agent.act(self.x, self.mask & False)

    def test_clipped_gradient(self):
        old = self.agent.probabilities(self.x, self.mask)
        self.agent.weights[-1] += np.array([1.15, -0.56, 0.3])
        adv = np.array([[0.4, -0.43, 0], [-0.8, 0.25, 1.0], [0, 0.95, -0.87]])

        def loss():
            return loss_gradient(self.agent.weights, self.x, self.mask, old, adv, 0.2, 0.01)

        grads = loss()[1]
        for w, g in zip(self.agent.weights, grads, strict=True):
            approx = np.zeros_like(w)
            for idx in np.ndindex(w.shape):
                old_val = w[idx]
                w[idx] = old_val + 1e-6
                hi = loss()[0]
                w[idx] = old_val - 1e-6
                lo = loss()[0]
                w[idx] = old_val
                approx[idx] = (hi - lo) / (2e-6)
            np.testing.assert_allclose(g, approx, atol=1e-8)

    def test_nonfinite_legal_targets_rejected(self):
        with self.assertRaises(ValueError):
            self.agent.update(self.x, self.mask, np.full(self.mask.shape, np.nan))

    def test_invariance_to_per_state_offset(self):
        q = np.array([[1.0, 0.0, np.nan], [1.0, 2.0, 3.0], [np.nan, 1.0, 3.0]])
        other = PairedPPO(2, 3, 27, width=4)
        other.update(self.x, self.mask, q + np.arange(3)[:, None])
        self.agent.update(self.x, self.mask, q)
        for a, b in zip(self.agent.weights, other.weights, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def test_save_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            fn = Path(folder) / "actor.npz"
            self.agent.save(fn)
            np.testing.assert_array_equal(
                self.agent.probabilities(self.x, self.mask),
                PairedPPO.load(fn).probabilities(self.x, self.mask),
            )

    def test_returns_and_terminal(self):
        def advance(row, state, a, k):
            if k > 0:
                self.assertTrue((row == 1).all())
            return a[:, None], a + 1.0, (row == 0) | (k == 2)

        def obs(row, state, k):
            return self.x[row], self.mask[row]

        def probs(x, mask):
            return np.tile([0.0, 1.0, 0.0], (len(x), 1))

        q = branch_returns(self.mask[:2], advance, obs, probs, np.full((4, 2), 0.25), 0.5)
        np.testing.assert_allclose(q, [[1.0, 2.0, 0.0], [2.5, 3.5, 4.5]])


FOLDER = Path("docs/paired/models")


def test_separate_split_ids():
    ids = []
    for s, n in [("train", 144), ("validation", 24), ("history", 8), ("fresh", 80)]:
        seeds = [seed for _, _, seed in episodes(s)]
        assert len(seeds) == n
        ids.extend(seeds)
    assert len(ids) == len(set(ids))
    old = SPLITS.train + SPLITS.validation + SPLITS.test + ROUTES
    assert not {r.y for r in old} & {r.y for r in NEW}


def test_hidden_offset_does_not_affect_decision():
    gps = np.array([[32.4, 0.1, 0.1, 55.0, 0.6, 18.0]])
    s = begin(1)
    x, mask = features(gps, s)
    s[0, -1] = 8600
    x2, mask2 = features(gps, s)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(mask, mask2)
    assert not mask[0, 1]


def test_gae_terminal_and_reward():
    r = np.array([[1.0, 1.0], [2.0, 4.0]])
    np.testing.assert_allclose(gae(r, np.zeros_like(r), gamma=0.5, lam=1), [[2.0, 3.0], [2.0, 4.0]])


def test_bootstrap_preserves_pairs():
    delta = np.ones((5, 4, 20, 10)) * 3.0
    summary = compare(delta, True)
    np.testing.assert_allclose(summary["ci95"]["mbps"], [3.0, 3.0])
    assert summary["count"] == 80 and summary["wins"] == 80


def test_lock_and_architecture():
    info = selected(FOLDER)
    assert info["primary"] == max(["paired1", "paired6"], key=info["validation"].get)
    for name in info["models"]:
        actor = load_actor(FOLDER / name)
        assert actor.weights[0].shape == (28, 48)
        assert actor.weights[-1].shape == (4,)


@pytest.mark.parametrize("mode", ["kalman", "tuned", "demo", "sampled", "paired6"])
def test_vectorized_engine_matches_gym_every_step(mode):
    info = selected(FOLDER)
    case = list(episodes("validation"))[9]
    _, c, seed = case
    public = Public.from_config(c)
    bank = Bank([a[None] for a in cache_one(case)])
    if mode == "kalman":
        agent = policy("kalman", c)
        actor = (2, 2, -1)
    else:
        if mode == "tuned":
            actor = tuple(info["tuned"]["params"])
        else:
            key = info["demo"] if mode == "demo" else mode + "_127.json"
            actor = load_actor(FOLDER / key)
        agent = Tracker(public, actor)
    official = rollout(c, agent, seed)
    ref = np.array(
        [
            [
                r["throughput_mbps"],
                100 * r["outage"],
                100 * r["measurement_s"] / c.dt_s,
                100 * r["switched"],
                100 * r["aligned"],
                r["reward"],
                r["action"],
                r["beam"],
            ]
            for r in official
        ]
    )
    _, actual = roll(bank, actor, detail=True)
    np.testing.assert_allclose(actual[0], ref, rtol=0, atol=1e-8)


def test_recovery_rules_use_past_signal_only():
    from beamrl.paired.features import recover

    s = begin(5)
    s[:, 1] = [0.0, -4.0, 0.0, 1.0, 2.0]
    s[:, 2] = [0.0, 0.0, 7.0, 1.0, 1.0]
    s[:, 3] = [0.0, 1.0, 1.0, 2.0, 2.0]
    choices = recover(np.zeros((5, 6)), s, np.zeros(5, int), (2, -3, 0))
    np.testing.assert_array_equal(choices, [0, 3, 2, 3, 0])


def test_recovery_validation_parity():
    import json

    rule = json.loads(Path("docs/paired/recovery.json").read_text())["params"]
    actor = load_actor(FOLDER / selected(FOLDER)["demo"])
    case = list(episodes("validation"))[-1]
    _, c, seed = case
    rows = rollout(c, Tracker(Public.from_config(c), actor, rule), seed)
    bank = Bank([a[None] for a in cache_one(case)])
    _, steps = roll(bank, actor, True, recovery=rule)
    np.testing.assert_array_equal(steps[0, :, 6], [r["action"] for r in rows])
    np.testing.assert_allclose(steps[0, :, 0], [r["throughput_mbps"] for r in rows], atol=1e-9)


def test_measured_cap_and_temporal_isolation():
    from beamrl.paired.measured import ReplayBatch, replay
    from beamrl.research.data import DT, Track

    t = np.arange(35)
    power = np.random.default_rng(612).uniform(0.1, 0.9, size=(len(t), 64))
    track = Track(7, 1, t, np.zeros((len(t), 2)), power)
    val = ReplayBatch([track], 0.3, "validation")
    actor = PairedPPO(14, 3, 221, width=32)
    for a in [5, 10, 15, 100000, actor]:
        m = replay(track, 0.3, a)
        assert np.all((m[:, 2] * DT / 0.0002).cumsum() <= 64 * (t // 5 + 1) + 1e-8)
        np.testing.assert_allclose(m[:, 0].mean(), val.run(a), atol=1e-8)
    with pytest.raises(ValueError):
        val.run(actor, np.random.default_rng(1))
    with pytest.raises(ValueError):
        ReplayBatch([track], 0.3, "train")
    # Change every beam of the last row. The request for pilots precedes this change.
    first = replay(track, 0.3, actor)
    power[-1] = np.linspace(0.05, 8, 64)
    other = replay(track, 0.3, actor)
    np.testing.assert_array_equal(first[:-1], other[:-1])
    assert first[-1, 2] == other[-1, 2]


def test_independent_confirmation_seeds():
    from beamrl.paired.recovery import followup

    seeds = {s for _, _, s in followup()}
    assert len(seeds) == 80
    for name in ("train", "validation", "history", "fresh"):
        assert not seeds.intersection(s for _, _, s in episodes(name))
