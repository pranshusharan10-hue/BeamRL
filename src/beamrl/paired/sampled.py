"""Matched sampled PPO-Clip ablation, with a separate value network and GAE."""

import numpy as np

from beamrl.paired.actor import sample
from beamrl.paired.engine import transition
from beamrl.paired.features import WIDTH as FEATURES
from beamrl.paired.features import begin, features
from beamrl.paired.protocol import EPISODES, T


class Critic:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(size=(FEATURES, 48)) / np.sqrt(FEATURES),
            np.zeros(48),
            rng.normal(size=48) / np.sqrt(48),
            np.array(0.0),
        ]
        self.count = 0
        self.m = [np.zeros_like(a) for a in self.weights]
        self.v = [np.zeros_like(a) for a in self.weights]
        self.rng = rng

    def predict(self, x):
        w, b, u, c = self.weights
        return np.tanh(x @ w + b) @ u + c

    def train(self, x, y):
        for _ in range(5):
            perm = self.rng.permutation(len(x))
            for start in range(0, len(x), 256):
                idx = perm[start : start + 256]
                a = x[idx]
                w, b, u, c = self.weights
                h = np.tanh(a @ w + b)
                diff = (h @ u + c - y[idx]) / len(idx)
                dh = diff[:, None] * u * (1 - h**2)
                self.count += 1
                grad = [a.T @ dh, dh.sum(0), h.T @ diff, diff.sum()]
                for param, g, m, v in zip(self.weights, grad, self.m, self.v, strict=True):
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g * g
                    param -= (
                        0.003
                        * (m / (1 - 0.9**self.count))
                        / (np.sqrt(v / (1 - 0.999**self.count)) + 1e-8)
                    )


def gae(r, v, gamma=0.94, lam=0.95):
    """All trajectories in this trial terminate at row T-1."""
    out = np.zeros_like(r)
    carry, following = 0.0, 0.0
    for t in reversed(range(len(r))):
        carry = r[t] + gamma * following - v[t] + gamma * lam * carry
        out[t] = carry
        following = v[t]
    return out


def update(actor, critic, tr, rng):
    n = EPISODES
    j = rng.choice(tr.n, n, replace=False)
    s = begin(n)
    record = []
    for t in range(T):
        x, legal = features(tr.gps[j, t], s)
        p = actor.probabilities(x, legal)
        a = sample(p, rng.random(n))
        s, r = transition(tr, j, t, s, a)
        record.append((x, legal, p, a, r))
    x, legal, p, a, r = [np.concatenate(a) for a in zip(*record, strict=True)]
    values = critic.predict(x).reshape(T, n)
    # Fixed scale for numerical conditioning only.
    adv = gae(r.reshape(T, n) / 50.0, values)
    critic.train(x, (adv + values).ravel())
    centered = (adv.ravel() - adv.mean()) / max(adv.std(), 1e-8)
    # E_old over actions reduces exactly to the sampled clipped loss with 1/p_old.
    i = np.arange(len(x))
    sampled = np.zeros_like(p)
    sampled[i, a] = centered / np.maximum(p[i, a], 1e-30)
    return actor._optimize(x, legal, p, sampled, 6, 256, 0.003, 0.2, 0.006, 0.025, float(adv.std()))
