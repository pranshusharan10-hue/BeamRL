"""NumPy reference for a discrete all-action, truncated-rollout PPO variant.

No simulator dependency. Only supply observations and legal masks to the actor.
Regenerate Q targets under a frozen snapshot of this actor before every update.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _check(x, legal):
    if (
        x.ndim != 2
        or legal.ndim != 2
        or len(legal) != len(x)
        or legal.dtype != np.bool_
        or not legal.any(1).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite [N,F] observations and nonempty boolean [N,A] masks")


def _forward(weights, x, legal):
    w, b, v, c = weights
    hidden = np.tanh(x @ w + b)
    logits = np.where(legal, hidden @ v + c, -np.inf)
    p = np.exp(logits - logits.max(1, keepdims=True))
    return hidden, p / p.sum(1, keepdims=True)


def sample(p, uniform):
    """Common random numbers can be shared across branches."""
    cdf = p.cumsum(axis=1)
    cdf /= cdf[:, -1:]
    return (uniform[:, None] >= cdf).sum(1).clip(max=p.shape[1] - 1)


def loss_gradient(weights, x, legal, old, advantage, clip, entropy):
    """Negative expected clipped surrogate, with an optional entropy bonus."""
    h, p = _forward(weights, x, legal)
    ratio = p / np.maximum(old, 1e-30)
    gains = np.minimum(ratio * advantage, np.clip(ratio, 1 - clip, 1 + clip) * advantage)
    logp = np.log(np.maximum(p, 1e-30))
    loss = -(old * gains - entropy * p * logp).sum() / len(x)
    active = np.where(advantage >= 0, ratio <= 1 + clip, ratio >= 1 - clip)
    dp = -np.where(active & legal, advantage, 0.0) + entropy * (logp + 1)
    dz = p * (dp - (dp * p).sum(1, keepdims=True)) / len(x)
    dh = (dz @ weights[2].T) * (1 - h * h)
    return loss, [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]


class PairedPPO:
    """Actor only. A simulator supplies paired MC returns, not a learned critic."""

    def __init__(self, features, actions, seed, width=48, prior=None):
        self.rng = np.random.default_rng(seed)
        self.weights = [
            self.rng.normal(size=(features, width)) / np.sqrt(features),
            np.zeros(width),
            self.rng.normal(size=(width, actions)) * 0.015,
            np.zeros(actions) if prior is None else np.array(prior, dtype=float),
        ]
        if self.weights[-1].shape != (actions,):
            raise ValueError("Incorrect prior shape")
        self.m = [np.zeros_like(w) for w in self.weights]
        self.v = [np.zeros_like(w) for w in self.weights]
        self.step = 0

    def probabilities(self, x, legal):
        _check(x, legal)
        if legal.shape[1] != len(self.weights[-1]):
            raise ValueError("Incorrect number of actions")
        return _forward(self.weights, x, legal)[1]

    def act(self, x, legal):
        return self.probabilities(x, legal).argmax(axis=1)

    def update(
        self, x, legal, q, epochs=5, batch=256, lr=0.003, clip=0.2, entropy=0.003, max_kl=0.025
    ):
        """q[i,a] = short return for a then the frozen policy, on training trace i.
        Missing returns are allowed for masked actions only. Do not reuse batches.
        """
        old = self.probabilities(x, legal)
        if q.shape != old.shape or not np.isfinite(q[legal]).all() or not len(q):
            raise ValueError("Each legal action needs a paired finite return")
        q = np.where(legal, q, 0.0)
        adv = q - (old * q).sum(1, keepdims=True)
        rms = np.sqrt(np.mean((old * adv**2).sum(1)))
        adv /= max(rms, 1e-8)
        return self._optimize(x, legal, old, adv, epochs, batch, lr, clip, entropy, max_kl, rms)

    def _optimize(self, x, legal, old, adv, epochs, batch, lr, clip, entropy, max_kl, rms):
        for epoch in range(epochs):
            completed = epoch + 1
            order = self.rng.permutation(len(x))
            for offset in range(0, len(order), batch):
                i = order[offset : offset + batch]
                loss, gradient = loss_gradient(
                    self.weights, x[i], legal[i], old[i], adv[i], clip, entropy
                )
                self.step += 1
                scale = min(1.0, 0.5 / max(1e-12, np.sqrt(sum((g * g).sum() for g in gradient))))
                for w, m, v, g in zip(self.weights, self.m, self.v, gradient, strict=True):
                    g *= scale
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g * g
                    w -= (
                        lr
                        * (m / (1 - 0.9**self.step))
                        / (np.sqrt(v / (1 - 0.999**self.step)) + 1e-8)
                    )
            new = self.probabilities(x, legal)
            kl = np.mean((old * np.log(np.maximum(old, 1e-30) / np.maximum(new, 1e-30))).sum(1))
            if kl > max_kl:
                break
        return dict(advantage_rms=float(rms), kl=float(kl), epochs=completed)

    def save(self, path):
        """Inference weights only, not an optimizer checkpoint."""
        np.savez(Path(path), **dict(zip(("w", "b", "v", "c"), self.weights, strict=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            w, b, v, c = [f[k] for k in ("w", "b", "v", "c")]
        agent = cls(w.shape[0], v.shape[1], 0, len(b))
        agent.weights = [w, b, v, c]
        return agent


def branch_returns(legal, advance, observe, probabilities, uniforms, gamma=0.98):
    """Generic batched adapter for same-trace branching, used by the example.

    advance(row, state, action, offset) -> (new_state, reward, terminal).
    At offset zero use an independent copy of the actual predecision state for
    each row. Never share mutable histories. Pass a vector of original row IDs.
    observe(row, state, offset) returns only legal, causal features and masks.
    State must be a NumPy array indexable by active row. Do not cross boundaries.
    uniforms.shape == (horizon-1, N); all first actions share follow-up uniforms.
    """
    if (
        legal.ndim != 2
        or legal.dtype != np.bool_
        or not legal.any(1).all()
        or uniforms.ndim != 2
        or uniforms.shape[1] != len(legal)
        or not ((uniforms >= 0) & (uniforms < 1)).all()
        or not (0 <= gamma <= 1)
    ):
        raise ValueError("Invalid rollout arguments")
    row, first = np.nonzero(legal)
    action = first
    totals = np.zeros(legal.shape)
    state = None
    for k in range(len(uniforms) + 1):
        if k:
            x, valid = observe(row, state, k)
            action = sample(probabilities(x, valid), uniforms[k - 1, row])
        state, reward, done = advance(row, state, action, k)
        totals[row, first] += gamma**k * reward
        if k == len(uniforms) or done.all():
            break
        active = ~done
        row, first, state = row[active], first[active], state[active]
    return totals
