"""Vectorized release-specific transitions. Checked against the original scalar functions."""

import numpy as np

from beamrl.paired.actor import branch_returns, sample
from beamrl.paired.features import begin, features, primitives, recover
from beamrl.paired.protocol import T

LOCAL = np.array([0, -1, 1, -2, 2])
ALL = np.arange(64)
METRICS = (
    "mbps",
    "outage_pct",
    "scan_pct",
    "switch_pct",
    "alignment_pct",
    "reward",
    "steer_pct",
    "hold_pct",
    "probe_pct",
    "sweep_pct",
)


def transition(bank, i, t, s, a, stats=False):
    # Fixed 64 beams, radius 2, dt 20 ms, pilot 0.2 ms, switch 0.5 ms.
    old = s[:, 0].astype(int)
    consumed = s[:, 6].astype(int)
    t = np.broadcast_to(t, i.shape)
    beam = np.where(a == 0, np.floor(bank.gps[i, t, 0]).clip(0, 63).astype(int), old)
    used = np.zeros_like(i)
    for action, offsets in ((2, LOCAL), (3, ALL)):
        r = np.flatnonzero(a == action)
        if not len(r):
            continue
        candidates = old[r, None] + offsets if action == 2 else np.broadcast_to(ALL, (len(r), 64))
        valid = (candidates >= 0) & (candidates < 64)
        vi = np.maximum(valid.cumsum(1) - 1, 0)
        noise = bank.pilots[i[r, None], consumed[r, None] + vi]
        values = bank.snr[i[r, None], t[r, None], candidates.clip(0, 63)] + noise
        winners = np.where(valid, values, -np.inf).argmax(axis=1)
        beam[r] = candidates[np.arange(len(r)), winners]
        used[r] = valid.sum(1)
    snr = bank.snr[i, t, beam]
    data = np.clip((snr + bank.feedback[i, t]) / 60, -1, 1).astype(np.float32).astype(float) * 60
    switched = beam != old
    net = np.log1p(10.0 ** (snr / 10)) / np.log(2.0) * (1 - 0.01 * used - 0.025 * switched)
    reward = net - (snr < 0)
    ns = np.stack(
        [beam, data, s[:, 1], np.minimum(s[:, 3] + 1, 2), a, s[:, 4], consumed + used], axis=1
    )
    if not stats:
        return ns, reward
    metrics = np.stack(
        [
            net * 100,
            (snr < 0) * 100,
            used,
            switched * 100,
            (beam == bank.labels[i, t]) * 100,
            reward,
            *[(a == k) * 100 for k in range(4)],
        ],
        axis=1,
    )
    return ns, metrics


def gate(gps, s, params):
    """Classical comparators, including release Kalman when (2,2,-1)."""
    weak, uncertain, margin = params
    first = s[:, 3] == 0
    failed = (s[:, 1] < weak) & ~first
    repeated = (s[:, 2] < weak) & (s[:, 3] > 1)
    close = np.abs(np.floor(gps[:, 0]).clip(0, 63) - s[:, 0]) <= 2
    gap = np.abs(gps[:, 0] - np.rint(gps[:, 0]))
    near_boundary = (gap < margin * gps[:, 1]) & close & ~first
    a = np.where((gps[:, 4] > uncertain) | near_boundary, np.where(first, 3, 2), 0)
    return np.where(failed, np.where(repeated, 3, 2), a)


def roll(bank, actor, detail=False, recovery=None):
    ids = np.arange(bank.n)
    state = begin(bank.n)
    all_stats = []
    steps = []
    for t in range(T):
        gps = bank.gps[:, t]
        if isinstance(actor, tuple):
            a = gate(gps, state, actor)
        elif isinstance(actor, int):
            a = np.full(bank.n, actor)
        else:
            a = actor.act(*features(gps, state))
        if recovery is not None:
            a = recover(gps, state, a, recovery)
        ns, metrics = transition(bank, ids, t, state, a, True)
        all_stats.append(metrics)
        if detail:
            steps.append(np.column_stack([metrics[:, :6], primitives(gps, state, a), ns[:, 0]]))
        state = ns
    means = np.mean(all_stats, axis=0)
    return (means, np.stack(steps, axis=1)) if detail else means


def batch(bank, agent, rng, n, h, stride=4):
    i = rng.choice(bank.n, n, replace=False)
    state = begin(n)
    samples = []
    phase = rng.integers(stride)
    for t in range(T):
        x, mask = features(bank.gps[i, t], state)
        a = sample(agent.probabilities(x, mask), rng.random(n))
        if t % stride == phase:
            samples.append((state, np.full(n, t), i, x, mask))
        state, _ = transition(bank, i, t, state, a)
    states, times, ids, x, mask = [np.concatenate(b) for b in zip(*samples, strict=True)]

    def advance(row, state, a, k):
        if k == 0:
            state = states[row]
        t = times[row] + k
        future, r = transition(bank, ids[row], t, state, a)
        return future, r, t == T - 1

    def observe(row, state, k):
        return features(bank.gps[ids[row], times[row] + k], state)

    q = branch_returns(
        mask, advance, observe, agent.probabilities, rng.random((h - 1, len(x))), gamma=0.94
    )
    return x, mask, q, int((mask.sum(1) * np.minimum(T - times, h)).sum())
