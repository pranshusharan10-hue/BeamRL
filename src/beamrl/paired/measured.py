"""Separate measured-power experiment. No geometry or weights from the synthetic array."""

import json
from pathlib import Path

import numpy as np

from beamrl.paired.actor import PairedPPO, branch_returns, sample
from beamrl.paired.protocol import FITS
from beamrl.research.data import DT, PARTS, ingest
from beamrl.research.replay import Replay

# Operations 0 hold, 1 local probe, 2 full sweep. Cumulative pilot cap on every prefix.
OPS = (0, 65, 66)
D = 14


def start(n):
    s = np.zeros((n, 9))
    s[:, 0] = 32
    return s


def inputs(s, t):
    beam, bank, last, older, anchor, floor, age, prev, offset = s.T
    funds = bank + 64 * (t % 5 == 0)
    valid = np.stack([np.ones(len(s), bool), funds >= 5, funds >= 64], axis=1)
    valid[t == 0, :2] = False
    eps = 1e-9

    def ratio(a, b):
        return np.log((a + eps) / (b + eps))

    x = np.stack(
        [
            ratio(last, anchor),
            ratio(last, older),
            ratio(last, floor),
            ratio(anchor, floor),
            age / 8,
            funds / 64,
            (t % 5) / 4,
            prev == 1,
            prev == 2,
            np.abs(offset) / 4,
            offset / 4,
            np.minimum(beam, 63 - beam) / 16,
            last < 0.6 * anchor,
            last < 0.9 * older,
        ],
        axis=1,
    )
    return np.clip(x, -3, 3), valid


def update(s, t, a, beam, cost, reading, base):
    return np.stack(
        [
            beam,
            s[:, 1] + 64 * (t % 5 == 0) - cost,
            reading,
            s[:, 2],
            np.where(a == 2, reading, s[:, 4]),
            np.where(a == 2, base, s[:, 5]),
            np.where(a == 2, 1, s[:, 6] + 1),
            a,
            beam - s[:, 0],
        ],
        axis=1,
    )


def scalar_policy(state, t, actor):
    x, valid = inputs(state, np.array([t]))
    if isinstance(actor, int):
        # A fixed sweep cadence with local probes whenever affordable.
        if valid[0, 2] and t % actor == 0:
            return 2
        return int(valid[0, 1])
    return int(actor.act(x, valid)[0])


def replay(track, median, actor):
    """Only the paid feedback in the returned observation enters the policy."""
    env = Replay([track], median)
    obs, _ = env.reset(seed=0)
    s = start(1)
    rows = []
    for t in range(len(track.rows)):
        a = scalar_policy(s, t, actor)
        obs, rew, _, _, info = env.step(OPS[a])
        feedback = obs[env.layout["signal"]][4]
        active = int(np.rint(obs[env.layout["active"]][0] * 63))
        reading = np.expm1(6 * float(feedback))
        base = 0.0
        if a == 2:
            measured = obs[env.layout["measurements"]][:64].astype(float)
            base = np.median(np.expm1(6 * measured))
        s = update(
            s,
            np.array([t]),
            np.array([a]),
            np.array([active]),
            np.array([info["pilot_count"]]),
            np.array([reading]),
            np.array([base]),
        )
        if s[0, 1] < 0:
            raise RuntimeError("Pilot cap exceeded")
        d = env.diagnostics()
        rows.append(
            [
                d.selected / d.maximum,
                info["beam"] == d.best,
                info["measurement_s"] / DT,
                info["switching_s"] / DT,
                rew,
                info["switched"],
            ]
        )
    return np.array(rows)


def transitions(s, t, a, p):
    b = s[:, 0].astype(int)
    target = b.copy()
    cost = np.zeros(len(s), int)
    base = np.zeros(len(s))
    scan = a == 2
    target[scan] = p[scan].argmax(1)
    cost[scan] = 64
    base[scan] = np.median(p[scan], axis=1)
    r = np.where(a == 1)[0]
    near = b[r, None] + np.array([0, -1, 1, -2, 2])
    valid = (near >= 0) & (near < 64)
    values = np.where(valid, p[r[:, None], near.clip(0, 63)], -np.inf)
    target[r] = near[np.arange(len(r)), values.argmax(1)]
    cost[r] = valid.sum(1)
    signal = p[np.arange(len(s)), target]
    utility = np.clip(np.log1p(signal) / 6, 0, 1)
    reward = utility * (1 - (0.0002 * cost + 0.0005 * (target != b)) / DT)
    successor = update(s, t, a, target, cost, signal, base)
    return successor, reward, target


class ReplayBatch:
    def __init__(self, tracks, median, split):
        if split not in ("train", "validation") or any(
            z.scenario not in PARTS[split] for z in tracks
        ):
            raise ValueError("Only training and validation tracks allowed here")
        self.split = split
        self.length = np.array([len(z.rows) for z in tracks])
        self.p = np.zeros((len(tracks), self.length.max(), 64))
        for i, z in enumerate(tracks):
            self.p[i, : len(z.rows)] = z.power / median

    def run(self, actor, rng=None):
        if rng is not None and self.split != "train":
            raise ValueError("No validation rollouts for training")
        s = start(len(self.length))
        samples = []
        ret = []
        for t in range(self.p.shape[1]):
            i = np.flatnonzero(self.length > t)
            times = np.full(len(i), t)
            x, mask = inputs(s[i], times)
            if isinstance(actor, int):
                actions = np.where(mask[:, 2] & (t % actor == 0), 2, mask[:, 1].astype(int))
            elif rng is None:
                actions = actor.act(x, mask)
            else:
                actions = sample(actor.probabilities(x, mask), rng.random(len(i)))
                decision = mask.sum(1) > 1
                if decision.any():
                    samples.append(
                        (s[i][decision], times[decision], i[decision], x[decision], mask[decision])
                    )
            p = self.p[i, t]
            s[i], _, b = transitions(s[i], times, actions, p)
            ret.extend(p[np.arange(len(i)), b] / p.max(1))
        if rng is None:
            return float(np.mean(ret))
        states, times, idx, x, mask = [np.concatenate(a) for a in zip(*samples, strict=True)]

        def advance(row, state, a, k):
            i, t = idx[row], times[row] + k
            new, r, _ = transitions(states[row] if k == 0 else state, t, a, self.p[i, t])
            return new, r, t + 1 == self.length[i]

        def observe(row, state, k):
            return inputs(state, times[row] + k)

        q = branch_returns(
            mask, advance, observe, actor.probabilities, rng.random((5, len(x))), 0.94
        )
        return x, mask, q


def train(args):
    seed, trainset, val = args
    rng = np.random.default_rng([seed, 23])
    actor = PairedPPO(D, 3, seed, width=32, prior=[-0.7, 0.7, 0.0])
    best = -1
    curve = []
    for i in range(36):
        actor.update(*trainset.run(actor, rng), epochs=4, entropy=0.01)
        if (i + 1) % 6 == 0:
            value = val.run(actor)
            curve.append(value)
            if value > best:
                best = value
                saved = [w.copy() for w in actor.weights]
    return saved, curve


def fit_models(jobs):
    from concurrent.futures import ProcessPoolExecutor

    a, info = ingest()
    med = info["training_median"]
    trainset = ReplayBatch(a["train"], med, "train")
    val = ReplayBatch(a["validation"], med, "validation")
    grid = {period: val.run(period) for period in [5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 100000]}
    tuned = max(grid, key=grid.get)
    with ProcessPoolExecutor(jobs) as pool:
        fits = list(pool.map(train, [(seed, trainset, val) for seed in FITS]))
    print("Validation retention", grid, tuned, [max(v) for w, v in fits], flush=True)
    return med, grid, tuned, fits


def measure(args):
    tracks, median, actor = args
    return np.concatenate([replay(z, median, actor) for z in tracks])


def stats(a):
    return dict(
        zip(
            ["retention", "top1", "scan", "switch", "utility", "switched"],
            a.reshape(-1, 6).mean(0).tolist(),
            strict=True,
        )
    )


def compute(median, grid, tuned, fits, out, jobs):
    from concurrent.futures import ProcessPoolExecutor

    from beamrl.final.external import external

    parts, _ = ingest()
    actors = []
    for seed, (w, _curve) in zip(FITS, fits, strict=True):
        actor = PairedPPO(D, 3, seed, width=32)
        actor.weights = w
        actors.append(actor)
    result = dict(validation_grid=grid, tuned=tuned, curves=[v for w, v in fits], fits=FITS)
    for name, tracks in [("external", external()[0]), ("followup", parts["test"])]:
        with ProcessPoolExecutor(jobs) as pool:
            values = np.stack(
                list(
                    pool.map(
                        measure, [(tracks, median, a) for a in [5, tuned, 100000, *actors, *grid]]
                    )
                )
            )
        schedules = values[3 + len(FITS) :]
        values = values[: 3 + len(FITS)]
        # Reconcile the unchanged hold comparator on both previously used groups.
        prev = json.loads(Path("frontend/public/release/report.json").read_text())["replay"][name][
            "anchor"
        ]
        for k in ["top1", "retention", "scan"]:
            np.testing.assert_allclose(stats(values[0])[k], prev[k], rtol=0, atol=1e-10)
        # Stratified source-sequence bootstrap. Keep fragments of each sequence together.
        tags = np.array([(t.scenario, t.seq) for t in tracks for _ in t.rows])
        delta = values[3:, :, 0] - values[0, :, 0]
        rng = np.random.default_rng(912)
        numerator = np.zeros((10000, len(FITS)))
        denominator = np.zeros(10000)
        for sc in np.unique(tags[:, 0]):
            own = tags[:, 0] == sc
            _, idx, cnt = np.unique(tags[own, 1], return_inverse=True, return_counts=True)
            draws = rng.multinomial(len(cnt), np.full(len(cnt), 1 / len(cnt)), size=10000)
            sums = np.stack([np.bincount(idx, weights=d[own]) for d in delta])
            numerator += draws @ sums.T
            denominator += draws @ cnt
        weights = rng.multinomial(len(FITS), np.full(len(FITS), 1 / len(FITS)), size=10000) / len(
            FITS
        )
        ci = np.quantile((weights * numerator).sum(1) / denominator, [0.025, 0.975])
        result[name] = dict(
            schedules={str(k): stats(v) for k, v in zip(grid, schedules, strict=True)},
            samples=len(tags),
            tracks=len(tracks),
            anchor=stats(values[0]),
            tuned=stats(values[1]),
            local=stats(values[2]),
            paired=stats(values[3:]),
            per_fit=[stats(a) for a in values[3:]],
            delta_retention=float(delta.mean()),
            ci95=ci.tolist(),
        )
        print(name, result[name], flush=True)
    Path(out).write_text(json.dumps(result, indent=2))


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a new output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    compute(*fit_models(args.jobs), args.out, args.jobs)


if __name__ == "__main__":
    main()
