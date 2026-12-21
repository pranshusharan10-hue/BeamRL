"""A causal proposal shared by a learned four-choice controller and a rules ablation."""

import numpy as np

from beamrl.rl.policies import MotionFilter, Public, direction


class Proposal:
    def __init__(self, public: Public):
        self.p = public
        self.filter = MotionFilter(public)

    def encode(self, obs):
        s = self.p.read(obs)
        n = self.p.beams
        xy, sigma = self.filter.update(s.xy)
        motion = direction(xy, n)
        uncertainty = n * sigma / (2 * max(np.linalg.norm(xy), 1))
        valid = s.valid & (s.age <= 4)
        scores = np.where(valid, s.snr - 2 * s.age, -np.inf)
        best = int(scores.argmax())
        use_cache = valid.any() and scores[best] > max(8, scores[s.beam] + 3)
        candidate = best if use_cache else motion
        self.actions = (0, candidate + 1, n + 1, n + 2)
        features = [
            s.last / 30,
            s.trend / 10,
            s.fresh,
            s.observed[-2],
            s.history[-2] / 30,
            (candidate - s.beam) / 4,
            abs(candidate - s.beam) / 4,
            candidate == s.beam,
            uncertainty,
            valid[candidate],
            s.snr[candidate] / 30 if valid[candidate] else 0,
            np.linalg.norm(s.velocity) / 40,
        ]
        return np.clip(features, -1, 1).astype(np.float32)


def rules(x):
    if not x[2]:
        return 3
    if x[0] < 0.2:
        return 3 if x[3] and x[4] < 0.2 else 2
    if not x[7] and x[8] < 0.7:
        return 1
    if x[0] < 0.5 or x[1] < -0.4:
        return 2
    return 0


class Candidate:
    def __init__(self, p: Public, predict=None):
        self.predict = predict
        self.public = p
        self.name = "candidate" if predict else "matched"
        self.reset()

    def reset(self):
        self.encoder = Proposal(self.public)
        self.reason = "reset"
        self.choice = 0

    def __call__(self, obs, step):
        x = self.encoder.encode(obs)
        self.choice = int(self.predict(x) if self.predict else rules(x))
        self.reason = ("hold", "candidate", "probe", "sweep")[self.choice]
        return self.encoder.actions[self.choice]
