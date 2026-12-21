"""Observation-only motion guard for noisy or implausible DQN proposals."""

import numpy as np

from beamrl.rl.policies import Agent, MotionFilter, Public, direction, target


class Hybrid:
    def __init__(self, base: Agent, public: Public, variant="hybrid"):
        self.base = base
        self.public = public
        self.name = variant
        self.reset()

    def reset(self):
        self.base.reset()
        self.motion = MotionFilter(self.public)
        self.scan = -10
        self.reason = "reset"
        self.raw = 0

    def __call__(self, obs, step):
        s = self.public.read(obs)
        n = self.public.beams
        self.raw = 0 if self.name == "rules_only" else self.base(obs, step)
        xy, sigma = self.motion.update(s.xy)
        candidate = direction(xy, n)
        confident = self.name != "no_motion" and n * sigma / (2 * max(1, np.linalg.norm(xy))) < 0.7
        distance = abs(candidate - s.beam)
        recent = step - self.scan < 5
        weak = s.last < 10
        repeated = s.observed[-2] and s.history[-2] < 10
        action = self.raw
        reason = "network" if self.name != "rules_only" else "hold"
        if not step:
            action, reason = n + 2, "acquire"
        elif self.name != "no_recovery" and weak:
            if repeated and not recent:
                action, reason = n + 2, "reacquire"
            elif confident and distance >= 2:
                action, reason = candidate + 1, "motion_recover"
            else:
                action, reason = n + 1, "local_recover"
        elif self.name != "no_probing" and (not s.fresh or s.trend < -5):
            action, reason = n + 1, "decline"
        elif confident and distance > 0 and (s.last < 16 or s.trend < -2):
            action, reason = target(candidate, s.beam), "motion"
        elif s.last >= 16 and s.trend >= -2:
            action, reason = 0, "stable"
        elif self.name != "no_probing" and (
            action == n + 2 or (confident and 0 < action <= n and abs(action - 1 - candidate) > 2)
        ):
            action, reason = n + 1, "prefer_local"
        if action == n + 2:
            self.scan = step
        self.reason = reason
        return action
