"""Observation-only policies. No policy receives an environment or route specification."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.linalg import solve

from beamrl.baselines import reference
from beamrl.config import Scenario
from beamrl.observations import layout


@dataclass(frozen=True)
class Public:
    beams: int
    dt: float
    gps_std: float
    age_limit: int
    fields: dict[str, slice]

    @classmethod
    def from_config(cls, c: Scenario):
        fields = layout(c)
        required = {"active", "signal", "measurements", "position", "velocity", "trend"}
        if not required <= fields.keys():
            raise ValueError(f"tracker missing observation groups {required - fields.keys()}")
        return cls(c.radio.beams, c.dt_s, c.sensors.gps_std_m, c.sensors.age_limit, fields)

    def read(self, x: np.ndarray):
        def get(key):
            return x[self.fields[key]].astype(float)

        signal, valid = np.split(get("signal"), 2)
        values, mask, age = np.split(get("measurements"), 3)
        return State(
            round(get("active")[0] * (self.beams - 1)),
            get("position") * 250,
            get("velocity") * 60,
            values * 60,
            mask.astype(bool),
            np.rint(age * self.age_limit),
            signal * 60,
            valid.astype(bool),
            get("trend")[0] * 60,
        )


@dataclass(frozen=True)
class State:
    beam: int
    xy: np.ndarray
    velocity: np.ndarray
    snr: np.ndarray
    valid: np.ndarray
    age: np.ndarray
    history: np.ndarray
    observed: np.ndarray
    trend: float

    @property
    def last(self) -> float:
        return self.history[-1] if self.observed[-1] else -60

    @property
    def fresh(self) -> bool:
        return bool(self.valid[self.beam] and self.age[self.beam] <= 2)


class Agent(Protocol):
    name: str
    reason: str

    def reset(self) -> None: ...
    def __call__(self, obs: np.ndarray, step: int) -> int: ...


def direction(xy: np.ndarray, n: int) -> int:
    """Receiver position relative to the RSU, in the same world frame as the array."""
    u = -xy[0] / max(np.linalg.norm(xy), 1e-9)
    return int(np.clip(np.floor((u + 1) * n / 2), 0, n - 1))


def target(beam: int, current: int) -> int:
    return 0 if beam == current else beam + 1


def greedy(s: State, n: int) -> int:
    valid = s.valid & (s.age <= 8)
    if not valid.any():
        return n + 2
    scores = np.where(valid, s.snr - 1.5 * (s.age - 1), -np.inf)
    best = int(scores.argmax())
    if scores[best] < 1:
        return n + 2
    if scores[best] > scores[s.beam] + 2:
        return target(best, s.beam)
    if s.trend < -4 or s.last < 9 or valid.sum() < 2:
        return n + 1
    return 0


class MotionFilter:
    """Constant-velocity state, GPS innovations, independent white accelerations."""

    def __init__(self, p: Public, acceleration_std: float = 4):
        dt = p.dt
        self.f = np.eye(4)
        self.f[:2, 2:] = np.eye(2) * dt
        g = np.vstack([np.eye(2) * dt**2 / 2, np.eye(2) * dt])
        self.q = g @ g.T * acceleration_std**2
        self.r = np.eye(2) * max(0.01, p.gps_std) ** 2
        self.x = None
        self.cov = np.diag([self.r[0, 0], self.r[1, 1], 900, 900])

    def update(self, xy):
        if self.x is None:
            self.x = np.r_[xy, 0.0, 0.0]
        else:
            self.x = self.f @ self.x
            pred = self.f @ self.cov @ self.f.T + self.q
            gain = solve(pred[:2, :2] + self.r, pred[:2], assume_a="pos").T
            self.x += gain @ (xy - self.x[:2])
            residual = np.eye(4)
            residual[:, :2] -= gain
            self.cov = residual @ pred @ residual.T + gain @ self.r @ gain.T
        return self.x[:2], float(np.sqrt(np.trace(self.cov[:2, :2])))


class Classical:
    def __init__(
        self,
        name: str,
        public: Public,
        seed: int = 123,
        period: int = 10,
        uncertainty_m: float = 2,
        weak_db: float = 2,
    ):
        self.name, self.public, self.seed, self.period = name, public, seed, period
        self.uncertainty_m, self.weak_db = uncertainty_m, weak_db
        self.reset()

    def reset(self):
        self.reason = self.name
        self.filter = MotionFilter(self.public)
        if self.name not in ("geometry", "greedy", "kalman"):
            self.fn = reference(self.name, self.public.beams, self.seed, self.period)

    def __call__(self, obs, step):
        if self.name not in ("geometry", "greedy", "kalman"):
            return self.fn(obs, step)
        s = self.public.read(obs)
        n = self.public.beams
        if self.name == "greedy":
            return greedy(s, n)
        if self.name == "geometry":
            xy = s.xy + s.velocity * self.public.dt / 2
        else:
            xy, sigma = self.filter.update(s.xy)
            if step and s.last < self.weak_db:
                if s.observed[-2] and s.history[-2] < self.weak_db:
                    return n + 2
                return n + 1
            if sigma > self.uncertainty_m:
                return n + 2 if not step else n + 1
        return target(direction(xy, n), s.beam)


class Bandit:
    """Disjoint LinUCB on five receiver operations. Evaluation freezes all weights."""

    name = "bandit"
    arms = ("hold", "geometry", "greedy", "probe", "sweep")

    def __init__(self, public: Public, learning: bool = False, alpha: float = 2):
        self.public, self.learning, self.alpha = public, learning, alpha
        self.inverse = np.repeat(np.eye(9)[None], len(self.arms), axis=0)
        self.b = np.zeros((len(self.arms), 9))
        self.reset()

    def reset(self):
        self.pending = None
        self.reason = "reset"

    def __call__(self, obs, step):
        s = self.public.read(obs)
        n = self.public.beams
        candidate = direction(s.xy, n)
        x = np.array(
            [
                1.0,
                s.last / 30,
                s.trend / 30,
                s.valid.mean(),
                s.age[s.beam] / self.public.age_limit,
                abs(candidate - s.beam) / n,
                np.linalg.norm(s.velocity) / 60,
                float(s.last < 4),
                float(s.fresh),
            ]
        )
        projections = self.inverse @ x
        scores = (projections * self.b).sum(axis=1)
        if self.learning:
            scores += self.alpha * np.sqrt(np.maximum(projections @ x, 0))
        arm = int(scores.argmax())
        self.reason = self.arms[arm]
        if self.learning:
            self.pending = (arm, x, projections[arm])
        return (0, target(candidate, s.beam), greedy(s, n), n + 1, n + 2)[arm]

    def update(self, reward: float):
        if not self.learning or self.pending is None:
            raise ValueError("bandit needs a training action before updating")
        i, x, z = self.pending
        self.inverse[i] -= np.outer(z, z) / (1 + x @ z)
        self.b[i] += reward * x
        self.pending = None

    def save(self, path: Path):
        np.savez(path, inverse=self.inverse, b=self.b, beams=self.public.beams)

    @classmethod
    def load(cls, path: Path, public: Public):
        policy = cls(public)
        with np.load(path, allow_pickle=False) as data:
            if int(data["beams"]) != public.beams:
                raise ValueError("bandit codebook mismatch")
            policy.inverse, policy.b = data["inverse"], data["b"]
        return policy


class Learned:
    def __init__(self, name, model):
        self.model, self.name = model, name
        self.reset()

    def reset(self):
        self.reason = "network"

    def __call__(self, obs, step):
        return int(self.model.predict(obs, deterministic=True)[0])


@dataclass(frozen=True)
class Rules:
    weak_db: float = 6
    decline_db: float = 6
    stable_db: float = 16
    max_age: int = 4
    cooldown: int = 4
    recovery: bool = True


class Adaptive:
    """Measured signal and scan-age guardrails around a frozen network."""

    def __init__(self, base: Agent, public: Public, rules: Rules):
        self.base, self.public, self.rules = base, public, rules
        self.name = "adaptive" if rules.recovery else "no_recovery"
        self.reset()

    def reset(self):
        self.base.reset()
        self.last_sweep = -100
        self.reason = "reset"
        self.raw = 0

    def __call__(self, obs, step):
        s = self.public.read(obs)
        r = self.rules
        n = self.public.beams
        self.raw = self.base(obs, step)
        action = self.raw
        reason = "network"
        recent = step - self.last_sweep < r.cooldown
        if not step:
            action, reason = n + 2, "acquire"
        elif not s.valid[s.beam] or s.age[s.beam] > r.max_age:
            action, reason = n + 1, "stale"
        elif r.recovery and (s.last < r.weak_db or s.trend < -r.decline_db):
            repeated = s.observed[-2] and s.history[-2] < r.weak_db and s.last < r.weak_db
            if repeated and not recent:
                action, reason = n + 2, "persistent_loss"
            else:
                action, reason = n + 1, "degradation"
        elif s.last >= r.stable_db and s.trend >= -2 and action != 0:
            action, reason = 0, "stable"
        elif recent and action == n + 2:
            action, reason = n + 1, "cooldown"
        if action == n + 2:
            self.last_sweep = step
        self.reason = reason
        return action


class OfflineOracle:
    """Privileged, two-pass reference only. Receives labels from a separate replay."""

    name = "oracle"
    reason = "privileged"

    def __init__(self, labels: tuple[int, ...]):
        self.labels = labels

    def reset(self):
        pass

    def __call__(self, obs, step):
        return self.labels[step] + 1
