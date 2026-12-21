"""Single-interval scan, handover and data accounting."""

from dataclasses import dataclass
from math import floor, log1p

import numpy as np
from numpy.random import Generator

from beamrl.config import Scenario
from beamrl.core import linear


@dataclass(frozen=True)
class Budget:
    beam: int
    switched: bool
    pilot_count: int
    measurement_s: float
    switching_s: float
    data_fraction: float


@dataclass(frozen=True)
class Reward:
    raw_se: float
    effective_se: float
    outage: bool
    penalty: float

    @property
    def value(self) -> float:
        return self.effective_se - self.penalty


def score(snr_db: float, fraction: float, config: Scenario) -> Reward:
    raw = log1p(linear(snr_db)) / np.log(2.0)
    outage = bool(snr_db < config.control.outage_db)
    penalty = config.control.outage_penalty if outage else 0.0
    return Reward(float(raw), float(raw * fraction), outage, penalty)


def decide(
    config: Scenario, active: int, action: int, snr_db: np.ndarray, rng: Generator
) -> tuple[Budget, np.ndarray, np.ndarray]:
    """Measure only completed pilots. Never carry work into a future snapshot."""
    n = config.radio.beams
    ctl = config.control
    dt = config.dt_s
    candidates = np.empty(0, dtype=int)
    target = active
    if action == n + 1:
        candidates = np.arange(
            max(0, active - ctl.probe_radius), min(n, active + ctl.probe_radius + 1)
        )
        candidates = candidates[np.argsort(abs(candidates - active), kind="stable")]
    elif action == n + 2:
        candidates = np.arange(n)
    elif 1 <= action <= n:
        target = action - 1
    elif action != 0:
        raise ValueError(f"invalid beam action {action}")

    used = min(dt, len(candidates) * ctl.pilot_s)
    if ctl.pilot_s and used == dt:
        candidates = candidates[: floor(dt / ctl.pilot_s + 1e-12)]
    measured = snr_db[candidates] + rng.normal(0, config.sensors.snr_std_db, len(candidates))
    if len(candidates):
        target = int(candidates[measured.argmax()])
    switched = bool(target != active and used + ctl.switch_s <= dt * (1 + 1e-12))
    delay = min(dt - used, ctl.switch_s) if switched else 0.0
    fraction = max(0.0, (dt - used - delay) / dt)
    if fraction < 1e-12:
        fraction = 0.0
    budget = Budget(
        target if switched else active, switched, len(candidates), used, delay, fraction
    )
    return budget, candidates, measured
