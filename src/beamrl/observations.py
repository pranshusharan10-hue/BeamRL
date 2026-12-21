"""Causal receiver memory. No channel snapshots or future samples enter this module."""

import numpy as np
from numpy.random import Generator

from beamrl.config import Scenario


def layout(config: Scenario) -> dict[str, slice]:
    h = config.sensors.history
    widths = dict(
        active=1,
        history=2 * h,
        measurements=3 * config.radio.beams,
        signal=2 * h,
        position=2,
        velocity=2,
        trend=1,
    )
    start = 0
    result = {}
    for key in config.sensors.features:
        result[key] = slice(start, start + widths[key])
        start += widths[key]
    return result


class Receiver:
    def __init__(self, config: Scenario, xy: np.ndarray, gps: Generator):
        self.config = config
        self.gps = gps
        n = config.radio.beams
        self.active = config.control.initial_beam
        if self.active is None:
            self.active = n // 2
        self.values = np.zeros(n)
        self.last = np.full(n, -1)
        self.beams = np.zeros(config.sensors.history)
        self.selected = np.zeros_like(self.beams)
        self.signal = np.zeros_like(self.beams)
        self.valid = np.zeros_like(self.beams)
        self.xy = self.locate(xy)
        self.velocity = np.zeros(2)

    def locate(self, xy: np.ndarray) -> np.ndarray:
        return xy + self.gps.normal(0, self.config.sensors.gps_std_m, 2)

    def update(
        self,
        t: int,
        beam: int,
        indices: np.ndarray,
        measured: np.ndarray,
        feedback: float | None,
        next_xy: np.ndarray,
    ) -> None:
        self.active = beam
        self.values[indices] = measured
        self.last[indices] = t
        if feedback is not None:
            self.values[beam] = feedback
            self.last[beam] = t
        for history in (self.beams, self.selected, self.signal, self.valid):
            history[:-1] = history[1:]
        self.beams[-1] = beam / (self.config.radio.beams - 1)
        self.selected[-1] = 1
        self.valid[-1] = feedback is not None
        self.signal[-1] = 0 if feedback is None else feedback / 60
        position = self.locate(next_xy)
        estimate = (position - self.xy) / self.config.dt_s
        self.velocity = 0.8 * self.velocity + 0.2 * estimate
        self.xy = position

    def observe(self, t: int) -> np.ndarray:
        limit = self.config.sensors.age_limit
        age = t - self.last
        mask = (self.last >= 0) & (age <= limit)
        trend = (self.signal[-1] - self.signal[-2]) if self.valid[-2:].all() else 0
        fields = {
            "active": [self.active / (self.config.radio.beams - 1)],
            "history": np.concatenate([self.beams, self.selected]),
            "measurements": np.concatenate(
                [np.where(mask, self.values / 60, 0), mask, np.where(mask, age / limit, 1)]
            ),
            "signal": np.concatenate([self.signal, self.valid]),
            "position": (self.xy - self.config.road.rsu_m) / 250,
            "velocity": self.velocity / 60,
            "trend": [trend],
        }
        vector = np.concatenate([fields[key] for key in self.config.sensors.features])
        return np.clip(vector, -1, 1).astype(np.float32)
