"""Planar kinematics with piecewise constant curvature and tangential acceleration."""

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from beamrl.config import Point, Scenario
from beamrl.core import mps


@dataclass(frozen=True)
class Pose:
    xy: np.ndarray
    heading_rad: float
    speed_mps: float

    @property
    def velocity(self) -> np.ndarray:
        return self.speed_mps * np.array([np.cos(self.heading_rad), np.sin(self.heading_rad)])

    def geometry(self, target: Point) -> tuple[float, float]:
        delta = target - self.xy
        return float(np.linalg.norm(delta)), float(np.arctan2(delta[1], delta[0]))


def trajectory(config: Scenario, rng: Generator) -> list[Pose]:
    """Include the endpoint after the final decision."""
    road = config.road
    xy = road.start_m + rng.uniform(-1, 1, size=2) * road.start_jitter_m
    speed = mps(road.speed_kmh + rng.uniform(-1, 1) * road.speed_jitter_kmh)
    heading = np.deg2rad(road.heading_deg)
    poses = [Pose(xy, heading, speed)]
    for part in road.segments:
        dv = part.acceleration_mps2 * config.dt_s
        for _ in range(part.steps):
            distance = (speed + dv / 2) * config.dt_s
            turn = distance * part.curvature_per_m
            mid = heading + turn / 2
            chord = distance * np.sinc(turn / (2 * np.pi))
            xy = xy + chord * np.array([np.cos(mid), np.sin(mid)])
            heading += turn
            speed = max(0, speed + dv)
            poses.append(Pose(xy, heading, speed))
    return poses
