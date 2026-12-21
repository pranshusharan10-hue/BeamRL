"""Type contract for future recorded replay. No dataset schema or loader is assumed."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from beamrl.config import Point


@dataclass(frozen=True)
class RecordedFrame:
    time_s: float
    position_m: Point
    power_dbm: np.ndarray
    available: np.ndarray

    def sample(self, requested: np.ndarray) -> np.ndarray:
        """Intersect recorded availability with the receiver's paid measurement request."""
        if (
            self.available.dtype != bool
            or requested.dtype != bool
            or self.power_dbm.ndim != 1
            or self.power_dbm.shape != self.available.shape
            or requested.shape != self.available.shape
        ):
            raise ValueError("expected a power vector and two matching boolean masks")
        return np.where(requested & self.available, self.power_dbm, np.nan)


class RecordedTrajectory(Protocol):
    scenario_id: str
    trajectory_id: str
    partition: Literal["train", "validation", "test"]

    def frames(self) -> Iterator[RecordedFrame]:
        """Yield chronological frames, with documented units and beam ordering."""
        ...
