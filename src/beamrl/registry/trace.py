"""Shared positional wire format, also validated by the browser."""

from typing import Literal

from pydantic import BaseModel, Field

COLUMNS = [
    "x_m",
    "y_m",
    "beam",
    "oracle_beam",
    "snr_db",
    "throughput_mbps",
    "effective_se",
    "blockage_db",
    "action",
    "measurement_s",
    "switching_s",
]


class Trace(BaseModel):
    source: Literal["synthetic"] = "synthetic"
    mode: Literal["computed", "replay"]
    scenario: str
    policy: str
    seed: int
    dt: float
    rsu: tuple[float, float]
    frames: list[tuple[float, float, int, int, float, float, float, float, int, float, float]] = (
        Field(min_length=1, max_length=400)
    )


def frame(row):
    return [round(row[k], 6) for k in COLUMNS]
