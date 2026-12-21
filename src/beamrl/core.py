"""Shared physical units and independent sources of randomness."""

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

C_MPS = 299_792_458.0


def mps(kmh: float) -> float:
    return kmh / 3.6


def linear(db):
    return np.power(10.0, np.asarray(db) / 10)


def decibels(ratio):
    """Finite reporting floor for exact nulls."""
    return 10 * np.log10(np.maximum(ratio, 1e-30))


def watts(dbm):
    return linear(np.asarray(dbm) - 30)


def dbm(power_w):
    return decibels(power_w) + 30


@dataclass(frozen=True)
class Streams:
    road: Generator
    channel: Generator
    shadow: Generator
    blockage: Generator
    gps: Generator
    pilot: Generator
    feedback: Generator

    @classmethod
    def from_seed(cls, seed: int) -> "Streams":
        return cls(
            *(np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(7))
        )
