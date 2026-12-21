"""Reference policies have no environment or diagnostic handle."""

from collections.abc import Callable

import numpy as np

Policy = Callable[[np.ndarray, int], int]


def reference(name: str, beams: int, seed: int, period: int = 10) -> Policy:
    """Build a fresh policy per episode. Inputs are observation and decision index."""
    if period < 1:
        raise ValueError("sweep period must be positive")
    if name == "random":
        rng = np.random.default_rng(seed)
        return lambda obs, t: int(rng.integers(1, beams + 1))
    if name == "hold":
        return lambda obs, t: 0
    if name == "periodic":
        return lambda obs, t: beams + 2 if t % period == 0 else 0
    raise ValueError(f"unknown reference policy {name!r}")
