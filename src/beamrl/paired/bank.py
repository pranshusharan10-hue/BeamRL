"""Generate fixed exogenous traces for fast paired rollouts. No model input files."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from beamrl.paired.physical import cache_one
from beamrl.paired.protocol import episodes


class Bank:
    def __init__(self, arrays):
        self.gps, self.snr, self.pilots, self.feedback = arrays
        self.n = len(self.gps)
        self.labels = self.snr.argmax(2)

    @classmethod
    def load(cls, folder, split):
        with np.load(Path(folder) / f"{split}.npz", allow_pickle=False) as data:
            return cls([data[f"arr_{i}"] for i in range(4)])


def build(folder, split, jobs):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        traces = list(pool.map(cache_one, episodes(split)))
    arrays = [np.stack(a) for a in zip(*traces, strict=True)]
    np.savez(folder / f"{split}.npz", *arrays)
    print("Generated", split, len(traces), flush=True)
