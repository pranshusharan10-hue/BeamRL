"""Disjoint training, validation, historical replication and fresh synthetic evaluation."""

from beamrl.final.routes import cases
from beamrl.rl.settings import SPLITS, Route

FITS = (71, 83, 97, 109, 127)
# Fixed before evaluating the new policy. 4 geometries x 20 independent channel seeds.
NEW = (
    Route(
        id="follow-straight",
        preset="medium",
        x=-61,
        y=7,
        kmh=53,
        ghz=28,
        clusters=3,
        bend=0,
        gps=1,
        noise=1.5,
        probability=0,
        duration=12,
    ),
    Route(
        id="follow-turn",
        preset="random",
        x=-90,
        y=-8,
        kmh=81,
        ghz=28,
        clusters=5,
        bend=-0.0035,
        gps=2.5,
        noise=3,
        probability=0.011,
        duration=18,
    ),
    Route(
        id="follow-shield",
        preset="blockage",
        x=-99,
        y=3,
        kmh=90,
        ghz=28,
        clusters=4,
        bend=0,
        gps=1.5,
        noise=2,
        probability=0,
        duration=18,
    ),
    Route(
        id="follow-fast",
        preset="high",
        x=-134,
        y=-10,
        kmh=123,
        ghz=60,
        clusters=4,
        bend=0.0015,
        gps=2,
        noise=2.5,
        probability=0.009,
        duration=24,
    ),
)
T = 400
EPISODES = 20


def episodes(split):
    if split == "train":
        for i in range(144):
            yield SPLITS.training_case(8000 + i, True, False)
    elif split == "validation":
        for i, r in enumerate(SPLITS.validation):
            for j in range(8):
                yield r.id, r.config(), 210000 + i * 8 + j
    elif split == "history":
        for r, seed in cases():
            yield r.id, r.config(), seed
    elif split == "fresh":
        for i, r in enumerate(NEW):
            for j in range(20):
                yield r.id, r.config(), 610000 + 20 * i + j
    else:
        raise ValueError(split)
