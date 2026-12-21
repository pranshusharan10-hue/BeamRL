"""Experiment contracts and deterministic, disjoint routes."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, PositiveInt, model_validator

from beamrl.config import Scenario, Settings, load_scenario
from beamrl.observations import layout

ROOT = Path(__file__).parent
Algorithm = Literal["dqn", "ppo"]
Profile = Literal["smoke", "pilot", "research"]


class DQNSettings(Settings):
    learning_rate: float = Field(0.0005, gt=0)
    batch_size: PositiveInt = 64
    gamma: float = Field(0.98, ge=0, le=1)
    buffer_size: PositiveInt = 30000
    learning_starts: int = Field(500, ge=0)
    exploration_fraction: float = Field(0.4, gt=0, le=1)
    exploration_initial_eps: float = Field(1, ge=0, le=1)
    exploration_final_eps: float = Field(0.05, ge=0, le=1)
    train_freq: PositiveInt = 4
    gradient_steps: PositiveInt = 1
    target_update_interval: PositiveInt = 500


class PPOSettings(Settings):
    learning_rate: float = Field(0.0003, gt=0)
    batch_size: PositiveInt = 64
    gamma: float = Field(0.98, ge=0, le=1)
    n_steps: PositiveInt = 256
    n_epochs: PositiveInt = 4
    gae_lambda: float = Field(0.95, ge=0, le=1)
    ent_coef: float = Field(0.01, ge=0)
    vf_coef: float = Field(0.5, ge=0)
    clip_range: float = Field(0.2, gt=0)
    clip_range_vf: float | None = Field(None, gt=0)


class Training(Settings):
    algorithm: Algorithm
    reward_scale: float = Field(1, gt=0)
    profile: Profile = "pilot"
    seed: int = Field(7, ge=0, lt=2**31)
    layers: tuple[PositiveInt, ...] = Field((64, 64), min_length=1)
    dqn: DQNSettings = DQNSettings()
    ppo: PPOSettings = PPOSettings()
    workers: PositiveInt = 1
    steps: PositiveInt = 32768
    checkpoint: PositiveInt = 8192
    seconds: float = Field(900, gt=0)
    device: Literal["auto", "cpu", "cuda"] = "cpu"
    randomize: bool = True
    curriculum: bool = False

    @property
    def quantum(self) -> int:
        return self.workers * (self.ppo.n_steps if self.algorithm == "ppo" else self.dqn.train_freq)

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        if self.algorithm == "ppo" and (
            self.ppo.batch_size < 2 or self.quantum % self.ppo.batch_size
        ):
            raise ValueError("PPO batch_size must exceed one and divide workers * n_steps")
        if self.steps % self.quantum:
            raise ValueError(f"step budget must be a multiple of {self.quantum}")
        return self

    @classmethod
    def build(cls, algorithm: Algorithm, profile: Profile, **options):
        settings = {
            "smoke": dict(
                steps=128,
                checkpoint=64,
                seconds=120,
                dqn=dict(learning_starts=16, buffer_size=512, batch_size=16),
                ppo=dict(n_steps=32, batch_size=16, n_epochs=2),
            ),
            "pilot": dict(workers=2 if algorithm == "ppo" else 1),
            "research": dict(
                steps=500_736,
                checkpoint=50_176,
                seconds=7200,
                workers=4 if algorithm == "ppo" else 1,
            ),
        }[profile]
        for key, value in options.items():
            if value is not None:
                if isinstance(value, dict):
                    value = {**settings.get(key, {}), **value}
                settings[key] = value
        return cls(algorithm=algorithm, profile=profile, **settings)


class Route(Settings):
    id: str
    preset: str
    x: float
    y: float
    kmh: float
    ghz: float
    clusters: int
    bend: float
    gps: float
    noise: float
    probability: float
    duration: int

    def config(self, seed: int | None = None) -> Scenario:
        values = load_scenario(self.preset).model_dump()
        road = values["road"]
        road.update(
            start_m=(self.x, self.y), speed_kmh=self.kmh, start_jitter_m=0, speed_jitter_kmh=0
        )
        if self.bend:
            road["segments"] = [
                dict(steps=100, acceleration_mps2=1),
                dict(steps=180, curvature_per_m=self.bend),
                dict(steps=120, acceleration_mps2=-1),
            ]
        values["radio"].update(frequency_ghz=self.ghz, clusters=self.clusters)
        values["sensors"].update(gps_std_m=self.gps, snr_std_db=self.noise)
        values["blockage"].update(probability=self.probability, duration_steps=self.duration)
        if seed is not None:
            rng = np.random.default_rng([seed, 31])
            road.update(speed_jitter_kmh=8, start_m=(self.x + rng.uniform(-6, 6), self.y))
            values["radio"].update(shadow_std_db=rng.uniform(0, 5))
            values["sensors"].update(snr_std_db=rng.uniform(0.5, 4))
        return Scenario.model_validate(values)


def contract(config: Scenario) -> dict:
    return dict(
        beams=config.radio.beams,
        elements=config.radio.elements,
        spacing=config.radio.spacing_lambda,
        dt_s=config.dt_s,
        features=list(config.sensors.features),
        history=config.sensors.history,
        age_limit=config.sensors.age_limit,
        control=config.control.model_dump(),
        layout={k: [v.start, v.stop] for k, v in layout(config).items()},
        schema="synthetic-v1",
        actions=config.radio.beams + 3,
    )


class Splits(Settings):
    train: tuple[Route, ...]
    validation: tuple[Route, ...]
    test: tuple[Route, ...]
    train_base: PositiveInt
    validation_base: PositiveInt
    test_base: PositiveInt
    test_repeats: PositiveInt

    @model_validator(mode="after")
    def isolated(self) -> Self:
        if not self.train or not self.validation or not self.test:
            raise ValueError("empty split")
        routes = self.train + self.validation + self.test
        if len({r.id for r in routes}) != len(routes):
            raise ValueError("duplicate route ID")
        groups = [{r.y for r in group} for group in (self.train, self.validation, self.test)]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
            raise ValueError("route origins overlap between splits")
        if not (
            self.train_base < self.validation_base
            and self.validation_base + len(self.validation) <= self.test_base
        ):
            raise ValueError("overlapping seed ranges")
        configs = [route.config() for route in routes]
        if any(
            contract(c) != contract(configs[0])
            or c.horizon != configs[0].horizon
            or c.max_steps != configs[0].max_steps
            for c in configs
        ):
            raise ValueError("incompatible route contracts")
        return self

    def episodes(self, split: Literal["validation", "test"]):
        if split == "validation":
            group, base, n = self.validation, self.validation_base, 1
        elif split == "test":
            group, base, n = self.test, self.test_base, self.test_repeats
        else:
            raise ValueError("evaluation requires validation or test")
        for i, route in enumerate(group):
            for j in range(n):
                yield route.id, route.config(), base + i * n + j

    def training_case(self, index: int, randomize: bool, curriculum: bool):
        seed = self.train_base + index
        if index < 0 or seed >= self.validation_base:
            raise ValueError("training seed range exhausted")
        count = min(len(self.train), 1 + index // 3) if curriculum else len(self.train)
        route = self.train[index % count]
        return route.id, route.config(seed if randomize else None), seed

    def fingerprint(self):
        data = [
            self.model_dump(),
            [r.config().model_dump() for r in self.train + self.validation + self.test],
        ]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


SPLITS = Splits.model_validate_json((ROOT / "splits.json").read_text())
