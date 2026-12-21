"""Immutable experiment inputs. TOML overrides inherit the same validated defaults."""

import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PRESETS = Path(__file__).with_name("configs")
Point = tuple[float, float]
Nonnegative = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )


class Segment(Settings):
    steps: int = Field(default=400, ge=1)
    acceleration_mps2: float = 0
    curvature_per_m: float = 0


class Road(Settings):
    start_m: Point = (-65, 0)
    rsu_m: Point = (0, 30)
    heading_deg: float = 0
    speed_kmh: Nonnegative = 60
    start_jitter_m: Nonnegative = 0
    speed_jitter_kmh: Nonnegative = 0
    segments: tuple[Segment, ...] = Field(default=(Segment(),), min_length=1)


class Radio(Settings):
    frequency_ghz: float = Field(default=28, ge=24, le=100)
    bandwidth_hz: Positive = 100e6
    tx_dbm: float = Field(default=20, ge=-100, le=100)
    noise_figure_db: Nonnegative = 7
    elements: int = Field(default=64, ge=1, le=1024)
    beams: int = Field(default=64, ge=2, le=1024)
    spacing_lambda: float = Field(default=0.5, gt=0, le=0.5)
    los: bool = True
    los_exponent: Positive = 2
    nlos_exponent: Positive = 2.4
    clusters: int = Field(default=3, ge=0)
    rays_per_cluster: int = Field(default=3, ge=1)
    reflection_loss_db: Nonnegative = 6
    shadow_std_db: Nonnegative = 2
    correlation_m: Positive = 15

    @model_validator(mode="after")
    def require_path(self) -> Self:
        if not self.los and not self.clusters:
            raise ValueError("enable LOS or at least one reflected cluster")
        return self


class Event(Settings):
    start: int = Field(ge=0)
    steps: int = Field(ge=1)
    loss_db: Positive = 32


class Blockage(Settings):
    events: tuple[Event, ...] = ()
    probability: float = Field(default=0, ge=0, le=1)
    duration_steps: int = Field(default=15, ge=1)
    loss_db: Positive = 30
    reflected_fraction: float = Field(default=0.1, ge=0, le=1)


class Control(Settings):
    initial_beam: int | None = Field(default=None, ge=0)
    probe_radius: int = Field(default=2, ge=1)
    pilot_s: Nonnegative = 0.0002
    switch_s: Nonnegative = 0.0005
    outage_db: float = 0
    outage_penalty: Nonnegative = 1


Feature = Literal["active", "history", "measurements", "signal", "position", "velocity", "trend"]


class Sensors(Settings):
    gps_std_m: Nonnegative = 0.5
    snr_std_db: Nonnegative = 1
    history: int = Field(default=5, ge=2)
    age_limit: int = Field(default=50, ge=1)
    features: tuple[Feature, ...] = Field(
        default=("active", "history", "measurements", "signal", "position", "velocity", "trend"),
        min_length=1,
    )

    @model_validator(mode="after")
    def unique_features(self) -> Self:
        if len(set(self.features)) != len(self.features):
            raise ValueError("duplicate observation feature")
        return self


class Scenario(Settings):
    dt_s: Positive = 0.02
    max_steps: int | None = Field(default=None, ge=1)
    road: Road = Road()
    radio: Radio = Radio()
    blockage: Blockage = Blockage()
    control: Control = Control()
    sensors: Sensors = Sensors()

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if (self.control.initial_beam or 0) >= self.radio.beams:
            raise ValueError("initial beam outside codebook")
        speed = (self.road.speed_kmh - self.road.speed_jitter_kmh) / 3.6
        if speed < 0:
            raise ValueError("speed jitter permits negative speed")
        for part in self.road.segments:
            speed += part.steps * self.dt_s * part.acceleration_mps2
            if speed < -1e-10:
                raise ValueError("road segment permits negative speed")
        return self

    @property
    def horizon(self) -> int:
        return sum(s.steps for s in self.road.segments)


def load_scenario(name: str = "medium") -> Scenario:
    path = Path(name) if name.endswith(".toml") else PRESETS / f"{name}.toml"
    with path.open("rb") as stream:
        return Scenario.model_validate(tomllib.load(stream))
