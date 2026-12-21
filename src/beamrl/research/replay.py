"""Counterfactual measurement replay with no calibrated link-budget assumptions."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from beamrl.config import Scenario
from beamrl.observations import Receiver, layout
from beamrl.research.data import DT, SCHEMA, Track
from beamrl.simulation import decide


def replay_config(dt=DT, pilot=0.0002, switch=0.0005):
    return Scenario(
        dt_s=dt,
        radio=dict(elements=16, frequency_ghz=60),
        sensors=dict(snr_std_db=0, gps_std_m=0),
        road=dict(rsu_m=(0, 0)),
        control=dict(pilot_s=pilot, switch_s=switch),
    )


def contract(median, split_id):
    c = replay_config()
    return dict(
        schema=SCHEMA,
        codebook="BS-60GHz-16element-90deg-native64",
        actions=67,
        normalisation="log1p(power/median)/6 clipped",
        median=median,
        split_id=split_id,
        dt_s=c.dt_s,
        control=c.control.model_dump(),
        fields={k: [v.start, v.stop] for k, v in layout(c).items()},
    )


def check_contract(stored, expected):
    if stored != expected or stored.get("schema") != SCHEMA:
        raise ValueError("incompatible replay checkpoint")


@dataclass(frozen=True)
class Measured:
    row: int
    best: int
    selected: float
    maximum: float


class Replay(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tracks: list[Track], median: float, config=None):
        if not tracks or not np.isfinite(median) or median <= 0:
            raise ValueError("need recorded trajectories and a positive training scale")
        self._tracks = tracks
        self.scale = median
        self.config = config or replay_config()
        if (
            self.config.radio.beams != 64
            or self.config.radio.elements != 16
            or self.config.road.rsu_m != (0, 0)
            or self.config.sensors != replay_config().sensors
        ):
            raise ValueError("expected native 64-beam replay, local coordinates and raw sensors")
        self.action_space = gym.spaces.Discrete(67)
        self.layout = layout(self.config)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, (max(s.stop for s in self.layout.values()),), dtype=np.float32
        )
        self._done = True
        self._last = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._track = self._tracks[int(self.np_random.integers(len(self._tracks)))]
        self._t = 0
        self._done = False
        self._last = None
        self._rx = Receiver(self.config, self._track.xy[0], self.np_random)
        return self._rx.observe(0), {}

    def utility(self, power):
        return np.clip(np.log1p(power / self.scale) / 6, 0, 1)

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("reset before stepping")
        if not self.action_space.contains(action) or isinstance(action, (bool, np.bool_)):
            raise ValueError("invalid action")
        t = self._t
        track = self._track
        power = track.power[t]
        b, idx, samples = decide(self.config, self._rx.active, int(action), power, self.np_random)
        u = float(self.utility(power[b.beam]))
        self._last = Measured(
            int(track.rows[t]), int(power.argmax()), float(power[b.beam]), float(power.max())
        )
        self._t += 1
        self._done = self._t == len(track.rows)
        # Receiver expects a 60-unit scale. No synthetic SNR or measurement noise is added.
        self._rx.update(
            t,
            b.beam,
            idx,
            self.utility(samples) * 60,
            u * 60 if b.data_fraction else None,
            track.xy[min(self._t, len(track.rows) - 1)],
        )
        info = dict(
            beam=b.beam,
            pilot_count=b.pilot_count,
            measurement_s=b.measurement_s,
            switching_s=b.switching_s,
            switched=b.switched,
            data_fraction=b.data_fraction,
        )
        return self._rx.observe(self._t), b.data_fraction * u, self._done, False, info

    def diagnostics(self) -> Measured:
        if self._last is None:
            raise gym.error.ResetNeeded("no completed transition")
        return self._last
