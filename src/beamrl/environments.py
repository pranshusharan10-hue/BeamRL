"""Gymnasium interface with an opt-in evaluator view of the last completed step."""

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from beamrl.config import Scenario
from beamrl.core import Streams
from beamrl.mobility import Pose, trajectory
from beamrl.observations import Receiver, layout
from beamrl.simulation import Budget, Reward, decide, score
from beamrl.wireless.array import ULA
from beamrl.wireless.channel import Channel, Snapshot


@dataclass(frozen=True)
class Diagnostics:
    step: int
    pose: Pose
    snapshot: Snapshot
    budget: Budget
    reward: Reward


class BeamEnv(gym.Env[np.ndarray, int]):
    ID = "BeamRL-v0"
    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, config: Scenario | None = None):
        self.config = c = config or Scenario()
        self.array = ULA(c.radio)
        self.action_space = gym.spaces.Discrete(c.radio.beams + 3)
        self.layout = layout(c)
        size = max(s.stop for s in self.layout.values())
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (size,), dtype=np.float32)
        self._done = True
        self._last: Diagnostics | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        episode_seed = int(self.np_random.integers(2**63))
        self._streams = Streams.from_seed(episode_seed)
        self._poses = trajectory(self.config, self._streams.road)
        self._channel = Channel(self.config, self.array, self._poses, self._streams)
        self._rx = Receiver(self.config, self._poses[0].xy, self._streams.gps)
        self._t = 0
        self._done = False
        self._last = None
        return self._rx.observe(0), {}

    def step(self, action: int):
        if self._done:
            raise gym.error.ResetNeeded("call reset before stepping a new episode")
        if not self.action_space.contains(action) or isinstance(action, (bool, np.bool_)):
            raise ValueError(f"invalid action {action!r}, expected {self.action_space}")
        t = self._t
        pose = self._poses[t]
        snapshot = self._channel.snapshot(t, pose)
        budget, indices, samples = decide(
            self.config, self._rx.active, int(action), snapshot.snr_db, self._streams.pilot
        )
        snr = float(snapshot.snr_db[budget.beam])
        reward = score(snr, budget.data_fraction, self.config)
        feedback = None
        if budget.data_fraction > 0:
            feedback = snr + self._streams.feedback.normal(0, self.config.sensors.snr_std_db)
        self._last = Diagnostics(t, pose, snapshot, budget, reward)
        self._t += 1
        self._rx.update(t, budget.beam, indices, samples, feedback, self._poses[self._t].xy)
        terminated = self._t == self.config.horizon
        limit = self.config.max_steps
        truncated = not terminated and limit is not None and self._t >= limit
        self._done = terminated or truncated
        return self._rx.observe(self._t), reward.value, terminated, truncated, asdict(budget)

    def diagnostics(self) -> Diagnostics:
        """Privileged. Only for evaluation after a decision has been committed."""
        if self._last is None:
            raise gym.error.ResetNeeded("no completed transition")
        return self._last


gym.register(BeamEnv.ID, entry_point=BeamEnv)
