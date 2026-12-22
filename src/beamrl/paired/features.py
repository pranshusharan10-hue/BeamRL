"""The deployed policy reads only receiver observations and public calibration."""

import numpy as np

from beamrl.rl.policies import MotionFilter


class Motion:
    def __init__(self, public):
        self.public = public
        self.filter = MotionFilter(public)

    def update(self, obs):
        xy, sigma = self.filter.update(obs[self.public.fields["position"]].astype(float) * 250)
        dist = max(np.linalg.norm(xy), 1e-9)
        scale = self.public.beams / 2
        u = -xy[0] / dist
        coordinate = scale * (1 + u)
        # Project isotropic position covariance onto the codebook axis.
        derivative = scale * (-np.array([1.0, 0.0]) / dist + xy * xy[0] / dist**3)
        std = np.linalg.norm(derivative) * sigma / np.sqrt(2.0)
        dbeam = self.public.dt * (derivative @ self.filter.x[2:])
        return np.array([coordinate, std, dbeam, dist, sigma, np.linalg.norm(self.filter.x[2:])])


def begin(n):
    state = np.zeros((n, 7))
    state[:, 0] = 32
    return state


def features(gps, s):
    # Active beam, last two feedback readings, history length, last two operations, pilot offset.
    # Pilot offset only indexes simulator noise. It is never a feature.
    beam, last, older, count, prev, prev2, _ = s.T
    coord, sd, velocity, distance, sigma, speed = gps.T
    target = np.floor(coord).clip(0, 63)
    delta = target - beam
    frac = coord - target - 0.5
    gap = 0.5 - np.abs(frac)
    mask = np.ones((len(s), 4), bool)
    mask[:, 1] = delta != 0
    changed = np.abs(delta) > 0
    x = np.stack(
        [
            last / 15 - 1,
            older / 15 - 1,
            (last - older) / 10,
            np.minimum(last, older) / 10,
            count > 0,
            count > 1,
            delta / 2,
            np.abs(delta) / 2,
            changed,
            np.abs(delta) > 2,
            frac * 2,
            gap * 2,
            sd,
            gap / (sd + 0.03),
            sd - gap,
            velocity,
            np.abs(velocity),
            distance / 80,
            sigma,
            speed / 30,
            prev == 2,
            prev == 3,
            prev2 == 3,
            last < 0,
            last < 6,
            (last < 6) & (older < 6),
            (delta * velocity) > 0,
            (last < 10) & changed,
        ],
        axis=1,
    )
    return np.clip(x, -3, 3), mask


WIDTH = 28


def primitives(gps, s, action):
    direct = np.floor(gps[:, 0]).clip(0, 63).astype(int)
    return np.choose(action, [np.where(direct == s[:, 0], 0, direct + 1), 0, 65, 66])


class Tracker:
    """A drop-in agent for beamrl.rl.benchmark.measure, with one reset per episode."""

    name = "paired_ppo"

    def __init__(self, public, actor, recovery=None):
        self.recovery = recovery
        if public.beams != 64 or public.dt != 0.02:
            raise ValueError("This actor requires the release 64-beam, 20 ms contract")
        self.public = public
        self.actor = actor
        self.reset()

    def reset(self):
        self.motion = Motion(self.public)
        self.recent = [0, 0]
        self.reason = "reset"

    def __call__(self, obs, step):
        rx = self.public.read(obs)
        gps = self.motion.update(obs)[None, :]
        s = np.array([[rx.beam, rx.history[-1], rx.history[-2], min(step, 2), *self.recent, 0.0]])
        x, mask = features(gps, s)
        if isinstance(self.actor, tuple):
            from beamrl.paired.engine import gate

            choice = gate(gps, s, self.actor)
        elif self.actor == 0:
            choice = np.array([0])
        else:
            choice = self.actor.act(x, mask)
        if self.recovery is not None:
            choice = recover(gps, s, choice, self.recovery)
        self.recent = [int(choice[0]), self.recent[0]]
        self.reason = ("steer", "hold", "probe", "sweep")[int(choice[0])]
        return int(primitives(gps, s, choice)[0])


def recover(gps, s, action, params):
    """Optional reliability experiment. React only to already received data feedback."""
    threshold, emergency, track = params
    _, last, older, count, _, _, _ = s.T
    weak = (count > 0) & (last < threshold)
    critical = (last < emergency) | ((count >= 2) & (older < threshold))
    offset = np.abs(np.floor(gps[:, 0]).clip(0, 63) - s[:, 0]) > 2
    follow = (count > 0) & offset & (last >= threshold) & (last < track)
    return np.where(weak, np.where(critical, 3, 2), np.where(follow, 2, action))
