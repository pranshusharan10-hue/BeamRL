"""Use release physics and scoring directly, without depending on the Gym wrapper."""

import numpy as np

from beamrl.core import Streams
from beamrl.mobility import trajectory
from beamrl.observations import Receiver
from beamrl.paired.protocol import T
from beamrl.wireless.array import ULA
from beamrl.wireless.channel import Channel


def start(config, seed):
    streams = Streams.from_seed(int(np.random.default_rng(seed).integers(2**63)))
    poses = trajectory(config, streams.road)
    channel = Channel(config, ULA(config.radio), poses, streams)
    rx = Receiver(config, poses[0].xy, streams.gps)
    return streams, poses, channel, rx


def cache_one(case):
    """Generate the same exogenous quantities once. Per-policy pilot draw offsets vary."""
    from beamrl.config import Control
    from beamrl.paired.features import Motion
    from beamrl.rl.policies import Public
    from beamrl.rl.settings import SPLITS, contract

    name, c, seed = case
    if (
        contract(c) != contract(SPLITS.train[0].config())
        or c.horizon != T
        or c.control != Control()
        or c.max_steps is not None
        or c.radio.bandwidth_hz != 1e8
        or c.radio.beams != 64
        or c.dt_s != 0.02
    ):
        raise ValueError("Vectorized replays require the unchanged 400-step release contract")
    streams, poses, channel, rx = start(c, seed)
    sigma = c.sensors.snr_std_db
    pilots = streams.pilot.normal(0, sigma, T * 64)
    feedback = streams.feedback.normal(0, sigma, T)
    motion = Motion(Public.from_config(c))
    gps = []
    snr = []
    for t in range(T):
        gps.append(motion.update(rx.observe(t)))
        snr.append(channel.snapshot(t, poses[t]).snr_db)
        # Only the GPS part of this temporary receiver is read. No simulated feedback.
        rx.update(t, 32, np.empty(0, dtype=int), np.empty(0), None, poses[t + 1].xy)
    return np.asarray(gps), np.asarray(snr), pilots, feedback
