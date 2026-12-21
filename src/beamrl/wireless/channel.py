"""Episode-persistent single-bounce scatterers and spatially correlated shadow loss."""

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from beamrl.config import Blockage, Scenario
from beamrl.core import C_MPS, Streams, dbm, decibels, linear, watts
from beamrl.mobility import Pose
from beamrl.wireless.array import ULA


def path_loss_db(distance_m, frequency_ghz: float, exponent=2.0):
    reference = 20 * np.log10(4 * np.pi * frequency_ghz * 1e9 / C_MPS)
    return reference + 10 * exponent * np.log10(np.maximum(distance_m, 1.0))


def thermal_noise_w(bandwidth_hz: float, noise_figure_db: float) -> float:
    return float(1.380649e-23 * 290 * bandwidth_hz * linear(noise_figure_db))


def blockage_trace(model: Blockage, steps: int, rng: Generator) -> np.ndarray:
    trace = np.zeros(steps)
    for event in model.events:
        window = trace[event.start : event.start + event.steps]
        np.maximum(window, event.loss_db, out=window)
    remaining = 0
    for t in range(steps):
        if remaining == 0 and rng.random() < model.probability:
            remaining = model.duration_steps
        if remaining:
            trace[t] = max(trace[t], model.loss_db)
            remaining -= 1
    return trace


@dataclass(frozen=True)
class Snapshot:
    channel: np.ndarray
    coefficients: np.ndarray
    doppler_hz: np.ndarray
    power_dbm: np.ndarray
    snr_db: np.ndarray
    blockage_db: float
    shadow_db: float

    @property
    def oracle(self) -> int:
        return int(self.snr_db.argmax())

    def gain_db(self, beam: int) -> float:
        """Combining gain relative to mean power per element in the same field."""
        field = np.mean(abs(self.channel) ** 2)
        return float(self.power_dbm[beam] - dbm(field))


class Channel:
    def __init__(self, config: Scenario, array: ULA, poses: list[Pose], streams: Streams):
        self.radio = r = config.radio
        self.array = array
        self.wavelength = C_MPS / (r.frequency_ghz * 1e9)
        self.noise_w = thermal_noise_w(r.bandwidth_hz, r.noise_figure_db)
        self.blockage = blockage_trace(config.blockage, config.horizon, streams.blockage)
        self.shadow = np.zeros(config.horizon)
        self.shadow[0] = streams.shadow.normal() * r.shadow_std_db
        for t in range(1, config.horizon):
            distance = np.linalg.norm(poses[t].xy - poses[t - 1].xy)
            rho = np.exp(-distance / r.correlation_m)
            innovation = streams.shadow.normal() * r.shadow_std_db * np.sqrt(1 - rho**2)
            self.shadow[t] = rho * self.shadow[t - 1] + innovation

        rng = streams.channel
        rsu = np.asarray(config.road.rsu_m)
        centers = rsu + rng.uniform([-60, -10], [60, 45], size=(r.clusters, 2))
        sources = np.repeat(centers, r.rays_per_cluster, axis=0)
        sources += rng.normal(0, 1.5, size=sources.shape)
        count = len(sources)
        if r.los:
            sources = np.vstack([rsu, sources])
        self.sources = sources
        self.first_leg = np.linalg.norm(sources - rsu, axis=1)
        self.offset = rng.uniform(-np.pi, np.pi, len(sources))
        self.extra_db = np.full(len(sources), r.reflection_loss_db + decibels(max(count, 1)))
        self.exponents = np.full(len(sources), r.nlos_exponent)
        self.sensitivity = np.full(len(sources), config.blockage.reflected_fraction)
        if r.los:
            self.offset[0] = self.extra_db[0] = 0
            self.exponents[0] = r.los_exponent
            self.sensitivity[0] = 1

    def snapshot(self, t: int, pose: Pose) -> Snapshot:
        delta = self.sources - pose.xy
        ranges = np.linalg.norm(delta, axis=1)
        if np.any(ranges < 1e-9):
            raise ValueError("receiver coincides with a signal source, bearing undefined")
        unit = delta / ranges[:, None]
        lengths = self.first_leg + ranges
        doppler = unit @ pose.velocity / self.wavelength
        # The changing geometric path already incorporates Doppler phase.
        phase = self.offset - 2 * np.pi * lengths / self.wavelength
        loss = path_loss_db(lengths, self.radio.frequency_ghz, self.exponents)
        loss += self.extra_db + self.shadow[t] + self.sensitivity * self.blockage[t]
        coeff = np.sqrt(watts(self.radio.tx_dbm - loss)) * np.exp(1j * phase)
        h = np.sqrt(self.radio.elements) * (coeff @ self.array.steering(unit[:, 0]))
        power = abs(self.array.combine(h)) ** 2
        return Snapshot(
            h,
            coeff,
            doppler,
            dbm(power),
            decibels(power / self.noise_w),
            float(self.blockage[t]),
            float(self.shadow[t]),
        )
