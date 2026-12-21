import numpy as np

from beamrl.config import Radio


class ULA:
    """Road-axis array. Direction cosine is the x projection toward the source."""

    def __init__(self, radio: Radio):
        self.elements = radio.elements
        self.positions = np.arange(radio.elements) * radio.spacing_lambda
        self.directions = (2 * np.arange(radio.beams) + 1) / radio.beams - 1
        self.angles_deg = np.degrees(np.arcsin(self.directions))
        self.weights = self.steering(self.directions)

    def steering(self, u) -> np.ndarray:
        return np.exp(2j * np.pi * np.asarray(u)[..., None] * self.positions) / np.sqrt(
            self.elements
        )

    def combine(self, channel: np.ndarray) -> np.ndarray:
        return np.einsum("bn,n->b", self.weights.conj(), channel)

    def gain(self, u: float) -> np.ndarray:
        return self.elements * np.abs(self.combine(self.steering(u))) ** 2
