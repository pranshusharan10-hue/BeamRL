import numpy as np
import pytest
from pydantic import ValidationError

from beamrl.config import Scenario, load_scenario
from beamrl.core import Streams, mps
from beamrl.mobility import Pose, trajectory


@pytest.mark.parametrize(
    "values",
    [
        {"dt_s": 0},
        {"dt_s": float("inf")},
        {"dt": 1},
        {"sensors": {"history": 1}},
        {"road": {"segments": []}},
        {"road": {"speed_kmh": 5, "speed_jitter_kmh": 6}},
        {"road": {"segments": [{"acceleration_mps2": -5}]}},
        {"radio": {"beams": 1}},
        {"radio": {"spacing_lambda": 0.8}},
        {"radio": {"los": False, "clusters": 0}},
        {"control": {"initial_beam": 64}},
        {"control": {"pilot_s": -0.1}},
        {"blockage": {"probability": 1.1}},
        {"sensors": {"features": ["active", "active"]}},
        {"sensors": {"features": ["oracle"]}},
    ],
)
def test_config_rejects_invalid_inputs(values):
    with pytest.raises(ValidationError):
        Scenario.model_validate(values)


def test_speed_velocity_geometry():
    assert mps(90) == 25
    pose = Pose(np.array([3.0, 4.0]), np.pi / 2, 20)
    np.testing.assert_allclose(pose.velocity, [0, 20], atol=1e-12)
    distance, bearing = pose.geometry((0, 0))
    assert distance == 5
    assert np.degrees(bearing) == pytest.approx(-126.86989765)


def test_acceleration_then_quarter_circle_then_tangent():
    cfg = Scenario(
        dt_s=1,
        road=dict(
            start_m=(0, 0),
            speed_kmh=0,
            segments=[
                dict(steps=2, acceleration_mps2=1),
                dict(steps=1, curvature_per_m=np.pi / 4),
                dict(steps=1),
            ],
        ),
    )
    poses = trajectory(cfg, Streams.from_seed(0).road)
    radius = 4 / np.pi
    np.testing.assert_allclose(poses[2].xy, [2, 0])
    np.testing.assert_allclose(poses[3].xy, [2 + radius, radius])
    np.testing.assert_allclose(poses[4].xy, [2 + radius, 2 + radius])
    np.testing.assert_allclose(poses[4].velocity, [0, 2], atol=1e-12)


def test_road_reproducibility():
    c = load_scenario("random")

    def path(seed):
        return np.stack([pose.xy for pose in trajectory(c, Streams.from_seed(seed).road)])

    assert np.array_equal(path(123), path(123))
    assert not np.array_equal(path(123), path(124))
