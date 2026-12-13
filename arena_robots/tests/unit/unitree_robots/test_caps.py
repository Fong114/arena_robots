"""Effective caps of the Unitree humanoids: holonomy, velocity limits, footprint, laser and fall limits."""

from __future__ import annotations

import pytest
from arena_robots.request import InstanceRequest
from arena_robots.Robot import RobotIdentifier
from arena_robots.SetupFile import Config

TRAINED_LINEAR_MAX = 1.0
TRAINED_ANGULAR_MAX = 1.0

LATERAL_LIMIT = {"g1": 0.3, "h1": 0.5, "h1_2": 0.5}
FOOTPRINT_SPAN = {"g1": (0.3223, 0.3634), "h1": (0.391, 0.5122), "h1_2": (0.3687, 0.516)}
FALL_LIMITS = {"g1": (0.5, 0.8, 0.8), "h1": (0.5131, 1.0472, 1.0472), "h1_2": (0.5076, 1.0472, 1.0472)}


@pytest.mark.parametrize("robot", [pytest.param(robot, marks=pytest.mark.requires_installed(robot)) for robot in FALL_LIMITS])
def test_effective_caps_and_fall_limits(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    caps = RobotIdentifier(robot).resolve_sync().effective_caps({})
    mobile = caps.mobile
    assert mobile.is_holonomic is True
    vel = mobile.limits.velocity
    lateral = LATERAL_LIMIT[robot]
    assert (vel["linear"].min, vel["linear"].max) == (-0.5, 0.5)
    assert (vel["lateral"].min, vel["lateral"].max) == (-lateral, lateral)
    assert (vel["angular"].min, vel["angular"].max) == (-0.5, 0.5)
    assert max(abs(vel["linear"].min), abs(vel["linear"].max)) <= TRAINED_LINEAR_MAX
    assert max(abs(vel["lateral"].min), abs(vel["lateral"].max)) <= TRAINED_LINEAR_MAX
    assert max(abs(vel["angular"].min), abs(vel["angular"].max)) <= TRAINED_ANGULAR_MAX

    span_x, span_y = FOOTPRINT_SPAN[robot]
    xs = [x for x, _ in mobile.footprint]
    ys = [y for _, y in mobile.footprint]
    assert max(xs) - min(xs) == pytest.approx(span_x, abs=1e-3)
    assert max(ys) - min(ys) == pytest.approx(span_y, abs=1e-3)
    assert mobile.footprint_padding == pytest.approx(0.05)

    assert mobile.laser is not None
    assert mobile.laser.num_beams == 1080
    assert mobile.laser.range == pytest.approx(40.0)
    assert mobile.laser.update_rate == pytest.approx(10.0)

    min_height, max_roll, max_pitch = FALL_LIMITS[robot]
    assert mobile.fall is not None
    assert mobile.fall.min_height == pytest.approx(min_height)
    assert mobile.fall.max_roll == pytest.approx(max_roll)
    assert mobile.fall.max_pitch == pytest.approx(max_pitch)
    assert caps.warnings() == []


def test_the_rl_lab_variant_clamps_the_discrete_turns_to_its_yaw_limit() -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier("g1").resolve_sync()
    (cfg,) = Config.parse({"robot": "g1", "policy": "rl_lab_v0"})
    discrete = InstanceRequest.of(view, cfg).caps_of(view).mobile.raw["actions"]["discrete"]
    assert max(abs(action["angular"]) for action in discrete) == pytest.approx(0.2)
