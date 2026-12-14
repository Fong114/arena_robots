from __future__ import annotations

import time

import pytest
import rclpy
from arena_robots.clearance_speed_relay import ClearanceSpeedRelay
from nav2_msgs.msg import CollisionDetectorState, SpeedLimit
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter


@pytest.fixture
def relay():
    relay = ClearanceSpeedRelay()
    relay.set_parameters([Parameter("limit_percentage", value=25.0), Parameter("release_after", value=3)])
    probe = Node("clearance_speed_relay_probe")
    limits: list[float] = []
    probe.create_subscription(SpeedLimit, "speed_limit", lambda msg: limits.append(msg.speed_limit), 10)
    states = probe.create_publisher(CollisionDetectorState, "collision_detector_state", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(relay)
    executor.add_node(probe)
    deadline = time.monotonic() + 10.0
    while states.get_subscription_count() == 0 or probe.count_publishers("speed_limit") == 0:
        executor.spin_once(timeout_sec=0.05)
        assert time.monotonic() < deadline

    def send(occupied: bool, polygon: str = "ClearanceZone") -> float | None:
        before = len(limits)
        states.publish(CollisionDetectorState(polygons=[polygon], detections=[occupied]))
        deadline = time.monotonic() + 1.0
        while len(limits) == before and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        return limits[-1] if len(limits) > before else None

    yield send
    executor.shutdown()
    relay.destroy_node()
    probe.destroy_node()


def test_an_obstacle_in_the_zone_limits_the_controller_until_enough_clear_readings(relay):
    assert relay(False) == 0.0
    assert relay(True) == pytest.approx(25.0)
    assert relay(False) is None
    assert relay(False) is None
    assert relay(False) == 0.0


def test_other_polygons_are_ignored(relay):
    assert relay(True, polygon="StopPolygon") is None
