"""Sensors of the Unitree humanoids: the MID-360 catalog entry, its gpu_lidar and the nav2 sources."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import pytest
from arena_robots.Robot import RobotIdentifier

ROBOTS = ("g1", "h1", "h1_2")


@pytest.mark.parametrize("robot", ROBOTS)
def test_sensors_and_nav2_sources(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    sensors = view.effective_sensors({})
    by_name = {s.name: s for s in sensors}
    assert by_name["mid360_points"].frame == "mid360"
    assert by_name["mid360_scan"].frame == "mid360"
    assert by_name["mid360_scan"].bringup is True
    assert any(s.type == "imu" for s in sensors)
    assert any("d435" in s.name or "head_camera" in s.frame for s in sensors)

    root = ET.fromstring(view.caps.rendered_urdf())
    lidar = next(s for gz in root.iter("gazebo") for s in gz.findall("sensor") if s.get("type") == "gpu_lidar")
    assert float(lidar.findtext("update_rate") or "0") == pytest.approx(10.0)
    horiz = lidar.find("lidar/scan/horizontal")
    vert = lidar.find("lidar/scan/vertical")
    rng = lidar.find("lidar/range")
    assert int(horiz.findtext("samples") or "0") == 1080
    assert float(vert.findtext("min_angle") or "0") == pytest.approx(math.radians(-7.0), abs=1e-4)
    assert float(vert.findtext("max_angle") or "0") == pytest.approx(math.radians(52.0), abs=1e-4)
    assert float(rng.findtext("min") or "0") == pytest.approx(0.1)
    assert float(rng.findtext("max") or "0") == pytest.approx(40.0)
