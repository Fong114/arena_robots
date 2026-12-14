from __future__ import annotations

import json
from pathlib import Path

import launch
import pytest
import yaml
from arena_rclpy_mixins.yaml_replace import YAMLReplacer
from arena_robots.bringup.mobile.nav2 import Nav2Bringup
from arena_robots.caps import stringify_float_matrix
from arena_robots.nav2 import Nav2CollisionDerivedYAML, Nav2KinematicsDerivedYAML, SensorsDerivedYAML, clearance_latency
from arena_robots.Robot import RobotIdentifier

NAV2 = Path(__file__).resolve().parents[2] / "arena_robots" / "config" / "nav2"


def _variables(robot: str) -> dict:
    pytest.importorskip("xacro")
    arguments = Nav2Bringup(RobotIdentifier(robot).resolve_sync(), f"/env_0/{robot}").planner_launch_arguments()
    mobile = arguments["mobile_caps"]
    context = launch.LaunchContext()
    variables = yaml.safe_load(Path(mobile).read_text())
    collision = Nav2CollisionDerivedYAML(mobile, arguments["sensors_json"], str(NAV2 / "nav2.yaml"))
    for derived in (collision, Nav2KinematicsDerivedYAML(mobile), SensorsDerivedYAML(mobile, arguments["sensors_json"])):
        variables.update(yaml.safe_load(Path(derived.perform(context)).read_text()))
    return {"namespace": "/env_0/robot", **variables}


def _hateb(robot: str) -> dict:
    config = yaml.safe_load((NAV2 / "controllers" / "hateb" / "controller_config.yaml").read_text())
    plugin = YAMLReplacer(_variables(robot)).replace(config)["controller_plugins_dict"]["FollowPath"]
    return plugin


@pytest.mark.parametrize("robot", ["jackal", "tiago", "rskomnidirectional", "a1"])
def test_hateb_models_the_footprint_and_radius_of_the_robot(robot):
    caps = RobotIdentifier(robot).resolve_sync().effective_caps({})
    plugin = _hateb(robot)
    assert plugin["footprint_model"]["radius"] == pytest.approx(caps.mobile.radius)
    assert plugin["footprint_model"]["vertices"] == stringify_float_matrix(caps.mobile.footprint)


def test_hateb_takes_the_wheelbase_of_a_four_wheel_base_from_its_urdf():
    assert _hateb("jackal")["robot"]["wheelbase"] == pytest.approx(0.262)


def test_hateb_keeps_its_default_wheelbase_for_a_base_without_a_wheel_pair_along_x():
    assert _hateb("tiago")["robot"]["wheelbase"] == pytest.approx(1.0)


def test_slam_maps_out_to_the_range_of_the_primary_lidar():
    laser = RobotIdentifier("tiago").resolve_sync().effective_caps({}).mobile.laser
    assert laser is not None
    slam = YAMLReplacer({"namespace": "ns", "scan_topic": "scan", **_variables("tiago")}).replace(yaml.safe_load((NAV2 / "slam.yaml").read_text()))
    assert slam["slam_toolbox"]["ros__parameters"]["max_laser_range"] == pytest.approx(laser.range)
    assert laser.range != pytest.approx(12.0)


def _clearance(robot: str) -> tuple[dict, dict, dict]:
    nav2 = yaml.safe_load((NAV2 / "nav2.yaml").read_text())
    names = ("collision_monitor", "collision_detector", "clearance_speed_relay")
    variables = {**yaml.safe_load((NAV2 / "defaults" / "model_params.yaml").read_text()), "cmd_vel_out_topic": "cmd_vel", **_variables(robot)}
    rendered = YAMLReplacer(variables).replace({name: nav2[name] for name in names})
    monitor, detector, relay = (rendered[name]["ros__parameters"] for name in names)
    return monitor, detector, relay


def _box(points: str) -> tuple[float, float]:
    xs, ys = zip(*yaml.safe_load(points), strict=True)
    return max(xs), max(ys)


def _latency(robot: str) -> float:
    pytest.importorskip("xacro")
    arguments = Nav2Bringup(RobotIdentifier(robot).resolve_sync(), f"/env_0/{robot}").planner_launch_arguments()
    rates = [d["geometry"]["update_rate"] for d in json.loads(arguments["sensors_json"]) if d["type"] == "laserscan" and d.get("geometry")]
    controller = yaml.safe_load((NAV2 / "nav2.yaml").read_text())["controller_server"]["ros__parameters"]["controller_frequency"]
    return 1.0 / rates[0] + 1.0 / controller


def test_a_fast_robot_slows_near_obstacles_to_the_speed_that_stops_within_the_margin():
    mobile = RobotIdentifier("jackal").resolve_sync().effective_caps({}).mobile
    monitor, detector, relay = _clearance("jackal")
    vel, acc, t = mobile.velocity_limits.linear.max, mobile.acceleration_limits.linear, _latency("jackal")
    cap = monitor["ClearanceLimit"]["linear_limit"]
    assert cap * t + cap**2 / (2.0 * acc) == pytest.approx(0.25)
    reach = 0.25 + (vel**2 - cap**2) / (2.0 * acc)
    x, y = (max(abs(p[i]) for p in mobile.footprint) for i in (0, 1))
    assert _box(detector["ClearanceZone"]["points"]) == pytest.approx((x + reach, y + reach), abs=1e-3)
    assert monitor["polygons"][-1] == "ClearanceLimit"
    assert monitor["ClearanceLimit"]["points"] == detector["ClearanceZone"]["points"]
    assert relay["limit_percentage"] == pytest.approx(100.0 * cap / vel)


def test_a_robot_without_planner_acceleration_limits_brakes_at_its_base_limits():
    mobile = RobotIdentifier("ridgeback").resolve_sync().effective_caps({}).mobile
    monitor, _, _ = _clearance("ridgeback")
    cap, t = monitor["ClearanceLimit"]["linear_limit"], _latency("ridgeback")
    assert mobile.acceleration_limits is None
    assert cap * t + cap**2 / (2.0 * mobile.limits.acceleration["linear"]) == pytest.approx(0.25)


def test_a_robot_without_a_finite_deceleration_keeps_its_speed_near_obstacles():
    monitor, _, relay = _clearance("turtlebot")
    assert "ClearanceLimit" not in monitor["polygons"]
    assert relay["limit_percentage"] == pytest.approx(100.0)


def test_the_latency_is_one_period_of_the_first_lidar_plus_one_controller_period():
    sensors = [
        {"type": "camera_info", "geometry": {"update_rate": 30.0}},
        {"type": "laserscan", "geometry": {"update_rate": 20.0}},
        {"type": "laserscan", "geometry": {"update_rate": 5.0}},
    ]
    assert clearance_latency(sensors, {"controller_server": {"ros__parameters": {"controller_frequency": 10.0}}}) == pytest.approx(0.15)
