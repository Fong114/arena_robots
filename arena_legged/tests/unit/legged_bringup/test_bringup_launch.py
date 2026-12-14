from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from arena_robots import served_urdf
from arena_legged.bringup import legged_bringup_description, policy_command_limits, scan_projector_parameters
from arena_robots.Robot import RobotIdentifier
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.launch_description_entity import LaunchDescriptionEntity
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

UNITREE_ROBOTS = ("g1", "h1", "h1_2")


def _expand(entity: LaunchDescriptionEntity, ctx: LaunchContext) -> list[object]:
    flat: list[object] = []
    for item in entity.visit(ctx) or []:
        flat.append(item)
        if not isinstance(item, Node) and isinstance(item, LaunchDescriptionEntity):
            flat.extend(_expand(item, ctx))
    return flat


def _launch_robot(robot: str, urdf_path: str, sim_tick_s: str) -> list[object]:
    bringup = RobotIdentifier(robot).resolve_sync().caps.robot_dir / "launch" / "bringup.launch.py"
    assert bringup.is_file()
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(bringup)),
        launch_arguments={"urdf_path": urdf_path, "base_frame": "pelvis", "use_sim_time": "true", "sim_tick_s": sim_tick_s}.items(),
    )
    return _expand(include, LaunchContext())


def _executables(actions: list[object]) -> list[str]:
    return [a.node_executable for a in actions if isinstance(a, Node)]


def test_bringup_of_a_robot_without_policy_variants_names_the_robot() -> None:
    ctx = LaunchContext()
    ctx.launch_configurations.update({"policy": "", "sim_tick_s": "0.02"})
    with pytest.raises(ValueError, match="robot 'jackal' has no policy variant"):
        _expand(legged_bringup_description("jackal"), ctx)


def test_bringup_without_the_policy_starts_only_the_scan_projector() -> None:
    ctx = LaunchContext()
    ctx.launch_configurations.update({"policy": "", "run_policy": "false"})
    assert _executables(_expand(legged_bringup_description("jackal"), ctx)) == ["scan_projector"]


@pytest.mark.parametrize("robot", UNITREE_ROBOTS)
def test_bringup_starts_policy_runner_and_scan_projector_on_the_served_urdf(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    served = served_urdf.serve(view, {}, drives=view.effective_caps({}).drives.all())
    executables = _executables(_launch_robot(robot, str(served.path), "0.02"))
    assert "policy_runner" in executables
    assert "scan_projector" in executables


@pytest.mark.parametrize("robot", UNITREE_ROBOTS)
def test_bringup_rejects_a_urdf_missing_a_contract_joint(robot: str, tmp_path: Path) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    root = ET.fromstring(served_urdf.serve(view, {}, drives=view.effective_caps({}).drives.all()).description)
    for j in list(root.findall("joint")):
        if j.get("name") == "left_knee_joint":
            root.remove(j)
            break
    bad_urdf = tmp_path / "missing_knee.urdf"
    bad_urdf.write_text(ET.tostring(root, encoding="unicode"))
    with pytest.raises(ValueError, match="left_knee_joint"):
        _launch_robot(robot, str(bad_urdf), "0.02")


@pytest.mark.parametrize("robot", UNITREE_ROBOTS)
def test_bringup_refuses_a_thirty_hertz_simulator_and_names_a_dividing_physics_step(robot: str) -> None:
    with pytest.raises(ValueError, match=r"50\.0 Hz.*30\.0 Hz.*sim\.dt\.ros .*that divides 0\.02 s"):
        _launch_robot(robot, "", str(1.0 / 30.0))


@pytest.mark.parametrize("robot", UNITREE_ROBOTS)
def test_bringup_launches_the_sidecar_for_a_fifty_hertz_simulator(robot: str) -> None:
    executables = _executables(_launch_robot(robot, "", "0.02"))
    assert "policy_runner" in executables
    assert "scan_projector" in executables


@pytest.mark.parametrize("robot", UNITREE_ROBOTS)
@pytest.mark.parametrize("sim_tick_s", ["0.002", "0.01"])
def test_bringup_launches_the_sidecar_when_the_policy_tick_spans_whole_simulator_steps(robot: str, sim_tick_s: str) -> None:
    assert "policy_runner" in _executables(_launch_robot(robot, "", sim_tick_s))


@pytest.mark.parametrize(("robot", "standing_height"), [("g1", 0.784), ("h1", 1.0262), ("h1_2", 1.0151)])
def test_scan_projector_levels_from_the_instance_odom_frame_at_the_robot_standing_height(robot: str, standing_height: float) -> None:
    params = scan_projector_parameters(robot, base_frame="env_0/r/pelvis", odom_frame="env_0/r/odom", use_sim_time=True)
    assert params["odom_frame"] == "env_0/r/odom"
    assert params["default_base_height"] == pytest.approx(standing_height)


@pytest.mark.parametrize(
    ("robot", "policy", "limits"),
    [("g1", "", [-0.5, 0.5, -0.3, 0.3, -0.5, 0.5]), ("g1", "rl_lab_v0", [-0.5, 0.5, -0.3, 0.3, -0.2, 0.2]), ("h1", "rl_gym", [-0.5, 0.5, -0.5, 0.5, -0.5, 0.5])],
)
def test_the_policy_runner_clips_the_command_to_the_variant_velocity_limits(robot: str, policy: str, limits: list[float]) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    assert policy_command_limits(robot, policy) == pytest.approx(limits)
