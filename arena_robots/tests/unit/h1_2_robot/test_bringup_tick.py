"""Contract test: the H1-2 policy bringup refuses a simulator tick that differs from the contract, at launch."""

from __future__ import annotations

from pathlib import Path

import pytest
from arena_robots.Robot import RobotIdentifier
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.launch_description_entity import LaunchDescriptionEntity
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _bringup() -> Path:
    bringup = RobotIdentifier("h1_2").resolve_sync().caps.robot_dir / "launch" / "bringup.launch.py"
    assert bringup.is_file()
    return bringup


def _launch(sim_tick_s: str) -> list[object]:
    ctx = LaunchContext()
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(_bringup())),
        launch_arguments={"urdf_path": "", "base_frame": "pelvis", "use_sim_time": "true", "sim_tick_s": sim_tick_s}.items(),
    )
    flat: list[object] = []

    def _expand(items: list[object]) -> None:
        for item in items:
            flat.append(item)
            if not isinstance(item, Node) and isinstance(item, LaunchDescriptionEntity):
                sub = item.visit(ctx)
                if sub:
                    _expand(sub)

    _expand(include.visit(ctx))
    return flat


def test_bringup_refuses_a_thirty_hertz_simulator_at_launch() -> None:
    with pytest.raises(ValueError, match=r"50\.0 Hz.*30\.0 Hz"):
        _launch(str(1.0 / 30.0))


def test_bringup_launches_the_sidecar_for_a_fifty_hertz_simulator() -> None:
    executables = [a.node_executable for a in _launch("0.02") if isinstance(a, Node)]
    assert "policy_runner" in executables
    assert "scan_projector" in executables


@pytest.mark.parametrize("sim_tick_s", ["0.002", "0.01"])
def test_bringup_launches_the_sidecar_when_the_policy_tick_spans_whole_simulator_steps(sim_tick_s: str) -> None:
    executables = [a.node_executable for a in _launch(sim_tick_s) if isinstance(a, Node)]
    assert "policy_runner" in executables


def test_bringup_refusal_names_a_physics_step_that_divides_the_policy_tick() -> None:
    with pytest.raises(ValueError, match="physics_dt that divides"):
        _launch(str(1.0 / 30.0))
