"""Contract test CT-07: H1-2 bringup.launch.py starts both nodes and validates URDF joints."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from arena_robots import served_urdf
from arena_robots.Robot import RobotIdentifier
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.launch_description_entity import LaunchDescriptionEntity
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def test_h1_2_bringup_launches_sidecar_and_rejects_missing_joint(tmp_path: Path) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier("h1_2").resolve_sync()
    bringup = view.caps.robot_dir / "launch" / "bringup.launch.py"
    assert bringup.is_file()

    served = served_urdf.serve(view, {}, drives=view.effective_caps({}).drives.all())
    ctx = LaunchContext()
    ctx.launch_configurations.update({"urdf_path": str(served.path), "base_frame": "pelvis", "use_sim_time": "true", "sim_tick_s": "0.02"})

    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(bringup)),
        launch_arguments={"urdf_path": str(served.path), "base_frame": "pelvis", "use_sim_time": "true", "sim_tick_s": "0.02"}.items(),
    )
    actions = include.visit(ctx)
    flat: list[object] = []

    def _collect(items: list[object]) -> None:
        for item in items:
            flat.append(item)
            if isinstance(item, Node):
                continue
            sub = item.visit(ctx) if isinstance(item, LaunchDescriptionEntity) else None
            if sub:
                _collect(sub)

    _collect(actions)
    executables = [a.node_executable for a in flat if isinstance(a, Node)]
    assert "policy_runner" in executables
    assert "scan_projector" in executables

    root = ET.fromstring(served.description)
    for j in list(root.findall("joint")):
        if j.get("name") == "left_knee_joint":
            root.remove(j)
            break
    bad_urdf = tmp_path / "missing_knee.urdf"
    bad_urdf.write_text(ET.tostring(root, encoding="unicode"))

    bad_ctx = LaunchContext()
    bad_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(bringup)),
        launch_arguments={"urdf_path": str(bad_urdf), "base_frame": "pelvis", "use_sim_time": "true", "sim_tick_s": "0.02"}.items(),
    )
    with pytest.raises(ValueError, match="left_knee_joint"):

        def _visit_all(items: list[object]) -> None:
            for item in items:
                sub = item.visit(bad_ctx) if isinstance(item, LaunchDescriptionEntity) else None
                if sub:
                    _visit_all(sub)

        _visit_all(bad_include.visit(bad_ctx))
