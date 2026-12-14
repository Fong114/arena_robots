"""ros2_control of the Unitree humanoids claims only the upper body and leaves the legs to the policy."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
import yaml
from arena_robots.Robot import RobotIdentifier

LEG_JOINTS = {
    "g1": (
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ),
    "h1": (
        "left_hip_yaw_joint",
        "left_hip_roll_joint",
        "left_hip_pitch_joint",
        "left_knee_joint",
        "left_ankle_joint",
        "right_hip_yaw_joint",
        "right_hip_roll_joint",
        "right_hip_pitch_joint",
        "right_knee_joint",
        "right_ankle_joint",
    ),
    "h1_2": (
        "left_hip_yaw_joint",
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_yaw_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ),
}
UPPER_BODY_JOINT_COUNT = {"g1": 17, "h1": 9, "h1_2": 15}


@pytest.mark.parametrize("robot", LEG_JOINTS)
def test_no_controller_claims_leg_joints_and_upper_body_holds_zero(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    legs = LEG_JOINTS[robot]
    control = yaml.safe_load((view.caps.robot_dir / "control.yaml").read_text())
    claimed = set(control["upper_body_controller"]["ros__parameters"]["joints"])
    assert not (claimed & set(legs))
    assert len(claimed) == UPPER_BODY_JOINT_COUNT[robot]

    root = ET.fromstring(view.caps.rendered_urdf())
    joints = {j.get("name", ""): j for ctrl in root.findall("ros2_control") for j in ctrl.findall("joint")}
    for leg in legs:
        cmd_if = joints[leg].find("command_interface[@name='position']")
        assert cmd_if is not None
        assert cmd_if.find("param[@name='initial_value']") is None
    for upper in claimed:
        state_if = joints[upper].find("state_interface[@name='position']")
        assert state_if is not None
        init = state_if.find("param[@name='initial_value']")
        assert init is not None and float(init.text or "") == 0.0
