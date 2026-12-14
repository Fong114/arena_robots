"""The Unitree humanoids' rendered standing pose matches the walking policy's default joint angles."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from arena_robots.Robot import RobotIdentifier

DEFAULT_LEG_ANGLES = {
    "g1": {
        "left_hip_pitch_joint": -0.1,
        "left_hip_roll_joint": 0.0,
        "left_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.3,
        "left_ankle_pitch_joint": -0.2,
        "left_ankle_roll_joint": 0.0,
        "right_hip_pitch_joint": -0.1,
        "right_hip_roll_joint": 0.0,
        "right_hip_yaw_joint": 0.0,
        "right_knee_joint": 0.3,
        "right_ankle_pitch_joint": -0.2,
        "right_ankle_roll_joint": 0.0,
    },
    "h1": {
        "left_hip_yaw_joint": 0.0,
        "left_hip_roll_joint": 0.0,
        "left_hip_pitch_joint": -0.1,
        "left_knee_joint": 0.3,
        "left_ankle_joint": -0.2,
        "right_hip_yaw_joint": 0.0,
        "right_hip_roll_joint": 0.0,
        "right_hip_pitch_joint": -0.1,
        "right_knee_joint": 0.3,
        "right_ankle_joint": -0.2,
    },
    "h1_2": {
        "left_hip_yaw_joint": 0.0,
        "left_hip_pitch_joint": -0.16,
        "left_hip_roll_joint": 0.0,
        "left_knee_joint": 0.36,
        "left_ankle_pitch_joint": -0.2,
        "left_ankle_roll_joint": 0.0,
        "right_hip_yaw_joint": 0.0,
        "right_hip_pitch_joint": -0.16,
        "right_hip_roll_joint": 0.0,
        "right_knee_joint": 0.36,
        "right_ankle_pitch_joint": -0.2,
        "right_ankle_roll_joint": 0.0,
    },
}
CONTROLLED_JOINT_COUNT = {"g1": 29, "h1": 19, "h1_2": 27}


@pytest.mark.parametrize("robot", DEFAULT_LEG_ANGLES)
def test_standing_pose_matches_policy_defaults(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    root = ET.fromstring(view.caps.rendered_urdf())
    seen = 0
    for ctrl in root.findall("ros2_control"):
        for joint in ctrl.findall("joint"):
            name = joint.get("name", "")
            state_if = joint.find("state_interface[@name='position']")
            assert state_if is not None
            init = state_if.find("param[@name='initial_value']")
            assert init is not None
            expected = DEFAULT_LEG_ANGLES[robot].get(name, 0.0)
            assert float(init.text or "") == pytest.approx(expected, abs=1e-9)
            seen += 1
    assert seen == CONTROLLED_JOINT_COUNT[robot]
