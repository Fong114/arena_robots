"""Assembly-level policy selection, PD gains, pose, limits, and joint scope."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from arena_robots import served_urdf
from arena_robots.request import InstanceRequest
from arena_robots.Robot import RobotIdentifier
from arena_robots.SetupFile import Config
from arena_runtime.env.robot_manager.robots_manager import desugar_robot_entry
from arena_runtime.sim import SimSimulator
from arena_runtime.sim._control import effective_control_yaml, robot_controllers

LEG_JOINTS = (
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
)

BENT_ARM_POSE = {
    "left_shoulder_pitch_joint": 0.3,
    "right_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25,
    "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 0.97,
    "right_elbow_joint": 0.97,
    "left_wrist_roll_joint": 0.15,
    "right_wrist_roll_joint": -0.15,
}


def test_rl_gym_and_rl_lab_v0_assembly_variants(tmp_path: Path) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier("g1").resolve_sync()

    (gym_cfg,) = Config.parse(desugar_robot_entry("g1[policy=rl_gym]"))
    gym_req = InstanceRequest.of(view, gym_cfg)
    gym_caps = gym_req.caps_of(view)
    assert gym_caps.mobile.limits is not None
    assert gym_caps.mobile.limits.velocity["angular"].max == pytest.approx(0.5)
    assert robot_controllers(view, None, policy=gym_req.policy) == ["joint_state_broadcaster", "upper_body_controller", "policy_controller"]
    gym_control = yaml.safe_load(
        Path(
            effective_control_yaml(
                None,
                view,
                "test_gym/g1",
                "env_0/g1/",
                sim=SimSimulator.MUJOCO,
                urdf=gym_caps.rendered_urdf(),
                base_frame=view.model_params.base_frame,
                odom_frame=gym_caps.mobile.odom_frame,
                drives=gym_caps.drives.all() if gym_caps.drives else {},
                policy=gym_req.policy,
            )
        ).read_text()
    )
    claimed_upper = set(gym_control["/**/upper_body_controller"]["ros__parameters"]["joints"])
    assert not (claimed_upper & set(LEG_JOINTS))
    assert gym_control["/**/policy_controller"]["ros__parameters"]["joints"] == list(LEG_JOINTS)
    assert gym_control["/**/controller_manager"]["ros__parameters"]["policy_controller"] == {"type": "position_controllers/JointGroupPositionController"}

    (lab_cfg,) = Config.parse(desugar_robot_entry("g1[policy=rl_lab_v0]"))
    lab_req = InstanceRequest.of(view, lab_cfg)
    lab_caps = lab_req.caps_of(view)
    assert lab_caps.drives is not None
    assert lab_caps.drives.joint("waist_yaw_joint").kp == pytest.approx(200.0)
    assert lab_caps.drives.joint("waist_yaw_joint").kd == pytest.approx(5.0)
    assert lab_caps.drives.joint("left_shoulder_pitch_joint").kp == pytest.approx(40.0)
    assert lab_caps.drives.joint("left_shoulder_pitch_joint").kd == pytest.approx(10.0)
    assert lab_caps.mobile.limits is not None
    assert lab_caps.mobile.limits.velocity["angular"].min == pytest.approx(-0.2)
    assert lab_caps.mobile.limits.velocity["angular"].max == pytest.approx(0.2)
    assert lab_caps.mobile.velocity_limits is not None
    assert lab_caps.mobile.velocity_limits.angular is not None
    assert lab_caps.mobile.velocity_limits.angular.max == pytest.approx(0.2)

    served_lab = served_urdf.serve(
        view,
        lab_req.parts,
        lab_req.frames,
        drives=lab_caps.drives.all(),
        policy=lab_req.policy,
    )
    root = ET.fromstring(served_lab.description)
    init_by_joint = {j.get("name", ""): float(j.find("state_interface[@name='position']/param[@name='initial_value']").text or "0") for rc in root.findall("ros2_control") for j in rc.findall("joint")}
    for jname, expected in BENT_ARM_POSE.items():
        assert init_by_joint[jname] == pytest.approx(expected, abs=1e-6)

    assert robot_controllers(view, None, policy=lab_req.policy) == ["joint_state_broadcaster", "policy_controller"]
    lab_control = yaml.safe_load(
        Path(
            effective_control_yaml(
                None,
                view,
                "test_lab/g1",
                "env_0/g1/",
                sim=SimSimulator.MUJOCO,
                urdf=lab_caps.rendered_urdf(),
                base_frame=view.model_params.base_frame,
                odom_frame=lab_caps.mobile.odom_frame,
                drives=lab_caps.drives.all(),
                policy=lab_req.policy,
            )
        ).read_text()
    )
    assert "/**/upper_body_controller" not in lab_control
    lab_spec = view.resolve_policy(lab_req.policy)
    assert lab_spec is not None
    assert lab_control["/**/policy_controller"]["ros__parameters"]["joints"] == list(lab_spec.initial_positions)


def test_unknown_policy_fails_assembly_immediately() -> None:
    view = RobotIdentifier("g1").resolve_sync()
    (bad_cfg,) = Config.parse(desugar_robot_entry("g1[policy=nonexistent_policy]"))
    with pytest.raises(ValueError, match="nonexistent_policy"):
        InstanceRequest.of(view, bad_cfg)
