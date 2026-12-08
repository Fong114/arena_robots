"""H1-2 bringup: policy-agnostic locomotion runner and gravity-aligned planar scan projector."""

from __future__ import annotations

from pathlib import Path

from arena_legged.contract import load_policy_contract, validate_sim_tick, validate_urdf_joints
from arena_rclpy_mixins.launch_argument import LaunchArgument
from arena_robots.policies import POLICY_CONTROLLER
from arena_robots.Robot import RobotIdentifier
from launch import LaunchContext, LaunchDescription
from launch.actions import OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_nodes(context: LaunchContext) -> list[Node]:
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    base_frame = LaunchConfiguration("base_frame").perform(context)
    urdf_path = LaunchConfiguration("urdf_path").perform(context)
    policy_name = LaunchConfiguration("policy").perform(context)
    contract_arg = LaunchConfiguration("contract_path").perform(context)
    sim_tick_arg = LaunchConfiguration("sim_tick_s").perform(context)
    if not sim_tick_arg:
        raise ValueError("bringup requires sim_tick_s, the simulator exchange step in seconds")
    sim_tick_s = float(sim_tick_arg)
    if contract_arg:
        contract_path = Path(contract_arg)
    else:
        spec = RobotIdentifier("h1_2").resolve_sync().resolve_policy(policy_name or None)
        if spec is None:
            raise ValueError("robot 'h1_2' has no policy variant to run, pass contract_path or run_policy:=false")
        contract_path = spec.contract_path
    contract = load_policy_contract(contract_path)
    try:
        validate_sim_tick(contract.control_dt_s, sim_tick_s)
    except ValueError as exc:
        raise ValueError(f"{exc}; relaunch the simulator with a physics_dt that divides {contract.control_dt_s:g} s") from exc
    if urdf_path:
        validate_urdf_joints(Path(urdf_path), contract)

    return [
        Node(
            package="arena_legged",
            executable="policy_runner",
            output="screen",
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "contract_path": str(contract_path),
                    "urdf_path": urdf_path,
                    "joint_commands_topic": f"{POLICY_CONTROLLER}/commands",
                    "sim_tick_s": sim_tick_s,
                }
            ],
        ),
        Node(
            package="arena_legged",
            executable="scan_projector",
            output="screen",
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "base_frame": base_frame,
                }
            ],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    declare_urdf_path = LaunchArgument("urdf_path", default_value="", description="Served URDF file of the robot instance.")
    declare_base_frame = LaunchArgument("base_frame", default_value="pelvis", description="Base link frame.")
    declare_use_sim_time = LaunchArgument("use_sim_time", default_value="true", description="Use the sim clock.")
    declare_policy = LaunchArgument("policy", default_value="rl_gym", description="Selected policy variant name.")
    declare_contract_path = LaunchArgument("contract_path", default_value="", description="Resolved policy contract YAML path.")
    declare_sim_tick = LaunchArgument("sim_tick_s", default_value="", description="Simulator exchange step in seconds, required; the contract control_dt_s must be a whole multiple of it.")

    return LaunchDescription(
        [
            declare_urdf_path,
            declare_base_frame,
            declare_use_sim_time,
            declare_policy,
            declare_contract_path,
            declare_sim_tick,
            OpaqueFunction(function=_build_nodes),
        ]
    )
