# Unitree G1

The Unitree G1 humanoid, 29 DoF, revision 1.0, walking under Unitree's pretrained 12-DoF
legs-only or 29-DoF whole-body velocity policy on MuJoCo physics, shown in any simulator.

## Sources

| Part | Source | Version | License |
| --- | --- | --- | --- |
| Description: `urdf/g1.urdf.xacro`, `urdf/base_hw/g1.ros2_control.urdf` | `robots/g1_description/g1_29dof_rev_1_0.urdf` of [unitree_ros](https://github.com/unitreerobotics/unitree_ros) | `de7f712`, SHA-256 `c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8` | BSD-3-Clause |
| Meshes: the `meshes` submodule | `robots/g1_description/meshes` of unitree_ros, sparse checkout | `de7f712` | BSD-3-Clause |
| Walking policy `motion.pt`, its gains and default pose | `deploy/pre_train/g1/motion.pt` and `deploy/deploy_mujoco/configs/g1.yaml` of [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | `276801e`, SHA-256 of `motion.pt` `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` | BSD-3-Clause |

The xacro keeps the URDF's links, joints, inertials, limits and collisions unchanged. It adds
the frame prefix to every name, points the meshes at the submodule and appends the
ros2_control block, whose position state `initial_value`s are the policy's standing pose
(legs at its default angles, waist and arms at 0). The leg gains in each
`config/policies/<variant>.yaml` `assembly.drives` are the policy's.

## Control

ros2_control holds the waist and arms at 0 through `upper_body_controller`. The
locomotion sidecar started by `launch/bringup.launch.py` sends the policy's joint targets to
`policy_controller` every 20 ms control tick. In flatsim and dummy, which simulate the base and not the legs, the sidecar runs only the
scan projector and the base follows `cmd_vel`. The policy walks on MuJoCo physics,
in Isaac Sim and Gazebo with `sim.physics:=mujoco`.

## Odometry

Odometry and the `odom` frame are the simulator's ground truth pose of the floating base.
The real robot estimates them, this model does not.

## Sensors

The URDF frames `mid360_link`, `d435_link` and `imu_in_pelvis` carry the Mid-360 lidar, the
D435 depth camera and the pelvis IMU from the component catalog (`assembly.yaml`).

## Policy Assembly Variants (`robot:=g1[policy=<name>]`)

- `policy=rl_gym` (default): 12-DOF `legs_only` TorchScript (`motion.pt`), keeping `upper_body_controller` active on waist and arms.
- `policy=rl_lab_v0`: 29-DOF `whole_body` ONNX Runtime (`unitree_rl_lab` `v0` @ `4960b847`, Apache-2.0), setting waist `kp 200 / kd 5`, arms `kp 40 / kd 10`, bent-arm standing pose, `wz` clamped to `+/-0.2 rad/s`, and omitting `upper_body_controller`.
