# Unitree H1-2

The Unitree H1-2 humanoid in its handless 27-DoF form, walking under Unitree's pretrained
12-DoF legs-only velocity policy in Isaac Sim, Gazebo and MuJoCo.

## Sources

| Part | Source | Version | License |
| --- | --- | --- | --- |
| Description: `urdf/h1_2.urdf.xacro`, `urdf/base_hw/h1_2.ros2_control.urdf` | `robots/h1_2_description/h1_2_handless.urdf` of [unitree_ros](https://github.com/unitreerobotics/unitree_ros) | `de7f712`, SHA-256 `e5dae04b4f16590d34a64d8bb9a0bcc2a24072f79b05ec4371d49866fb7228bd` | BSD-3-Clause |
| Meshes: the `meshes` submodule | `robots/h1_2_description/meshes` of unitree_ros, sparse checkout | `de7f712` | BSD-3-Clause |
| Walking policy `motion.pt` and its gains and default pose | `deploy/pre_train/h1_2/motion.pt` and `deploy/deploy_mujoco/configs/h1_2.yaml` of [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | `276801e`, SHA-256 of `motion.pt` `ea3003268d5d2e4b5004eb26d0969fbfdedced265ceeec7bf0b335309259cc80` | BSD-3-Clause |
| The by-name default pose and per-joint gains | `legged_gym/envs/h1_2/h1_2_config.py` of unitree_rl_gym | `276801e` | BSD-3-Clause |

The xacro keeps the URDF's links, joints, inertials, limits and collisions unchanged. It adds
the frame prefix to every name, rewrites the description's relative mesh paths to the submodule
and appends the ros2_control block, whose position state `initial_value`s are the policy's
standing pose (legs at its default angles, torso and arms at 0).

The H1-2 leg chain is six joints (hip yaw, hip pitch, hip roll, knee, ankle pitch, ankle roll),
not the H1's five: the ankle roll is separate from the ankle pitch. The deploy config's twelve
values are in that chain order, which `h1_2_config.py`'s by-name `default_joint_angles` confirms
(`left_hip_pitch_joint: -0.16`, `left_hip_roll_joint: 0`).

## Control

ros2_control holds `torso_joint` and the fourteen arm joints (shoulder pitch/roll/yaw, elbow,
wrist roll/pitch/yaw per arm) at 0 through `upper_body_controller`. The locomotion
sidecar started by `launch/bringup.launch.py` sends the policy's joint targets to
`policy_controller` every 20 ms control tick.

## Odometry

Odometry and the `odom` frame are the simulator's ground truth pose of the floating base.
The real robot estimates them, this model does not.

## Sensors

The URDF frames `lidar_link`, `camera_link` and `imu_link` carry the Mid-360 lidar, the D435
depth camera and an IMU from the component catalog (`assembly.yaml`).

## Policy Assembly Variants (`robot:=h1_2[policy=<name>]`)

- `policy=rl_gym` (default): 12-DOF `legs_only` TorchScript (`motion.pt`), keeping
  `upper_body_controller` active on the torso and arms.

**No shipped checkpoint actuates the arms.** The only H1-2 policy Unitree publishes is the
legs-only `rl_gym` TorchScript above. `unitree_rl_lab` at its pinned `4960b847` carries
whole-body deploy configs for `h1` and `h1_2` but publishes no exported ONNX for either. The
only ONNX in that repo is the G1's. No arm policy is substituted.
