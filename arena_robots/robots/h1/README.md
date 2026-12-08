# Unitree H1

The Unitree H1 classic humanoid, 19 DoF, walking under Unitree's pretrained 10-DoF legs-only
velocity policy in Isaac Sim, Gazebo and MuJoCo.

## Sources

| Part | Source | Version | License |
| --- | --- | --- | --- |
| Description: `urdf/h1.urdf.xacro`, `urdf/base_hw/h1.ros2_control.urdf` | `robots/h1_description/urdf/h1.urdf` of [unitree_ros](https://github.com/unitreerobotics/unitree_ros) | `de7f712`, SHA-256 `ebd495cba7887406c406b8441a5e2dd712f8da91dcb60e7b099cbfa3adf2efa5` | BSD-3-Clause |
| Meshes: the `meshes` submodule | `robots/h1_description/meshes` of unitree_ros, sparse checkout | `de7f712` | BSD-3-Clause |
| Walking policy `motion.pt` and its gains and default pose | `deploy/pre_train/h1/motion.pt` and `deploy/deploy_mujoco/configs/h1.yaml` of [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | `276801e`, SHA-256 of `motion.pt` `44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb` | BSD-3-Clause |
| Trained command ranges and the drive train terms' model neutral pose | `legged_gym/envs/h1/h1_config.py` and `resources/robots/h1/h1.xml` of unitree_rl_gym | `276801e` | BSD-3-Clause |

The xacro keeps the URDF's links, joints, inertials, limits and collisions unchanged. It adds
the frame prefix to every name, points the meshes at the submodule and appends the
ros2_control block, whose position state `initial_value`s are the policy's standing pose
(legs at its default angles, torso and arms at 0). The leg gains in `config/policies/rl_gym.yaml`
`assembly.drives` are the deploy config's, and armature 0.01 and friction loss 0.1 are the
MuJoCo model's default joint class.

The classic URDF has one ankle joint per leg (pitch only) and a five-joint leg chain in
hip-yaw, hip-roll, hip-pitch, knee, ankle order, unlike the G1's hip-pitch-first six-joint
chain.

## Control

ros2_control holds `torso_joint` and the eight arm joints at 0 through `upper_body_controller`.
The locomotion sidecar started by `launch/bringup.launch.py` sends the policy's joint targets to
`policy_controller` every 20 ms control tick.

## Odometry

Odometry and the `odom` frame are the simulator's ground truth pose of the floating base.
The real robot estimates them, this model does not.

## Sensors

The URDF frames `mid360_link`, `d435_left_imager_link` and `imu_link` carry the Mid-360 lidar,
the D435 depth camera and an IMU from the component catalog (`assembly.yaml`). The IMU sits on
the torso rather than the pelvis because the description carries no pelvis IMU frame. The
torso joint is held at 0, so the torso frame and the pelvis frame differ only by that joint's
commanded yaw.

## Policy Assembly Variants (`robot:=h1[policy=<name>]`)

- `policy=rl_gym` (default): 10-DOF `legs_only` TorchScript (`motion.pt`), keeping
  `upper_body_controller` active on the torso and arms.

No second family is offered. `unitree_rl_lab` at its pinned `4960b847` publishes
`deploy/robots/h1/config/config.yaml` and C++ deploy sources but no exported velocity
checkpoint (`deploy/robots/h1/` carries no `policy/.../exported/policy.onnx`, while
`g1_29dof` does), so there is no H1 whole-body ONNX policy to run. No weight is substituted.
