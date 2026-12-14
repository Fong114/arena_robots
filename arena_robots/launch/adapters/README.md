# Bringup adapter launch files

This directory contains per-bringup-kind launch files. They are implementation
details of `arena_robots.bringup.*` classes, not public entry points.

The public entry point is [`launch/bringup.launch.py`](../bringup.launch.py).
Users invoke that file; it selects and includes the appropriate file here based
on the `bringup` argument.

## Files

### `nav2.launch.py`

Internals of `arena_robots.bringup.nav2.Nav2Bringup`. Instantiates a full nav2
stack (map server, AMCL, planner, controller, bt_navigator, lifecycle manager)
in the given namespace. Accepts launch arguments for planner selection
(`global_planner`, `local_planner`, `inter_planner`), sim time, costmap frame,
and an optional `arena_env_node` name for map topic remapping (empty
string = no remap, which is the standalone default). The companion
`env_namespace` arg (the env-root namespace, e.g. `/arena/env_0`) is
plumbed through identically and is used for env-intrinsic topics that do
not live under `arena_env_node`, such as `door_mask` for
`nav2_mask_overlay_layer`. Planner selection is
typically driven from
[cap-scoped overrides](../../../../arena_bringup/BRINGUP.md#cap-scoped-overrides)
at launch (`robot.mobile.local_planner:=teb`, etc.) which the task-generator
forwards to this launch file. `params_overlay` names a YAML file (a bare name
resolves to `config/nav2/overlays/<name>.yaml`) merged over `nav2.yaml`. Its
top-level `substitutions:` mapping is instead merged over the planner configs,
where `${...}` values such as `controller_plugins_dict` come from.

The `follow_point` interplanner uses `GoalUpdater` and replans at 5 Hz over
the full path. The `follow_dynamic` overlay sets the local voxel decay to 1 s;
`follow_dynamic_rpp` also enables velocity-scaled RPP lookahead.

`mapping` picks the global costmap's map (`robot.mobile.mapping:=slam`).
`static` (default) reads the env's map server under `arena_env_node`. `slam` starts
`slam_toolbox` with [`config/nav2/slam.yaml`](../../config/nav2/slam.yaml) on the
robot's first laserscan sensor and reads its `<namespace>/map`, so the map grows
while the robot drives. It only maps: poses come from the simulator's `map -> base`
(so the map stays in the env's frame on every level of a stacked world), it matches
no scans and publishes no TF, and the simulator keeps `map -> odom`. Nav2's lifecycle
manager brings `slam_toolbox` up before the costmaps, and its absolute `/map` and
`/map_metadata` are remapped into the robot's namespace.

Velocity commands run through a chain of stamped topics inside nav2
(`enable_stamped_cmd_vel` in [`nav2.yaml`](../../config/nav2/nav2.yaml)):
`controller_server` -> `cmd_vel_nav` -> `velocity_smoother` ->
`cmd_vel_smoothed` (where `behavior_server` also publishes) ->
`collision_monitor` -> `cmd_vel_monitored` -> `twist_unstamper` -> `cmd_vel`.
`cmd_vel` stays the robot's public `Twist` topic. In `train_mode` the
`collision_monitor` output goes to `cmd_vel_sink` and no `twist_unstamper`
runs, so the RL agent's `cmd_vel` is the only command.

Every robot slows near obstacles to the speed `v` that stops it within 0.25 m, `v*t + v^2/(2a) = 0.25`,
with `a` the linear `acceleration_limits` of its mobile cap (else its base `limits.acceleration`) and `t` one scan period of its first lidar
(`update_rate` of the URDF sensor) plus one `controller_frequency` period. `clearance_zone` in
[`nav2.py`](../../arena_robots/nav2.py) grows the footprint by 0.25 m plus the braking distance from top
speed down to `v`. While the scan or cloud puts points in that zone, `collision_monitor` caps the base at
`v` and `clearance_speed_relay` sends the same limit to the controller on `speed_limit`, so every nav2
controller plans at the speed it gets. The limit lifts after 10 clear readings of `collision_detector`.
A robot without a finite linear acceleration limit, or with a top speed below `v`, gets no zone. The
hearing overlay points the controller at `hearing/speed_limit`, so with it only the `collision_monitor`
cap applies.

`base_frame` is the robot's effective `body.base_frame`, passed by `Nav2Bringup` and `DrlBringup`.

`mobile_caps` and `sensors_json` are required. `mobile_caps` is the effective `mobile` cap of the
instance, written by `Nav2Bringup` and `DrlBringup` (`Bringup.planner_launch_arguments`) to the
content-addressed temp YAML `arena_robots/mobile_caps_<sha256>.yaml` in the temp dir, with the laser block
of the rendered URDF. `sensors_json` is the instance's effective sensors with their URDF geometry, the only
source of the costmap observation sources. [`global_planner/nav2.launch.py`](../global_planner/nav2.launch.py)
forwards both arguments to this file.

### `arm/moveit.launch.py`

Internals of `arena_robots.bringup.arm.moveit.MoveItArmBringup`. Starts one
`move_group` for the arm instance named by `instance` (empty = the only arm).
`request_json` carries the instance request (`parts` with their xacro arguments,
`frames`, cap overrides, `InstanceRequest.dumps()`), from which `build_moveit_params`
resolves the effective arm caps and, for an instance that overrides `arm.<mount>.joint_limits`,
writes the effective joint limits in place of the component's file.

### `none.launch.py`

Internals of `arena_robots.bringup.none.NoneBringup`. Spins up no navigation
stack. The `task_server` will publish goals directly to a goal-pose topic.
Use this for robots driven by an external planner that subscribes to a goal
topic.

## Adding a new bringup kind

Create `<kind>.launch.py` here, then add a `Bringup` subclass in
`arena_robots/arena_robots/arena_robots/bringup/<cap>/<kind>.py` whose
`_launch_actions()` includes this file. Implement handlers under
`arena_robots/arena_robots/arena_robots/task_server_handlers/<task_kind>/`
and declare them on the `Bringup` subclass via a `task_handlers: ClassVar`
mapping `TaskKind` to a zero-arg loader function. The `task_server` reads
that mapping directly, no central registry to update.
