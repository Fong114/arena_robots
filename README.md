# arena_robots

Per-robot configuration, URDFs, and meshes for Arena, plus the launch-side of
navigation adapters. Everything robot-related that simulators and task-generator
consume lives here.

## Guides

- [Adding a robot](arena_robots/robots/README.md): directory layout, required
  YAMLs, how meshes are fetched, validation.
- [Navigation adapters](arena_robots/launch/adapters/README.md): Adapter ABC,
  selection via `mobile:`/`arm:` in setup YAML, adding a new one.
- [Robot setup files](arena_robots/config/setup/README.md): `robot_setup.yaml`
  schema for listing robots to spawn in a scenario.
- [Task kinds](arena_robots/arena_robots/task_server_handlers/README.md):
  `task_server` endpoints, `TaskKind` registry, adding a new kind.

## CLI

The `arena feature robots` CLI manages per-robot submodules (meshes + upstream
deps):

```
arena feature robots ls                 # [x] ready / [ ] pending per robot
arena feature robots add <name...>      # fetch robot's submodules
arena feature robots add --all          # fetch every robot
arena feature robots rm [-f] <name...>  # deinit robot's submodules (-f: shared paths too)
arena feature robots check [--all]      # verify package:// URIs resolve
arena feature robots check --sim <name...|--all> [sim:=...]  # drive each robot through map_empty's preflight scenario, verdict wedged/weak/ok
arena feature robots update             # refresh initialized submodules
```

Robot-owning submodules are identified hybrid: either the path begins with
`arena_robots/arena_robots/robots/<name>/`, or the submodule entry in
`.gitmodules` carries a `robot = <name>` attribute. Mesh assets live in
individual repos under [github.com/arena-robots](https://github.com/arena-robots).

## Internals

Two `Identifier` types from `arena_simulation_setup.tree` are the entry
points for everything downstream:

- **`RobotIdentifier`** ([Robot.py](arena_robots/arena_robots/Robot.py)): resolves a
  robot name to its directory via `SimplePathResolver` pointed at
  `get_package_share_path('arena_robots') / 'robots'`, and `.load()` returns
  a `RobotView` that lazy-reads `model_params.yaml` / `control.yaml` /
  `caps.yaml` and exposes a `ModelWrapper` covering URDF
  and USD. Cap advertisement is derived from the sections of `caps.yaml`, see the
  [robot-authoring guide](arena_robots/robots/README.md).
- **`RobotSetupIdentifier`** ([SetupFile.py](arena_robots/arena_robots/SetupFile.py)):
  resolves a setup name to `config/setup/<name>.yaml` and returns a
  `list[Config]`, one per spawned instance (after `count` expansion). See
  the [setup files guide](arena_robots/config/setup/README.md).

Both `Identifier`s are registered at import time, so third-party code can
use them by name without touching this package's filesystem layout
directly.

The robot audio contract shared by acoustic simulators and hearing stacks
lives here too: [audio.py](arena_robots/arena_robots/audio.py) holds the
microphone array geometry (`ArraySpec`, presets in `config/audio/arrays/`),
level math, `gcc_phat` and the `<robot>/audio/<stream>` topic names, and
[fleet.py](arena_robots/arena_robots/fleet.py) binds `RobotFleet` members
to their model-derived frames, odometry topics and drivetrain facts.
Audio travels as `arena_robots_msgs/AudioFrame`, sound detections as
`arena_robots_msgs/SoundDetection`, and `type: audio` (`SensorType.AUDIO`) is
the sensor type of a microphone array in a robot's `sensors:` list.

## Driving a robot standalone

Launch, CLI, and Python examples for sending goals to a robot without
task_generator: see [DRIVING.md](DRIVING.md).

## Lever door opener

`lever_door_opener` ([lever_door_opener.py](arena_robots/arena_robots/lever_door_opener.py)) parks a
mobile manipulator in front of a latched lever door, presses the lever with the arm, pushes the door
open, retracts the arm and drives the base through. It drives the arm through MoveIt Servo twists
and the base through `cmd_vel`, so it needs an arm whose cap enables `moveit.servo` (the
`ridgeback_plus` preset) and the wrist contact sensor, which only MuJoCo publishes. It is not part of
any launch file: start it by hand next to a running env, then trigger it.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `robot_namespace` | `/arena/env_0/arena_env_node/ridgeback` | namespace of the robot's `cmd_vel`, `servo_node` and `arm/contact` |
| `env_frame_prefix` | `env_0` | TF prefix of the env, the default `reference_frame` is `<prefix>/map` |
| `robot_frame_prefix` | `env_0/ridgeback` | TF prefix of the robot, the defaults of `ee_frame` (`arm_tool0`) and `base_frame` (`base_link`) hang off it |
| `door_x`, `door_y`, `door_yaw` | `8.0`, `2.0`, `0.0` | center of the door opening and the direction it opens in, in `reference_frame` |
| `base_standoff` | `0.58` | distance of the base from the door plane while the arm presses the lever |
| `lever_x`, `lever_y`, `lever_z` | `7.91`, `1.71`, `1.01` | lever handle target |
| `approach_clearance` | `0.05` | height above the handle the arm approaches to before it presses |
| `push_distance` | `0.65` | how far the arm pushes the door open |
| `drive_duration` | `7.5` | seconds the base drives through the opening |
| `metrics_file` | `/opt/arena_ws/data/lever_door_metrics.json` | where a finished run writes its metrics |

`~/open` (`std_srvs/Trigger`) starts a run and is refused while one is in progress or while the
servo's `switch_command_type` service is missing, `~/stop` stops the arm and the base and aborts the
run. A run that finishes writes the ADA check to `metrics_file`: the peak handle force (a 0.2 s
moving average of the wrist contact force, limit 22 N), the contact speed (the commanded end-effector
speed at the first wrist contact, limit 0.05 m/s), a pass flag for each, `verdict` (`SUCCESS` or
`FAIL`) and a `reason` when no contact was measured. An aborted run logs its reason and writes no
metrics. An episode reset that moves the robot ends a run in its drive through with the metrics
gathered before it and aborts a run in any earlier phase.

The `lever_door_testbed` world holds the door at the defaults above, its scenarios `pose_1`,
`pose_2` and `pose_3` start the robot in front of it on the door axis or off it to either side, and
the episode's robot phase completes once the robot is in the hall behind the door:

```
arena launch sim:=mujoco world:=lever_door_testbed robot:=ridgeback_plus task.robots:=scenario task.obstacles:=scenario task.scenario.file:=pose_1
ros2 run arena_robots lever_door_opener
ros2 service call /lever_door_opener/open std_srvs/srv/Trigger
```
