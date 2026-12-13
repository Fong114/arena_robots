import json
import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from arena_robots.lever_door_opener import LeverDoorOpener
from geometry_msgs.msg import TransformStamped, Twist, TwistStamped, Vector3, Wrench
from moveit_msgs.srv import ServoCommandType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.msg import Contact, Contacts, JointWrench
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

ROBOT_NS = "/arena/env_0/arena_env_node/ridgeback"
MAP = "env_0/map"
DOOR = (8.0, 2.0)
LEVER = (7.91, 1.71, 1.01)
STEP_NS = 20_000_000

ForceModel = Callable[["Rig"], float | None]


def lever_force(press_n: float = 10.0, push_n: float | None = None) -> ForceModel:
    """Force on the wrist while it is over the lever and below its top, `push_n` once it is pressed past 6.6 cm."""

    def force(rig: "Rig") -> float | None:
        x, y, z = rig.ee_in_door_frame
        depth = LEVER[2] - z
        if not 0.0 < depth <= 0.1 or abs(y - LEVER[1]) > 0.04 or x < LEVER[0] - 0.04:
            return 0.0
        return press_n if push_n is None or depth < 0.066 else push_n

    return force


class Rig(Node):
    """Kinematic sim of the opener's world, the door frame turned by `world_yaw`: clock, diff-drive base, servo-driven tool point, wrist contact."""

    def __init__(self, force: ForceModel | None, servo_accepts: bool | None = True, world_yaw: float = 0.0) -> None:
        super().__init__("lever_door_rig")
        self.force = force
        self.servo_accepts = servo_accepts
        self.servo_requests: list[int] = []
        self.world_yaw = world_yaw
        self.ns = 0
        self.base = [*self.to_world(DOOR[0] - 0.58 - 0.6, DOOR[1]), world_yaw]
        self.arm = [*self.to_world(0.4, 0.0), 0.8]
        self.base_cmd = Twist()
        self.arm_cmd = TwistStamped()
        self.ee_parent = MAP
        self.hold_ee = False
        self.servo_gain = 1.0
        self.z_floor = -math.inf
        self.after_step: Callable[[Rig], None] = lambda rig: None
        self._clock = self.create_publisher(Clock, "/clock", 10)
        self._contact = self.create_publisher(Contacts, f"{ROBOT_NS}/arm/contact", 10)
        self._tf = TransformBroadcaster(self)
        self.create_subscription(Twist, f"{ROBOT_NS}/cmd_vel", self._on_base_cmd, 10)
        self.create_subscription(TwistStamped, f"{ROBOT_NS}/servo_node/delta_twist_cmds", self._on_arm_cmd, 10)
        if servo_accepts is not None:
            self.create_service(ServoCommandType, f"{ROBOT_NS}/servo_node/switch_command_type", self._on_switch)

    def to_world(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.world_yaw), math.sin(self.world_yaw)
        return (c * x - s * y, s * x + c * y)

    def opener_params(self) -> list[Parameter]:
        door, lever = self.to_world(*DOOR), self.to_world(*LEVER[:2])
        return [Parameter(name, value=value) for name, value in (("door_x", door[0]), ("door_y", door[1]), ("door_yaw", self.world_yaw), ("lever_x", lever[0]), ("lever_y", lever[1]))]

    @property
    def ee_in_door_frame(self) -> tuple[float, float, float]:
        x, y, z = self.ee
        c, s = math.cos(self.world_yaw), math.sin(self.world_yaw)
        return (c * x + s * y, -s * x + c * y, z)

    @property
    def t(self) -> float:
        return self.ns * 1e-9

    @property
    def ee(self) -> tuple[float, float, float]:
        return (self.base[0] + self.arm[0], self.base[1] + self.arm[1], self.arm[2])

    def _on_base_cmd(self, msg: Twist) -> None:
        self.base_cmd = msg

    def _on_arm_cmd(self, msg: TwistStamped) -> None:
        self.arm_cmd = msg

    @property
    def ticked(self) -> bool:
        """Whether the opener has commanded the arm at the current sim time."""
        stamp = self.arm_cmd.header.stamp
        return stamp.sec * 1_000_000_000 + stamp.nanosec >= self.ns

    def _on_switch(self, req: ServoCommandType.Request, resp: ServoCommandType.Response) -> ServoCommandType.Response:
        self.servo_requests.append(req.command_type)
        resp.success = bool(self.servo_accepts)
        return resp

    def step(self) -> None:
        dt = STEP_NS * 1e-9
        self.ns += STEP_NS
        v, wz = self.base_cmd.linear.x, self.base_cmd.angular.z
        self.base[0] += v * math.cos(self.base[2]) * dt
        self.base[1] += v * math.sin(self.base[2]) * dt
        self.base[2] += wz * dt
        lin = self.arm_cmd.twist.linear
        gain = self.servo_gain
        self.arm = [self.arm[0] + gain * lin.x * dt, self.arm[1] + gain * lin.y * dt, max(self.arm[2] + gain * lin.z * dt, self.z_floor)]
        stamp = Clock()
        stamp.clock.sec, stamp.clock.nanosec = divmod(self.ns, 1_000_000_000)
        self._clock.publish(stamp)
        self._tf.sendTransform([self._transform("env_0/ridgeback/base_link", MAP, (self.base[0], self.base[1], 0.0), self.base[2], stamp), self._transform("env_0/ridgeback/arm_tool0", self.ee_parent, self.ee, 0.0, stamp)])
        force = self.force(self) if self.force is not None else None
        if force is not None:
            contacts = Contacts()
            contacts.header.stamp = stamp.clock
            contacts.contacts.append(Contact(wrenches=[JointWrench(body_1_wrench=Wrench(force=Vector3(z=force), torque=Vector3()))]))
            self._contact.publish(contacts)
        self.after_step(self)

    @staticmethod
    def _transform(child: str, parent: str, xyz: tuple[float, float, float], yaw: float, stamp: Clock) -> TransformStamped:
        tf = TransformStamped()
        tf.header.stamp = stamp.clock
        tf.header.frame_id = parent
        tf.child_frame_id = child
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = xyz
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return tf


class Harness:
    def __init__(self, opener: LeverDoorOpener, rig: Rig, metrics: Path) -> None:
        self.opener, self.rig, self.metrics = opener, rig, metrics
        self.executor = SingleThreadedExecutor()
        self._ticking = True
        self.executor.add_node(opener)
        self.executor.add_node(rig)
        self._open = rig.create_client(Trigger, "/lever_door_opener/open")
        self._stop = rig.create_client(Trigger, "/lever_door_opener/stop")

    def pump(self, steps: int = 1) -> None:
        for _ in range(steps):
            self.rig.step()
            deadline = time.monotonic() + (0.1 if self._ticking else 0.01)
            while not self.rig.ticked and time.monotonic() < deadline:
                self.executor.spin_once(timeout_sec=0.005)
            self._ticking = self.rig.ticked

    def call(self, service: str) -> Trigger.Response:
        client = self._open if service == "open" else self._stop
        deadline = time.monotonic() + 5.0
        while not client.service_is_ready() and time.monotonic() < deadline:
            self.pump()
        future = client.call_async(Trigger.Request())
        while not future.done() and time.monotonic() < deadline:
            self.pump()
        result = future.result()
        assert result is not None
        return result

    def run_until_metrics(self, sim_s: float = 60.0) -> dict:
        start = self.rig.t
        while not self.metrics.exists() and self.rig.t - start < sim_s:
            self.pump()
        assert self.metrics.exists(), f"no metrics after {sim_s} s of sim time"
        return json.loads(self.metrics.read_text())

    def close(self) -> None:
        self.executor.shutdown()


@pytest.fixture
def make_harness(tmp_path: Path) -> Iterator[Callable[..., Harness]]:
    made: list[Harness] = []

    def make(force: ForceModel | None = None, servo_accepts: bool | None = True, world_yaw: float = 0.0, drive_duration: float = 7.5) -> Harness:
        metrics = tmp_path / "metrics.json"
        rig = Rig(force, servo_accepts, world_yaw)
        harness = Harness(LeverDoorOpener([Parameter("metrics_file", value=str(metrics)), Parameter("drive_duration", value=drive_duration), *rig.opener_params()]), rig, metrics)
        harness.pump(10)
        made.append(harness)
        return harness

    yield make
    for harness in made:
        harness.close()
        harness.opener.destroy_node()
        harness.rig.destroy_node()


def test_opener_runs_on_sim_time(make_harness: Callable[..., Harness]):
    assert make_harness().opener.get_parameter("use_sim_time").value is True


def test_open_is_refused_without_the_servo_and_stop_aborts(make_harness: Callable[..., Harness]):
    harness = make_harness(servo_accepts=None)
    resp = harness.call("open")
    assert resp.success is False
    assert "switch_command_type" in resp.message
    resp = harness.call("stop")
    assert resp.success is True
    assert resp.message == "Aborted"


@pytest.mark.parametrize("servo_accepts", [True, False])
def test_open_switches_the_servo_to_twist(make_harness: Callable[..., Harness], servo_accepts: bool):
    harness = make_harness(servo_accepts=servo_accepts)
    assert harness.call("open").success is True
    harness.pump(20)
    assert harness.rig.servo_requests == [ServoCommandType.Request.TWIST]
    again = harness.call("open")
    assert again.success is not servo_accepts
    assert again.message == ("Busy in APPROACH_ABOVE" if servo_accepts else "Arm opening sequence started")


def test_a_run_passes_within_the_ada_limits(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert data["peak_handle_force_n"] == pytest.approx(10.0)
    assert data["force_pass"] is True
    assert data["contact_speed_mps"] == pytest.approx(0.03)
    assert data["speed_pass"] is True
    assert data["verdict"] == "SUCCESS"
    assert data["reason"] == ""


def test_a_run_fails_over_the_force_limit(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0, push_n=30.0))
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert data["peak_handle_force_n"] == pytest.approx(30.0)
    assert data["force_pass"] is False
    assert data["speed_pass"] is True
    assert data["verdict"] == "FAIL"


def test_peak_force_averages_out_a_one_step_spike(make_harness: Callable[..., Harness]):
    spiked: list[float] = []
    press = lever_force(10.0)

    def force(rig: Rig) -> float | None:
        value = press(rig)
        if value and not spiked and LEVER[2] - rig.ee[2] > 0.03:
            spiked.append(rig.t)
            return 60.0
        return value

    harness = make_harness(force=force)
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert spiked
    assert 10.0 + 50.0 / 12.0 <= data["peak_handle_force_n"] <= 10.0 + 50.0 / 10.0
    assert data["force_pass"] is True


def test_contact_before_open_does_not_count(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lambda rig: 100.0)
    harness.pump(20)
    harness.rig.force = lever_force(10.0)
    harness.pump(5)
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert data["peak_handle_force_n"] == pytest.approx(10.0)


def test_contact_speed_is_taken_at_the_first_contact_in_any_phase(make_harness: Callable[..., Harness]):
    press = lever_force(10.0)
    bumped: list[float] = []

    def force(rig: Rig) -> float | None:
        if not bumped and rig.ee[2] > 0.9:
            bumped.append(rig.t)
            return 5.0
        return press(rig)

    harness = make_harness(force=force)
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert bumped
    assert data["contact_speed_mps"] == pytest.approx(0.15)
    assert data["speed_pass"] is False
    assert data["verdict"] == "FAIL"


@pytest.mark.parametrize(("force", "reason"), [(None, "no contact data"), (lambda rig: 0.0, "no contact detected")])
def test_a_run_fails_without_a_measured_contact(make_harness: Callable[..., Harness], force: ForceModel | None, reason: str):
    harness = make_harness(force=force)
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert data["force_pass"] is False
    assert data["speed_pass"] is False
    assert data["verdict"] == "FAIL"
    assert data["reason"] == reason


def test_the_press_reaches_its_depth_on_an_arm_slower_than_commanded(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    harness.rig.servo_gain = 0.5
    depths: list[float] = []

    def depth_at_push(rig: Rig) -> None:
        if not depths and rig.arm_cmd.twist.linear.x > 0.05:
            depths.append(LEVER[2] - rig.ee[2])

    harness.rig.after_step = depth_at_push
    assert harness.call("open").success is True
    assert harness.run_until_metrics(90.0)["verdict"] == "SUCCESS"
    assert depths[0] >= 0.065


def test_a_stuck_lever_aborts_the_press(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    harness.rig.z_floor = LEVER[2] - 0.03
    assert harness.call("open").success is True
    harness.pump(int(30e9 / STEP_NS))
    assert harness.call("open").message == "Arm opening sequence started"
    assert not harness.metrics.exists()


def teleport_when(started: Callable[[Rig], bool]) -> Callable[[Rig], None]:
    """Move the base 2 m back along the door axis, as an episode reset does, once `started` holds, and crash the wrist 0.5 s later."""
    moved: list[float] = []

    def step(rig: Rig) -> None:
        if not moved and started(rig):
            moved.append(rig.t)
            rig.base[0] -= 2.0 * math.cos(rig.base[2])
            rig.base[1] -= 2.0 * math.sin(rig.base[2])
        elif moved and rig.t - moved[0] > 0.5:
            rig.force = lambda rig: 500.0

    return step


def test_a_reset_after_the_drive_through_finishes_the_run_without_the_crash(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    harness.rig.after_step = teleport_when(lambda rig: rig.base_cmd.linear.x == pytest.approx(0.35))
    assert harness.call("open").success is True
    data = harness.run_until_metrics()
    assert data["verdict"] == "SUCCESS"
    assert data["peak_handle_force_n"] == pytest.approx(10.0)


def test_a_reset_during_the_push_aborts_the_run(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    harness.rig.after_step = teleport_when(lambda rig: rig.arm_cmd.twist.linear.x > 0.05)
    assert harness.call("open").success is True
    harness.pump(int(30e9 / STEP_NS))
    assert harness.call("open").message == "Arm opening sequence started"
    assert not harness.metrics.exists()


def test_a_short_tool_frame_outage_late_in_a_phase_does_not_abort(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    assert harness.call("open").success is True
    opened = harness.rig.t

    def outage(rig: Rig) -> None:
        rig.ee_parent = "env_0/elsewhere" if 5.2 <= rig.t - opened < 6.2 else MAP

    harness.rig.after_step = outage
    assert harness.run_until_metrics()["verdict"] == "SUCCESS"


def test_a_long_tool_frame_outage_aborts(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0))
    assert harness.call("open").success is True
    harness.rig.ee_parent = "env_0/elsewhere"
    harness.pump(int(4.5e9 / STEP_NS))
    assert harness.call("open").message == "Busy in APPROACH_ABOVE"
    harness.pump(int(1.0e9 / STEP_NS))
    assert harness.call("open").message == "Arm opening sequence started"
    assert not harness.metrics.exists()


def test_the_drive_through_ends_without_the_tool_frame(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0), drive_duration=2.0)
    assert harness.call("open").success is True

    def drop_tool_frame_while_driving(rig: Rig) -> None:
        if rig.base_cmd.linear.x == pytest.approx(0.35):
            rig.ee_parent = "env_0/elsewhere"

    harness.rig.after_step = drop_tool_frame_while_driving
    assert harness.run_until_metrics()["verdict"] == "SUCCESS"


def test_a_door_turned_a_quarter_pushes_along_its_own_axis(make_harness: Callable[..., Harness]):
    harness = make_harness(force=lever_force(10.0), world_yaw=math.pi / 2)
    base: list[Twist] = []
    arm: list[TwistStamped] = []
    harness.rig.create_subscription(Twist, f"{ROBOT_NS}/cmd_vel", base.append, 10)
    harness.rig.create_subscription(TwistStamped, f"{ROBOT_NS}/servo_node/delta_twist_cmds", arm.append, 10)
    assert harness.call("open").success is True
    assert harness.run_until_metrics()["verdict"] == "SUCCESS"
    assert {round(msg.linear.x, 3) for msg in base} >= {0.12, 0.35}
    assert all(msg.header.frame_id == MAP for msg in arm)
    assert any(msg.twist.linear.z == pytest.approx(-0.03) for msg in arm)
    assert any(msg.twist.linear.y == pytest.approx(0.10, abs=0.01) and abs(msg.twist.linear.x) < 0.1 and msg.twist.linear.z != 0.0 for msg in arm)
    assert harness.rig.ee_in_door_frame[0] > DOOR[0]
