import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from arena_robots.lever_door_opener import LeverDoorOpener, Phase
from geometry_msgs.msg import Twist, TwistStamped, Vector3, Wrench
from moveit_msgs.srv import ServoCommandType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from ros_gz_interfaces.msg import Contact, Contacts, JointWrench
from std_srvs.srv import Trigger

ROBOT_NS = "/arena/env_0/arena_env_node/ridgeback"


def _contacts(*forces: tuple[float, float, float], stamp_s: float = 0.0) -> Contacts:
    contact = Contact()
    for x, y, z in forces:
        contact.wrenches.append(JointWrench(body_1_wrench=Wrench(force=Vector3(x=x, y=y, z=z), torque=Vector3())))
    msg = Contacts()
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(stamp_s), int(round((stamp_s % 1.0) * 1e9))
    msg.contacts.append(contact)
    return msg


def _spin_until(executor: SingleThreadedExecutor, done: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
        if done():
            return True
    return False


@pytest.fixture
def opener():
    node = LeverDoorOpener()
    try:
        yield node
    finally:
        node.destroy_node()


def test_lever_door_opener_initialization(opener: LeverDoorOpener):
    assert opener._phase == Phase.IDLE
    assert opener.get_parameter("use_sim_time").value is True


def test_contact_force_counts_only_while_the_sequence_runs(opener: LeverDoorOpener):
    opener._on_contact(_contacts((3.0, 4.0, 0.0)))
    assert opener._contact_force == pytest.approx(5.0)
    assert opener._peak_force == 0.0

    opener._phase = Phase.PUSH_DOOR
    opener._on_contact(_contacts((3.0, 4.0, 0.0), (0.0, 0.0, 12.0), stamp_s=1.0))
    assert opener._contact_force == pytest.approx(17.0)
    assert opener._peak_force == pytest.approx(17.0)


def test_peak_force_averages_out_a_one_step_spike(opener: LeverDoorOpener):
    opener._phase = Phase.DESCEND_AND_PRESS
    for step in range(10):
        opener._on_contact(_contacts((0.0, 0.0, 10.0), stamp_s=1.0 + 0.02 * step))
    opener._on_contact(_contacts((0.0, 0.0, 60.0), stamp_s=1.19))
    assert opener._contact_force == pytest.approx(60.0)
    assert opener._peak_force == pytest.approx(10.0 + 50.0 / 11.0)


def test_open_is_refused_without_the_servo_and_stop_aborts(opener: LeverDoorOpener):
    resp = opener._on_open(Trigger.Request(), Trigger.Response())
    assert resp.success is False
    assert "switch_command_type" in resp.message
    assert opener._phase == Phase.IDLE

    resp = opener._on_stop(Trigger.Request(), Trigger.Response())
    assert resp.success is True
    assert opener._phase == Phase.ABORTED


@pytest.mark.parametrize("servo_accepts", [True, False])
def test_open_switches_the_servo_to_twist(opener: LeverDoorOpener, servo_accepts: bool):
    servo = Node("servo_node", namespace=ROBOT_NS)
    requested: list[int] = []

    def switch(req: ServoCommandType.Request, resp: ServoCommandType.Response) -> ServoCommandType.Response:
        requested.append(req.command_type)
        resp.success = servo_accepts
        return resp

    servo.create_service(ServoCommandType, "~/switch_command_type", switch)
    executor = SingleThreadedExecutor()
    executor.add_node(opener)
    executor.add_node(servo)
    try:
        assert _spin_until(executor, opener._switch_type_cli.service_is_ready)
        resp = opener._on_open(Trigger.Request(), Trigger.Response())
        assert resp.success is True
        assert opener._phase == Phase.APPROACH_ABOVE
        assert _spin_until(executor, lambda: bool(requested) and (servo_accepts or opener._phase == Phase.ABORTED))
        assert requested == [ServoCommandType.Request.TWIST]
        assert opener._phase == (Phase.APPROACH_ABOVE if servo_accepts else Phase.ABORTED)
    finally:
        executor.shutdown()
        servo.destroy_node()


def _metrics(opener: LeverDoorOpener, tmp_path: Path) -> dict:
    opener._metrics_path = str(tmp_path / "metrics.json")
    opener._report_and_save_metrics()
    return json.loads((tmp_path / "metrics.json").read_text())


def test_metrics_pass_within_the_ada_limits(opener: LeverDoorOpener, tmp_path: Path):
    opener._contact_data = True
    opener._peak_force = 12.5
    opener._contact_speed = 0.032
    data = _metrics(opener, tmp_path)
    assert data["peak_handle_force_n"] == 12.5
    assert data["force_pass"] is True
    assert data["contact_speed_mps"] == 0.032
    assert data["speed_pass"] is True
    assert data["verdict"] == "SUCCESS"
    assert data["reason"] == ""


def test_metrics_fail_over_the_force_limit(opener: LeverDoorOpener, tmp_path: Path):
    opener._contact_data = True
    opener._peak_force = 30.0
    opener._contact_speed = 0.02
    data = _metrics(opener, tmp_path)
    assert data["force_pass"] is False
    assert data["speed_pass"] is True
    assert data["verdict"] == "FAIL"


@pytest.mark.parametrize(("contact_data", "reason"), [(False, "no contact data"), (True, "no contact detected")])
def test_metrics_fail_without_a_measured_contact(opener: LeverDoorOpener, tmp_path: Path, contact_data: bool, reason: str):
    opener._contact_data = contact_data
    data = _metrics(opener, tmp_path)
    assert data["force_pass"] is False
    assert data["speed_pass"] is False
    assert data["verdict"] == "FAIL"
    assert data["reason"] == reason


def test_base_and_door_frame_commands_reach_their_topics(opener: LeverDoorOpener):
    opener._door_yaw = math.pi / 2
    listener = Node("door_frame_listener")
    base: list[Twist] = []
    arm: list[TwistStamped] = []
    listener.create_subscription(Twist, f"{ROBOT_NS}/cmd_vel", base.append, 10)
    listener.create_subscription(TwistStamped, f"{ROBOT_NS}/servo_node/delta_twist_cmds", arm.append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(opener)
    executor.add_node(listener)
    try:
        assert _spin_until(executor, lambda: opener._cmd_vel_pub.get_subscription_count() > 0 and opener._servo_pub.get_subscription_count() > 0)
        opener._send_base_vel(0.2, 0.0, 0.1)
        opener._send_door_servo_vel(0.1, 0.05, -0.03)
        assert _spin_until(executor, lambda: bool(base) and bool(arm))
    finally:
        executor.shutdown()
        listener.destroy_node()

    assert (base[0].linear.x, base[0].linear.y, base[0].angular.z) == pytest.approx((0.2, 0.0, 0.1), abs=1e-9)
    assert arm[0].header.frame_id == opener._ref_frame
    assert (arm[0].twist.linear.x, arm[0].twist.linear.y, arm[0].twist.linear.z) == pytest.approx((-0.05, 0.1, -0.03), abs=1e-9)
    assert opener._door_coords(8.0, 2.5) == pytest.approx((0.5, 0.0), abs=1e-9)
