"""Robot- and policy-agnostic ROS 2 policy runner sidecar."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypedDict

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState

from arena_legged.backends import PolicyBackend, create_backend
from arena_legged.contract import PolicyContract, load_policy_contract, validate_sim_tick, validate_urdf_joints
from arena_legged.state import LeggedState
from arena_legged.weights import resolve_weights

LOCKSTEP_CHANNEL_NAME = "legged_action"
LOCKSTEP_MSG_TYPE = "sensor_msgs/msg/JointState"
_REGISTER_SERVICE = "/arena/sim_lifecycle/lockstep/register"
STAMP_TOLERANCE_S = 1e-6
"""Clock resolution between /clock and sensor stamps of the same instant."""
SENSOR_WAIT_REPORT_S = 10.0
"""Wall seconds between warnings while no joint state and IMU sample of one instant has reached the runner."""
UNPAIRED_WAIT_S = 0.1
"""Wall seconds an IMU sample waits for a joint state of its stamp before an older joint state serves."""
SENSOR_BUFFER_LEN = 64
"""Samples kept per sensor stream until the other stream's sample of the same stamp arrives."""

_logger = logging.getLogger("arena_legged.policy_runner")


class LockstepChannelSpec(TypedDict):
    """Registration fields of one hard lockstep channel."""

    name: str
    topic: str
    type: str
    period_s: float
    hard: bool


class DeregisterPayload(TypedDict):
    """Registration payload that carries no channels and so removes the caller from the gate."""

    caller: str
    env: str
    channels: list[LockstepChannelSpec]


def stamp_tuple(msg: JointState | Imu) -> tuple[int, int]:
    """Return (sec, nanosec) tuple for exact tick matching."""
    return (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))


def stamp_sec(stamp: tuple[int, int]) -> float:
    """Convert (sec, nanosec) tuple to float seconds."""
    return stamp[0] + stamp[1] * 1e-9


def build_deregister_payload(caller: str, env_ns: str) -> DeregisterPayload:
    """Return empty-channel lockstep registration payload that deregisters caller on fault."""
    return {"caller": caller, "env": env_ns, "channels": []}


def lockstep_channel_spec(namespace: str, control_dt_s: float) -> LockstepChannelSpec:
    """Return LockstepChannel registration fields at contract.control_dt_s for this robot namespace."""
    ns = namespace.rstrip("/")
    topic = f"{ns}/legged/action" if ns else "/legged/action"
    return {
        "name": LOCKSTEP_CHANNEL_NAME,
        "topic": topic,
        "type": LOCKSTEP_MSG_TYPE,
        "period_s": float(control_dt_s),
        "hard": True,
    }


def _extract_imu_leaf(frame_id: str) -> str:
    return frame_id.lstrip("/").split("/")[-1]


@dataclass(slots=True)
class PolicyStepEngine:
    """Stateful tick-matching, reset-gating, deadline tracking, and PolicyBackend driver."""

    contract: PolicyContract
    backend: PolicyBackend
    on_publish: Callable[[JointState], None] | None = None
    on_fault: Callable[[str], None] | None = None
    resetting: bool = False
    failed: bool = False
    armed: bool = True
    min_valid_stamp_sec: float | None = None
    missed_deadlines: int = 0
    _joint_states: dict[tuple[int, int], JointState] = field(default_factory=dict)
    _imus: dict[tuple[int, int], Imu] = field(default_factory=dict)
    _cmd_vel: Twist = field(default_factory=Twist)
    cmd_vel_timeout_s: float = 0.5
    cmd_vel_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    _cmd_vel_t: float | None = None
    _last_stepped_key: tuple[int, int] | None = None
    _last_stepped_t: float | None = None

    def on_cmd_vel(self, msg: Twist) -> None:
        """Record latest planar velocity command."""
        self._cmd_vel = msg
        self._cmd_vel_t = None

    def _command(self, t_sec: float) -> tuple[float, float, float]:
        """The velocity command at sim time `t_sec`: zero once it is older than the timeout, clipped to the command range."""
        if self._cmd_vel_t is None:
            self._cmd_vel_t = t_sec
        if t_sec - self._cmd_vel_t > self.cmd_vel_timeout_s:
            return (0.0, 0.0, 0.0)
        cmd = (float(self._cmd_vel.linear.x), float(self._cmd_vel.linear.y), float(self._cmd_vel.angular.z))
        if self.cmd_vel_limits is None:
            return cmd
        vx, vy, wz = (min(max(value, low), high) for value, (low, high) in zip(cmd, self.cmd_vel_limits, strict=True))
        return (vx, vy, wz)

    def on_reset_start(self, sim_time_sec: float) -> None:
        """Suspend publishing, reset the backend, drop the last velocity command, and ignore every sample stamped before the reset began."""
        self.resetting = True
        self.min_valid_stamp_sec = sim_time_sec
        self._cmd_vel = Twist()
        self._last_stepped_key = None
        self._last_stepped_t = None
        self.backend.reset()

    def on_reset_end(self) -> JointState | None:
        """Re-arm tick matching after an episode reset: step on the newest pair stamped after the reset began, else hold the standing pose."""
        self.resetting = False
        self._last_stepped_key = None
        self._last_stepped_t = None
        if self.failed or not self.armed:
            return None
        floor = self.min_valid_stamp_sec
        fresh = [key for key in self._joint_states.keys() & self._imus.keys() if floor is None or stamp_sec(key) > floor + STAMP_TOLERANCE_S]
        if fresh:
            return self._try_step(max(fresh))
        return self._hold_standing()

    def _hold_standing(self) -> JointState | None:
        floor = self.min_valid_stamp_sec
        stamps = [key for key in (*self._joint_states, *self._imus) if floor is None or stamp_sec(key) >= floor - STAMP_TOLERANCE_S]
        if not stamps:
            return None
        key = max(stamps)
        self._last_stepped_key = key
        out = JointState()
        out.header.stamp.sec, out.header.stamp.nanosec = key
        out.name = list(self.contract.joint_names)
        out.position = [float(angle) for angle in self.contract.default_angles]
        if self.on_publish is not None:
            self.on_publish(out)
        return out

    def on_joint_state(self, msg: JointState) -> JointState | None:
        """Buffer JointState by stamp and step when matching Imu has arrived."""
        key = stamp_tuple(msg)
        self._joint_states[key] = msg
        if len(self._joint_states) > SENSOR_BUFFER_LEN:
            del self._joint_states[min(self._joint_states)]
        if self.resetting or self.failed or not self.armed:
            return None
        return self._try_step(key)

    def on_imu(self, msg: Imu) -> JointState | None:
        """Buffer Imu by stamp and step when matching JointState has arrived."""
        key = stamp_tuple(msg)
        self._imus[key] = msg
        if len(self._imus) > SENSOR_BUFFER_LEN:
            del self._imus[min(self._imus)]
        if self.resetting or self.failed or not self.armed:
            return None
        return self._try_step(key)

    def on_armed(self) -> JointState | None:
        """Open the lockstep gate and step on the newest pair buffered while the engine was unarmed."""
        self.armed = True
        return self._step_newest()

    def newest_imu(self) -> tuple[int, int] | None:
        """Stamp of the newest IMU sample no step has used."""
        return max(self._imus, default=None)

    def step_unpaired(self) -> JointState | None:
        """Step on the newest IMU sample with a joint state at most one control period older."""
        key = self.newest_imu()
        if key is None or self.resetting or self.failed or not self.armed:
            return None
        floor = stamp_sec(key) - self.contract.control_dt_s
        if self.min_valid_stamp_sec is not None:
            floor = max(floor, self.min_valid_stamp_sec)
        recent = [stamp for stamp in self._joint_states if stamp <= key and stamp_sec(stamp) >= floor - STAMP_TOLERANCE_S]
        if not recent:
            return None
        self._joint_states[key] = self._joint_states[max(recent)]
        return self._try_step(key)

    def has_sensor_pair(self) -> bool:
        """Report whether a joint state and an IMU sample of the same stamp are buffered."""
        return not self._joint_states.keys().isdisjoint(self._imus.keys())

    def _step_newest(self) -> JointState | None:
        if self.resetting or self.failed or not self.armed:
            return None
        matched = sorted(self._joint_states.keys() & self._imus.keys())
        if not matched:
            return None
        return self._try_step(matched[-1])

    def _fail(self, reason: str, exc: Exception | None = None) -> RuntimeError:
        self.failed = True
        _logger.error(reason)
        if self.on_fault is not None:
            self.on_fault(reason)
        err = RuntimeError(reason)
        if exc is not None:
            err.__cause__ = exc
        return err

    def _try_step(self, key: tuple[int, int]) -> JointState | None:
        js = self._joint_states.get(key)
        imu = self._imus.get(key)
        if js is None or imu is None:
            return None
        del self._joint_states[key]
        del self._imus[key]

        t_sec = stamp_sec(key)
        if self._last_stepped_t is not None and t_sec < self._last_stepped_t - 1e-9:
            _logger.warning("Backward sim_time jump %.6f s -> %.6f s, resetting backend and re-anchoring", self._last_stepped_t, t_sec)
            self.backend.reset()
            self._cmd_vel = Twist()
            self._last_stepped_key = None
            self._last_stepped_t = None
            self.min_valid_stamp_sec = None
            self._joint_states.clear()
            self._imus.clear()

        if self.min_valid_stamp_sec is not None and t_sec < self.min_valid_stamp_sec - STAMP_TOLERANCE_S:
            return None

        if self._last_stepped_key is not None and key <= self._last_stepped_key:
            return None
        if self._last_stepped_t is not None and 0.0 <= t_sec - self._last_stepped_t < self.contract.control_dt_s - 1e-4:
            return None

        t_wall0 = time.monotonic()
        if self._last_stepped_t is None:
            dt_s = self.contract.control_dt_s
        else:
            dt_s = t_sec - self._last_stepped_t
            if dt_s > self.contract.control_dt_s + 1e-4:
                skipped = max(1, round(dt_s / self.contract.control_dt_s) - 1)
                self.missed_deadlines += skipped

        self._last_stepped_key = key
        self._last_stepped_t = t_sec

        imu_leaf = _extract_imu_leaf(imu.header.frame_id)
        if imu_leaf not in self.contract.imu_frames:
            raise self._fail(f"IMU frame {imu.header.frame_id!r} not in contract imu_frames {self.contract.imu_frames}")

        state = LeggedState(
            sim_time_s=t_sec,
            dt_s=dt_s,
            base_ang_vel=(float(imu.angular_velocity.x), float(imu.angular_velocity.y), float(imu.angular_velocity.z)),
            base_quat_xyzw=(float(imu.orientation.x), float(imu.orientation.y), float(imu.orientation.z), float(imu.orientation.w)),
            joint_pos={name: float(pos) for name, pos in zip(js.name, js.position, strict=False)},
            joint_vel={name: float(vel) for name, vel in zip(js.name, js.velocity, strict=False)},
            cmd_vel=self._command(t_sec),
        )

        try:
            targets = self.backend.step(state)
        except Exception as exc:
            raise self._fail(f"PolicyBackend step failed: {exc}", exc) from exc

        expected_keys = set(self.contract.joint_names)
        if set(targets.keys()) != expected_keys:
            missing = sorted(expected_keys - set(targets.keys()))
            extra = sorted(set(targets.keys()) - expected_keys)
            raise self._fail(f"PolicyBackend target keys mismatch (missing={missing}, extra={extra})")

        positions = [float(targets[name]) for name in self.contract.joint_names]
        if not all(math.isfinite(v) for v in positions):
            raise self._fail("Non-finite joint target emitted by PolicyBackend")

        out = JointState()
        out.header.stamp = imu.header.stamp
        out.name = list(self.contract.joint_names)
        out.position = positions

        if self.on_publish is not None:
            self.on_publish(out)

        if time.monotonic() - t_wall0 > self.contract.control_dt_s:
            self.missed_deadlines += 1

        return out


def main(args: list[str] | None = None) -> None:
    """Run the ROS 2 policy_runner lifecycle, lockstep registration, and missed_deadlines publisher."""
    import rclpy
    from arena_rclpy_mixins.params import declare
    from arena_runtime_msgs.msg import LockstepChannel, LockstepRegistration
    from arena_runtime_msgs.srv import LockstepRegister
    from rclpy.clock import Clock
    from rclpy.node import Node
    from std_msgs.msg import Empty, Float64MultiArray, UInt64

    from arena_legged.params import PolicyRunnerParams

    rclpy.init(args=args)
    node = Node("policy_runner")
    contract_path_str = declare(node, PolicyRunnerParams.CONTRACT_PATH).value
    urdf_path_str = declare(node, PolicyRunnerParams.URDF_PATH).value
    weights_path_str = declare(node, PolicyRunnerParams.WEIGHTS_PATH).value
    imu_topic = declare(node, PolicyRunnerParams.IMU_TOPIC).value
    reset_start_topic = declare(node, PolicyRunnerParams.RESET_START_TOPIC).value
    reset_end_topic = declare(node, PolicyRunnerParams.RESET_END_TOPIC).value
    joint_states_topic = declare(node, PolicyRunnerParams.JOINT_STATES_TOPIC).value
    joint_commands_topic = declare(node, PolicyRunnerParams.JOINT_COMMANDS_TOPIC).value
    sim_tick_s = declare(node, PolicyRunnerParams.SIM_TICK_S).value
    cmd_vel_timeout_s = declare(node, PolicyRunnerParams.CMD_VEL_TIMEOUT_S).value
    cmd_vel_limits = list(declare(node, PolicyRunnerParams.CMD_VEL_LIMITS).value)
    if len(cmd_vel_limits) not in (0, 6):
        raise ValueError(f"cmd_vel_limits takes 6 values (linear, lateral, angular min and max), got {cmd_vel_limits}")

    if not contract_path_str:
        node.destroy_node()
        rclpy.shutdown()
        raise ValueError("policy_runner requires non-empty contract_path parameter")

    try:
        contract = load_policy_contract(Path(contract_path_str))
        validate_sim_tick(contract.control_dt_s, sim_tick_s)
        if urdf_path_str:
            validate_urdf_joints(Path(urdf_path_str), contract)
        weights_path = Path(weights_path_str) if weights_path_str else resolve_weights(contract.weights)
        backend = create_backend(contract, weights_path)
    except Exception:
        node.destroy_node()
        rclpy.shutdown()
        raise

    pub_cmd = node.create_publisher(Float64MultiArray, joint_commands_topic, 10)
    pub_action = node.create_publisher(JointState, "legged/action", 10)
    pub_deadlines = node.create_publisher(UInt64, "legged/missed_deadlines", 10)

    ns = node.get_namespace().rstrip("/")
    env_ns = ns.rsplit("/", 1)[0] if "/" in ns.lstrip("/") else ""
    if env_ns.endswith("/arena_env_node"):
        env_ns = env_ns[: -len("/arena_env_node")]
    rs_topic = reset_start_topic or (f"{env_ns}/reset_start" if env_ns else "/reset_start")
    re_topic = reset_end_topic or (f"{env_ns}/reset_end" if env_ns else "/reset_end")

    spec = lockstep_channel_spec(ns, contract.control_dt_s)
    reg_client = node.create_client(LockstepRegister, _REGISTER_SERVICE)
    reg_state = {"done": False, "in_flight": False, "faulted": False}

    def _deregister_lockstep() -> None:
        if not reg_state["done"] or not reg_client.service_is_ready():
            return
        payload = build_deregister_payload(node.get_fully_qualified_name(), env_ns)
        req = LockstepRegister.Request(
            registration=LockstepRegistration(
                caller=str(payload["caller"]),
                env=str(payload["env"]),
                channels=[],
            )
        )
        future = reg_client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=1.0)
        reg_state["done"] = False
        node.get_logger().error(f"Deregistered hard lockstep channel {spec['topic']} after policy fault")

    def _publish_cmd(out: JointState) -> None:
        pub_cmd.publish(Float64MultiArray(data=out.position))
        pub_action.publish(out)

    engine: PolicyStepEngine

    def _on_fault(reason: str) -> None:
        reg_state["faulted"] = True
        node.get_logger().fatal(reason)

    engine = PolicyStepEngine(
        contract=contract,
        backend=backend,
        on_publish=_publish_cmd,
        on_fault=_on_fault,
        armed=False,
        cmd_vel_timeout_s=cmd_vel_timeout_s,
        cmd_vel_limits=None if not cmd_vel_limits else ((cmd_vel_limits[0], cmd_vel_limits[1]), (cmd_vel_limits[2], cmd_vel_limits[3]), (cmd_vel_limits[4], cmd_vel_limits[5])),
    )

    last_reported_deadlines = -1

    def _publish_deadlines(*, force: bool = False) -> None:
        nonlocal last_reported_deadlines
        count = engine.missed_deadlines
        if force or count != last_reported_deadlines:
            pub_deadlines.publish(UInt64(data=count))
            last_reported_deadlines = count

    def _step_and_report(fn: Callable[[], JointState | None]) -> None:
        try:
            fn()
            _publish_deadlines()
        except RuntimeError:
            reg_state["faulted"] = True
            _publish_deadlines(force=True)
            raise

    def _on_js(msg: JointState) -> None:
        _step_and_report(lambda: engine.on_joint_state(msg))

    def _on_imu_msg(msg: Imu) -> None:
        _step_and_report(lambda: engine.on_imu(msg))

    def _on_reset_start_msg(_msg: Empty) -> None:
        engine.on_reset_start(node.get_clock().now().nanoseconds * 1e-9)
        pub_cmd.publish(Float64MultiArray(data=list(contract.default_angles)))

    def _on_reset_end_msg(_msg: Empty) -> None:
        _step_and_report(engine.on_reset_end)

    js_sub = node.create_subscription(JointState, joint_states_topic, _on_js, 10)
    imu_sub = node.create_subscription(Imu, imu_topic, _on_imu_msg, 10)
    node.create_subscription(Twist, "cmd_vel", engine.on_cmd_vel, 10)
    node.create_subscription(Empty, rs_topic, _on_reset_start_msg, 1)
    node.create_subscription(Empty, re_topic, _on_reset_end_msg, 1)

    class _RegisterFuture(Protocol):
        def result(self) -> LockstepRegister.Response | None: ...

    def _on_reg_done(future: _RegisterFuture) -> None:
        reg_state["in_flight"] = False
        try:
            resp = future.result()
        except Exception as exc:
            node.get_logger().warning(f"lockstep register failed: {exc}")
            return
        if resp is not None and resp.success:
            reg_state["done"] = True
            node.get_logger().info(f"registered lockstep channel {spec['name']} for env {env_ns!r}")
            _step_and_report(engine.on_armed)
        else:
            node.get_logger().warning(f"lockstep register rejected: {resp}")

    sensor_wait_start_s = time.monotonic()
    sensor_wait_reported_s = 0.0

    def _try_register() -> None:
        nonlocal sensor_wait_reported_s
        if reg_state["faulted"] or reg_state["done"] or reg_state["in_flight"] or not reg_client.service_is_ready():
            return
        if not engine.has_sensor_pair():
            waited_s = time.monotonic() - sensor_wait_start_s
            if waited_s - sensor_wait_reported_s >= SENSOR_WAIT_REPORT_S:
                sensor_wait_reported_s = waited_s
                node.get_logger().warning(f"lockstep channel {spec['name']} not registered: no joint state on {js_sub.topic_name} with an IMU sample of the same stamp on {imu_sub.topic_name} after {waited_s:.0f} s")
            return
        reg_state["in_flight"] = True
        req = LockstepRegister.Request(
            registration=LockstepRegistration(
                caller=node.get_fully_qualified_name(),
                env=env_ns,
                channels=[
                    LockstepChannel(
                        name=str(spec["name"]),
                        topic=str(spec["topic"]),
                        type=str(spec["type"]),
                        period_s=contract.control_dt_s,
                        hard=bool(spec["hard"]),
                    )
                ],
            )
        )
        reg_client.call_async(req).add_done_callback(_on_reg_done)

    waiting_imu: tuple[int, int] | None = None

    def _step_unpaired() -> None:
        nonlocal waiting_imu
        newest = engine.newest_imu()
        if newest is not None and newest == waiting_imu:
            _step_and_report(engine.step_unpaired)
        waiting_imu = newest

    wall_clock = Clock()
    node.create_timer(UNPAIRED_WAIT_S, _step_unpaired, clock=wall_clock)
    node.create_timer(0.2, _try_register, clock=wall_clock)
    node.create_timer(1.0, lambda: _publish_deadlines(force=True), clock=wall_clock)
    _publish_deadlines(force=True)

    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            _publish_deadlines(force=True)
            node.get_logger().info(f"policy_runner shutting down (missed_deadlines={engine.missed_deadlines})")
            if reg_state["faulted"]:
                _deregister_lockstep()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
