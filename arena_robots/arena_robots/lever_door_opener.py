"""Mobile manipulator controller to open a latched lever door and drive through."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from enum import Enum, auto
from pathlib import Path

import rclpy
from arena_rclpy_mixins.params import Param, declare
from geometry_msgs.msg import Twist, TwistStamped
from moveit_msgs.srv import ServoCommandType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.task import Future
from rclpy.time import Time
from ros_gz_interfaces.msg import Contacts
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class Phase(Enum):
    IDLE = auto()
    APPROACH_ABOVE = auto()
    DESCEND_AND_PRESS = auto()
    PUSH_DOOR = auto()
    RETRACT_ARM = auto()
    DRIVE_THROUGH = auto()
    DONE = auto()
    ABORTED = auto()


class LeverDoorOpener(Node):
    """Opener node: arm presses lever and pushes door, then mobile base drives through."""

    MAX_HANDLE_FORCE_N: float = 22.0
    MAX_CONTACT_SPEED_MPS: float = 0.05
    FORCE_WINDOW_S: float = 0.2
    TF_OUTAGE_S: float = 5.0
    PRESS_DEPTH_M: float = 0.065
    PRESS_STALL_S: float = 2.0
    BASE_TELEPORT_MPS: float = 2.0
    BASE_RUN_IN_M: float = 0.6

    def __init__(self, parameter_overrides: Sequence[Parameter] = ()) -> None:
        super().__init__("lever_door_opener", parameter_overrides=[Parameter("use_sim_time", value=True), *parameter_overrides])

        robot_ns = declare(self, Param[str]("robot_namespace", "/arena/env_0/arena_env_node/ridgeback", "ROS namespace of the robot.")).value.rstrip("/")
        env_prefix = declare(self, Param[str]("env_frame_prefix", "env_0", "Environment TF prefix.")).value.strip("/")
        robot_prefix = declare(self, Param[str]("robot_frame_prefix", "env_0/ridgeback", "Robot TF frame prefix.")).value.strip("/")

        self._ref_frame = declare(self, Param[str]("reference_frame", f"{env_prefix}/map", "Reference TF frame.")).value.strip("/")
        self._ee_frame = declare(self, Param[str]("ee_frame", f"{robot_prefix}/arm_tool0", "End-effector TF frame.")).value.strip("/")
        self._base_frame = declare(self, Param[str]("base_frame", f"{robot_prefix}/base_link", "Robot base TF frame.")).value.strip("/")
        door_x = declare(self, Param[float]("door_x", 8.0, "X of the door opening's center in the reference frame.")).value
        door_y = declare(self, Param[float]("door_y", 2.0, "Y of the door opening's center in the reference frame.")).value
        self._door_yaw = declare(self, Param[float]("door_yaw", 0.0, "Direction the door is pushed open in the reference frame, radians.")).value
        self._door_center = (door_x, door_y)
        self._base_standoff = declare(self, Param[float]("base_standoff", 0.58, "Distance of the base from the door plane while the arm presses the lever.")).value

        self._lever_xyz = (
            declare(self, Param[float]("lever_x", 7.91, "Lever handle target X position.")).value,
            declare(self, Param[float]("lever_y", 1.71, "Lever handle target Y position.")).value,
            declare(self, Param[float]("lever_z", 1.01, "Lever handle target Z position.")).value,
        )
        self._approach_clearance = declare(self, Param[float]("approach_clearance", 0.05, "Clearance above handle.")).value
        self._push_distance = declare(self, Param[float]("push_distance", 0.65, "Distance to push door open.")).value
        self._drive_duration = declare(self, Param[float]("drive_duration", 7.5, "Time base drives through opening.")).value
        self._metrics_path = declare(self, Param[str]("metrics_file", "/opt/arena_ws/data/lever_door_metrics.json", "Metrics JSON output path.")).value

        self._servo_pub = self.create_publisher(TwistStamped, f"{robot_ns}/servo_node/delta_twist_cmds", 10)
        self._cmd_vel_pub = self.create_publisher(Twist, f"{robot_ns}/cmd_vel", 10)
        self._switch_type_cli = self.create_client(ServoCommandType, f"{robot_ns}/servo_node/switch_command_type")

        self.create_subscription(Contacts, f"{robot_ns}/arm/contact", self._on_contact, 10)
        self.create_service(Trigger, "~/open", self._on_open)
        self.create_service(Trigger, "~/stop", self._on_stop)

        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._timer = self.create_timer(0.02, self._tick)

        self._phase = Phase.IDLE
        self._phase_start: float = 0.0
        self._contact_data = False
        self._base_parked = False
        self._base_at_point = False
        self._base_aligned = False
        self._contact_force: float = 0.0
        self._force_window: deque[tuple[float, float]] = deque()
        self._peak_force: float = 0.0
        self._contact_speed: float | None = None
        self._commanded_ee_speed: float = 0.0
        self._push_start_ee: tuple[float, float, float] | None = None
        self._arm_approach_start: float | None = None
        self._ee_tf_lost_since: float | None = None
        self._base_tf_lost_since: float | None = None
        self._press_depth: float = -math.inf
        self._press_progress_at: float = 0.0
        self._last_base: tuple[float, float, float] | None = None

        self.get_logger().info("LeverDoorOpener ready. Trigger ~/open to start.")

    def _activate_servo_twist(self) -> None:
        req = ServoCommandType.Request()
        req.command_type = ServoCommandType.Request.TWIST
        self._switch_type_cli.call_async(req).add_done_callback(self._on_servo_switched)

    def _on_servo_switched(self, future: Future) -> None:
        result = future.result()
        if result is None or not result.success:
            self._abort("servo refused the twist command type")

    def _on_contact(self, msg: Contacts) -> None:
        self._contact_data = True
        self._contact_force = sum(math.hypot(w.body_1_wrench.force.x, w.body_1_wrench.force.y, w.body_1_wrench.force.z) for c in msg.contacts for w in c.wrenches)
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        self._force_window.append((stamp, self._contact_force))
        while self._force_window[0][0] < stamp - self.FORCE_WINDOW_S:
            self._force_window.popleft()
        if self._phase in (Phase.IDLE, Phase.DONE, Phase.ABORTED):
            return
        self._peak_force = max(self._peak_force, sum(force for _, force in self._force_window) / len(self._force_window))
        if self._contact_force > 0.5 and self._contact_speed is None:
            self._contact_speed = self._commanded_ee_speed
            self.get_logger().info(f"Contact detected in {self._phase.name} at commanded speed: {self._contact_speed:.4f} m/s")

    def _transition(self, phase: Phase, msg: str = "") -> None:
        self._phase = phase
        self._phase_start = self._now()
        if msg:
            self.get_logger().info(msg)

    def _on_open(self, req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        del req
        if not self._switch_type_cli.service_is_ready():
            resp.success = False
            resp.message = "servo_node/switch_command_type is not available"
        elif self._phase in (Phase.IDLE, Phase.DONE, Phase.ABORTED):
            self._stop_base()
            self._activate_servo_twist()
            self._transition(Phase.APPROACH_ABOVE, "Arm opening sequence started")
            self._peak_force = 0.0
            self._force_window.clear()
            self._contact_speed = None
            self._push_start_ee = None
            self._arm_approach_start = None
            self._ee_tf_lost_since = None
            self._base_tf_lost_since = None
            self._last_base = None
            self._contact_data = False
            self._base_parked = False
            self._base_at_point = False
            self._base_aligned = False
            resp.success = True
            resp.message = "Arm opening sequence started"
        else:
            resp.success = False
            resp.message = f"Busy in {self._phase.name}"
        return resp

    def _on_stop(self, req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        del req
        self._stop_all()
        self._phase = Phase.ABORTED
        resp.success = True
        resp.message = "Aborted"
        return resp

    def _tick(self) -> None:
        if self._phase in (Phase.IDLE, Phase.DONE, Phase.ABORTED):
            return

        now = self._now()
        if self._phase == Phase.DRIVE_THROUGH and now - self._phase_start > self._drive_duration:
            self._stop_all()
            self._transition(Phase.DONE)
            self._report_and_save_metrics()
            return

        try:
            ee_tf = self._tf.lookup_transform(self._ref_frame, self._ee_frame, Time(), timeout=Duration(seconds=0.05))
            ee = (ee_tf.transform.translation.x, ee_tf.transform.translation.y, ee_tf.transform.translation.z)
        except TransformException:
            self._ee_tf_lost_since = now if self._ee_tf_lost_since is None else self._ee_tf_lost_since
            if now - self._ee_tf_lost_since > self.TF_OUTAGE_S and self._phase != Phase.DRIVE_THROUGH:
                self._abort("TF lookup timeout")
            return
        self._ee_tf_lost_since = None

        try:
            base_tf = self._tf.lookup_transform(self._ref_frame, self._base_frame, Time(), timeout=Duration(seconds=0.02))
        except TransformException:
            self._stop_all()
            self._base_tf_lost_since = now if self._base_tf_lost_since is None else self._base_tf_lost_since
            if now - self._base_tf_lost_since > self.TF_OUTAGE_S:
                self._abort("base TF lookup timeout")
            return
        self._base_tf_lost_since = None
        base_xy = (base_tf.transform.translation.x, base_tf.transform.translation.y)
        base_time = Time.from_msg(base_tf.header.stamp).nanoseconds * 1e-9
        teleported = self._last_base is not None and math.dist(base_xy, self._last_base[:2]) > self.BASE_TELEPORT_MPS * max(base_time - self._last_base[2], 0.02)
        self._last_base = (*base_xy, base_time)
        if teleported and self._phase == Phase.DRIVE_THROUGH:
            self._stop_all()
            self._transition(Phase.DONE, "Robot was reset after the drive through")
            self._report_and_save_metrics()
            return
        if teleported:
            self._abort(f"robot was reset in {self._phase.name}")
            return
        q = base_tf.transform.rotation
        base_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        base_along, base_lateral = self._door_coords(base_tf.transform.translation.x, base_tf.transform.translation.y)
        heading_error = _wrap(base_yaw - self._door_yaw)
        ee_along, ee_lateral = self._door_coords(ee[0], ee[1])
        lever_lateral = self._door_coords(self._lever_xyz[0], self._lever_xyz[1])[1]
        steer = max(-0.4, min(0.4, -2.5 * heading_error - 1.5 * base_lateral))

        if self._phase == Phase.APPROACH_ABOVE:
            if now - self._phase_start > 60.0:
                self._abort("could not reach the lever within 60 s")
                return
            if not self._base_parked:
                self._park_base(base_along, base_lateral, base_yaw, heading_error, steer)
                self._stop_arm()
                self._arm_approach_start = None
            else:
                self._stop_base()
                if self._arm_approach_start is None:
                    self._arm_approach_start = now
                target = (self._lever_xyz[0], self._lever_xyz[1], self._lever_xyz[2] + self._approach_clearance)
                dist = self._move_towards(target, ee, speed=min(0.15, 2.0 * math.dist(target, ee)))
                if dist < 0.035:
                    self._stop_all()
                    self._transition(Phase.DESCEND_AND_PRESS, f"Above lever (dist={dist:.3f}m). Descending...")
                    self._press_depth, self._press_progress_at = -math.inf, now
                elif now - self._arm_approach_start > 10.0:
                    self._abort(f"Arm could not reach the lever (dist={dist:.3f}m)")

        elif self._phase == Phase.DESCEND_AND_PRESS:
            self._stop_base()
            press_speed = 0.03 if self._contact_force < 18.0 else 0.015
            if self._contact_force >= self.MAX_HANDLE_FORCE_N:
                press_speed = 0.0

            descent = self._lever_xyz[2] - ee[2]
            if descent > self._press_depth + 0.002:
                self._press_depth, self._press_progress_at = descent, now
            if descent >= self.PRESS_DEPTH_M:
                self._stop_arm()
                self._push_start_ee = ee
                self._transition(Phase.PUSH_DOOR, f"Lever pressed ({descent * 100:.1f}cm). Pushing door open...")
            elif now - self._press_progress_at > self.PRESS_STALL_S:
                self._abort(f"Could not press lever: stuck at descent={descent * 100:.1f}cm")
            else:
                self._send_servo_vel_raw(0.0, 0.0, -press_speed)

        elif self._phase == Phase.PUSH_DOOR:
            assert self._push_start_ee is not None
            pushed = ee_along - self._door_coords(self._push_start_ee[0], self._push_start_ee[1])[0]
            if pushed >= self._push_distance:
                self._stop_all()
                self._transition(Phase.RETRACT_ARM, "Door pushed open. Retracting arm...")
            elif now - self._phase_start > 4.5:
                if pushed >= 0.25:
                    self._stop_all()
                    self._transition(Phase.RETRACT_ARM, f"Door open ({pushed * 100:.1f}cm). Retracting arm...")
                else:
                    self._abort(f"Door failed to open (pushed only {pushed * 100:.1f}cm). Stopped.")
            else:
                self._send_base_vel(0.12, 0.0, steer)
                vl_arm = max(-0.1, min(0.1, -1.5 * (ee_lateral - lever_lateral)))
                vz_arm = max(-0.08, min(0.08, -2.0 * (ee[2] - (self._lever_xyz[2] - 0.07))))
                self._send_door_servo_vel(0.10, vl_arm, vz_arm)

        elif self._phase == Phase.RETRACT_ARM:
            self._stop_base()
            if now - self._phase_start > 1.8:
                self._stop_arm()
                self._transition(Phase.DRIVE_THROUGH, "Arm fully retracted. Driving through open door into room...")
            else:
                self._send_door_servo_vel(-0.15, 0.0, 0.15)

        elif self._phase == Phase.DRIVE_THROUGH:
            self._stop_arm()
            self._send_base_vel(0.35, 0.0, steer)

    def _door_coords(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self._door_center[0], y - self._door_center[1]
        cos_yaw, sin_yaw = math.cos(self._door_yaw), math.sin(self._door_yaw)
        return dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw

    def _send_door_servo_vel(self, along: float, lateral: float, vz: float) -> None:
        cos_yaw, sin_yaw = math.cos(self._door_yaw), math.sin(self._door_yaw)
        self._send_servo_vel_raw(along * cos_yaw - lateral * sin_yaw, along * sin_yaw + lateral * cos_yaw, vz)

    def _park_base(self, base_along: float, base_lateral: float, base_yaw: float, heading_error: float, steer: float) -> None:
        to_along, to_lateral = -self._base_standoff - self.BASE_RUN_IN_M - base_along, -base_lateral
        dist = math.hypot(to_along, to_lateral)
        self._base_at_point = self._base_at_point or dist < 0.05
        if not self._base_at_point:
            error = _wrap(self._door_yaw + math.atan2(to_lateral, to_along) - base_yaw)
            direction = 1.0
            if abs(error) > math.pi / 2:
                error, direction = _wrap(error - math.pi), -1.0
            self._send_base_vel(direction * min(0.2, 0.8 * dist) * max(0.0, math.cos(error)), 0.0, max(-0.5, min(0.5, 2.0 * error)))
            return
        self._base_aligned = self._base_aligned or abs(heading_error) < 0.02
        remaining = -self._base_standoff - base_along
        if not self._base_aligned:
            self._send_base_vel(0.0, 0.0, max(-0.4, min(0.4, -2.5 * heading_error)))
        elif remaining > 0.01:
            self._send_base_vel(max(0.03, min(0.12, 0.8 * remaining)), 0.0, steer)
        elif abs(base_lateral) > 0.04:
            self._base_at_point = self._base_aligned = False
            self._stop_base()
        else:
            self._stop_base()
            self._base_parked = True

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _move_towards(self, target: tuple[float, float, float], curr: tuple[float, float, float], speed: float) -> float:
        delta = (target[0] - curr[0], target[1] - curr[1], target[2] - curr[2])
        dist = math.hypot(*delta)
        if dist > 1e-4:
            self._send_servo_vel_raw((delta[0] / dist) * speed, (delta[1] / dist) * speed, (delta[2] / dist) * speed)
        return dist

    def _send_servo_vel_raw(self, vx: float, vy: float, vz: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._ref_frame
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = vx, vy, vz
        self._servo_pub.publish(msg)
        self._commanded_ee_speed = math.hypot(vx, vy, vz)

    def _send_base_vel(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        self._cmd_vel_pub.publish(msg)

    def _stop_arm(self) -> None:
        self._send_servo_vel_raw(0.0, 0.0, 0.0)

    def _stop_base(self) -> None:
        self._send_base_vel(0.0, 0.0, 0.0)

    def _stop_all(self) -> None:
        self._stop_arm()
        self._stop_base()

    def _abort(self, reason: str) -> None:
        self.get_logger().error(f"Aborted: {reason}")
        self._stop_all()
        self._phase = Phase.ABORTED

    def _report_and_save_metrics(self) -> None:
        touched = self._contact_data and self._contact_speed is not None
        force_ok = touched and self._peak_force <= self.MAX_HANDLE_FORCE_N
        speed_ok = touched and self._contact_speed is not None and self._contact_speed <= self.MAX_CONTACT_SPEED_MPS
        is_success = force_ok and speed_ok
        reason = "" if touched else ("no contact data" if not self._contact_data else "no contact detected")

        self.get_logger().info("=== Lever Door Opening Finished ===")
        self.get_logger().info(f"Peak Handle Force: {self._peak_force:.2f} N (Limit: {self.MAX_HANDLE_FORCE_N} N) -> {'PASS' if force_ok else 'FAIL'}")
        self.get_logger().info(f"Contact Speed: {self._contact_speed or 0.0:.4f} m/s (Limit: {self.MAX_CONTACT_SPEED_MPS} m/s) -> {'PASS' if speed_ok else 'FAIL'}")
        self.get_logger().info(f"Overall Verdict: {'SUCCESS' if is_success else 'FAIL'}{f' ({reason})' if reason else ''}")

        metrics = {
            "peak_handle_force_n": round(self._peak_force, 3),
            "max_allowed_force_n": self.MAX_HANDLE_FORCE_N,
            "force_pass": force_ok,
            "contact_speed_mps": round(self._contact_speed or 0.0, 4),
            "max_allowed_speed_mps": self.MAX_CONTACT_SPEED_MPS,
            "speed_pass": speed_ok,
            "verdict": "SUCCESS" if is_success else "FAIL",
            "reason": reason,
        }
        try:
            out_file = Path(self._metrics_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(metrics, indent=2))
            self.get_logger().info(f"Saved run metrics to {self._metrics_path}")
        except Exception as exc:
            self.get_logger().warn(f"Could not save metrics to {self._metrics_path}: {exc}")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LeverDoorOpener()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
