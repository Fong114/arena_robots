"""Tests for arena_robots.task_server_handlers.goto_pose.nav2."""

from __future__ import annotations

import pytest

from conftest import until


def _handler():
    from arena_robots.task_server_handlers.goto_pose.nav2 import GotoPoseHandlerNav2

    return GotoPoseHandlerNav2


class TestTranslateNav2Status:
    def test_succeeded(self):
        from action_msgs.msg import GoalStatus

        from arena_robots.task_server_handlers.goto_pose.nav2 import _translate_nav2_status
        from arena_robots_msgs.action import GotoPose

        status, reason = _translate_nav2_status(GoalStatus.STATUS_SUCCEEDED)
        assert status == GotoPose.Result.STATUS_SUCCEEDED
        assert reason == ""

    def test_canceled(self):
        from action_msgs.msg import GoalStatus

        from arena_robots.task_server_handlers.goto_pose.nav2 import _translate_nav2_status
        from arena_robots_msgs.action import GotoPose

        status, reason = _translate_nav2_status(GoalStatus.STATUS_CANCELED)
        assert status == GotoPose.Result.STATUS_CANCELED
        assert reason

    def test_aborted_on_unknown(self):
        from arena_robots.task_server_handlers.goto_pose.nav2 import _translate_nav2_status
        from arena_robots_msgs.action import GotoPose

        status, reason = _translate_nav2_status(99)
        assert status == GotoPose.Result.STATUS_ABORTED
        assert reason

    def test_aborted_on_executing(self):
        from action_msgs.msg import GoalStatus

        from arena_robots.task_server_handlers.goto_pose.nav2 import _translate_nav2_status
        from arena_robots_msgs.action import GotoPose

        status, reason = _translate_nav2_status(GoalStatus.STATUS_EXECUTING)
        assert status == GotoPose.Result.STATUS_ABORTED
        assert reason


class TestGotoPoseHandlerNav2Execute:
    def test_goal_terminated_while_nav2_is_down_returns_canceled(self, goto_rig):
        from action_msgs.msg import GoalStatus

        from arena_robots_msgs.action import GotoPose

        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: bool(goto_rig.handles), "server goal")
        goto_rig.handles[0].abort()
        wrapped = goto_rig.result(handle)
        assert wrapped.status == GoalStatus.STATUS_ABORTED
        assert wrapped.result.status == GotoPose.Result.STATUS_CANCELED
        assert goto_rig.registrations == []

    def test_cancel_reaches_nav2_and_cancels_the_goal(self, goto_rig):
        from action_msgs.msg import GoalStatus

        from arena_robots_msgs.action import GotoPose

        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.cancel(handle)
        wrapped = goto_rig.result(handle)
        assert nav2.canceled == 1
        assert wrapped.status == GoalStatus.STATUS_CANCELED
        assert wrapped.result.status == GotoPose.Result.STATUS_CANCELED

    def test_goal_terminated_during_navigation_returns_canceled(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: nav2.received == 1 and bool(goto_rig.handles), "nav2 goal")
        goto_rig.handles[0].abort()
        nav2.holding = False
        wrapped = goto_rig.result(handle)
        assert wrapped.result.status == GotoPose.Result.STATUS_CANCELED
        assert wrapped.result.reason == "goal preempted by new submit_task"

    def test_nav2_success_succeeds_the_goal(self, goto_rig):
        from action_msgs.msg import GoalStatus
        from geometry_msgs.msg import PoseStamped

        from arena_robots_msgs.action import GotoPose

        goto_rig.nav2()
        goto_rig.serve(_handler())
        wrapped = goto_rig.result(goto_rig.send())
        assert wrapped.status == GoalStatus.STATUS_SUCCEEDED
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert wrapped.result.final_pose == PoseStamped()

    def test_rejected_goal_is_sent_again(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        nav2 = goto_rig.nav2(reject_first=1)
        goto_rig.serve(_handler())
        wrapped = goto_rig.result(goto_rig.send())
        assert nav2.received == 2
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED

    def test_aborted_goal_is_replanned(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        nav2 = goto_rig.nav2(outcomes=("abort", "succeed"))
        goto_rig.serve(_handler())
        wrapped = goto_rig.result(goto_rig.send())
        assert nav2.received == 2
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED

    def test_new_goal_waits_for_the_canceled_nav2_goal_to_end(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True, linger=0.5)
        goto_rig.serve(_handler())
        first = goto_rig.send()
        until(lambda: nav2.received == 1, "first nav2 goal")
        goto_rig.cancel(first)
        second = goto_rig.send()
        until(lambda: nav2.received == 2, "second nav2 goal")
        assert nav2.events[:3] == ["start", "end", "start"]
        nav2.holding = False
        goto_rig.result(second)

    def test_nav2_feedback_is_translated(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True, distance=1.5)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: bool(goto_rig.feedback), "translated feedback")
        nav2.holding = False
        goto_rig.result(handle)
        feedback = goto_rig.feedback[0].feedback
        assert feedback.distance_remaining == pytest.approx(1.5)
        assert feedback.eta_seconds == pytest.approx(3.0)

    def test_beat_is_registered_at_the_first_controller_output_of_an_executing_follow_path_and_released_after_the_goal(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output() or len(goto_rig.registrations) == 1, "beat registration")
        nav2.holding = False
        goto_rig.result(handle)
        until(lambda: len(goto_rig.registrations) == 2, "beat release")
        acquired, released = goto_rig.registrations
        assert [(channel.hard, channel.period_s) for channel in acquired] == [(True, pytest.approx(0.1))]
        assert released == []

    def test_first_controller_output_of_an_executing_follow_path_beats_at_its_stamp(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.controller_output(41.0)
        goto_rig.follow_path(executing=True)
        goto_rig.clock(1.0)
        goto_rig.clock(2.0)
        goto_rig.controller_output(42.0)
        until(lambda: 42.0 in stamps, "heartbeat of the first controller output")
        assert stamps == [42.0]
        assert len(goto_rig.registrations) == 1
        nav2.holding = False
        goto_rig.result(handle)

    def test_beat_stays_idle_while_nav2_plans_without_controller_output(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.follow_path(executing=True)
        nav2.holding = False
        goto_rig.result(handle)
        assert goto_rig.registrations == []

    def test_controller_output_without_an_executing_follow_path_does_not_gate(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.controller_output(7.0)
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output(8.0) or 8.0 in stamps, "heartbeat of the output after follow path executes")
        assert set(stamps) == {8.0}
        assert len(goto_rig.registrations) == 1
        nav2.holding = False
        goto_rig.result(handle)

    def test_beat_is_released_when_follow_path_stops_executing_and_registered_again_at_the_next_output(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output() or len(goto_rig.registrations) == 1, "beat registration")
        goto_rig.follow_path(executing=False)
        until(lambda: len(goto_rig.registrations) == 2, "beat release")
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output(9.0) or 9.0 in stamps, "heartbeat after registering again")
        assert len(goto_rig.registrations) == 3
        nav2.holding = False
        goto_rig.result(handle)
        until(lambda: len(goto_rig.registrations) == 4, "beat release after the goal")
        assert [len(channels) for channels in goto_rig.registrations] == [1, 0, 1, 0]

    def test_follow_path_ending_after_the_node_left_its_executor_releases_nothing(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        handler = goto_rig.serve(_handler())
        goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output() or len(goto_rig.registrations) == 1, "beat registration")
        goto_rig.node.executor = None
        handler._idle()
        assert len(goto_rig.registrations) == 1
        nav2.holding = False

    def test_follow_path_server_leaving_the_graph_mid_goal_releases_the_beat(self, goto_rig):
        from action_msgs.msg import GoalStatus, GoalStatusArray
        from rclpy.qos import qos_profile_action_status_default

        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        status = goto_rig.peer.create_publisher(GoalStatusArray, f"{goto_rig.namespace}/follow_path/_action/status", qos_profile_action_status_default)
        until(lambda: status.get_subscription_count() == 1, "follow_path status subscription")
        status.publish(GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)]))
        until(lambda: goto_rig.controller_output() or len(goto_rig.registrations) == 1, "beat registration")
        goto_rig.peer.destroy_publisher(status)
        until(lambda: len(goto_rig.registrations) == 2, "beat release")
        assert goto_rig.registrations[1] == []
        nav2.holding = False
        goto_rig.result(handle)

    def _gating_at(self, goto_rig, seconds):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output() or len(goto_rig.registrations) == 1, "beat registration")
        goto_rig.clock(seconds)
        goto_rig.controller_output()
        until(lambda: seconds in stamps, f"heartbeat at {seconds}")
        return nav2, handle, stamps

    def test_controller_output_heard_before_its_tick_beats_at_the_controller_stamp(self, goto_rig):
        nav2, handle, stamps = self._gating_at(goto_rig, 100.0)
        goto_rig.clock(100.06)
        goto_rig.controller_output(100.1)
        until(lambda: max(stamps) > 100.0, "heartbeat of the next output")
        assert max(stamps) == pytest.approx(100.1)
        nav2.holding = False
        goto_rig.result(handle)

    def test_controller_output_heard_after_its_tick_beats_at_the_controller_stamp(self, goto_rig):
        nav2, handle, stamps = self._gating_at(goto_rig, 100.0)
        goto_rig.clock(100.2)
        goto_rig.controller_output(100.1)
        until(lambda: max(stamps) > 100.0, "heartbeat of the next output")
        assert max(stamps) == pytest.approx(100.1)
        nav2.holding = False
        goto_rig.result(handle)


class HeldBehavior:
    """A behavior action server that executes its goal until released."""

    def __init__(self, node, action_type, name):
        from rclpy.action import ActionServer, CancelResponse

        self._node = node
        self._action_type = action_type
        self.holding = True
        self.goals = []
        self._server = ActionServer(node, action_type, name, execute_callback=self._execute, cancel_callback=lambda _handle: CancelResponse.ACCEPT)

    async def _execute(self, goal_handle):
        from arena_robots.task_server_handlers import _executor_sleep

        self.goals.append(goal_handle.request)
        while self.holding:
            await _executor_sleep(self._node, 0.02, wall=True)
        goal_handle.succeed()
        return self._action_type.Result()


def _behavior_output(goto_rig, stamp):
    from arena_rclpy_mixins.Time import Time
    from geometry_msgs.msg import TwistStamped

    pub = goto_rig.peer.create_publisher(TwistStamped, f"{goto_rig.namespace}/cmd_vel_smoothed", 10)
    until(lambda: pub.get_subscription_count() == 1, "behavior output subscription")
    msg = TwistStamped()
    msg.header.stamp = Time.from_float(stamp).to_msg()
    pub.publish(msg)
    return pub


class TestGotoPoseHandlerNav2Behaviors:
    def test_recovery_behavior_gates_at_the_stamp_of_its_first_output_and_releases_when_it_ends(self, goto_rig):
        from nav2_msgs.action import Spin
        from rclpy.action import ActionClient

        nav2 = goto_rig.nav2(hold=True)
        spin = HeldBehavior(goto_rig.peer, Spin, f"{goto_rig.namespace}/spin")
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        bt = ActionClient(goto_rig.peer, Spin, f"{goto_rig.namespace}/spin")
        assert bt.wait_for_server(timeout_sec=15.0)
        sent = bt.send_goal_async(Spin.Goal())
        until(lambda: sent.done() and len(spin.goals) == 1, "spin goal executing")
        _behavior_output(goto_rig, 31.5)
        until(lambda: 31.5 in stamps, "heartbeat of the first spin output")
        assert len(goto_rig.registrations) == 1
        spin.holding = False
        until(lambda: len(goto_rig.registrations) == 2, "beat release after the spin")
        assert goto_rig.registrations[1] == []
        nav2.holding = False
        goto_rig.result(handle)
        bt.destroy()

    def test_behavior_output_without_an_executing_behavior_does_not_gate(self, goto_rig):
        nav2 = goto_rig.nav2(hold=True)
        goto_rig.serve(_handler())
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send()
        until(lambda: nav2.received == 1, "nav2 goal")
        _behavior_output(goto_rig, 5.0)
        goto_rig.follow_path(executing=True)
        until(lambda: goto_rig.controller_output(6.0) or 6.0 in stamps, "heartbeat of a controller output")
        assert set(stamps) == {6.0}
        nav2.holding = False
        goto_rig.result(handle)

    def test_straight_move_beats_at_the_stamp_of_the_behavior_output(self, goto_rig):
        from nav2_msgs.action import DriveOnHeading
        from tf2_ros import Buffer

        from arena_robots_msgs.action import GotoPose

        drive = HeldBehavior(goto_rig.peer, DriveOnHeading, f"{goto_rig.namespace}/drive_on_heading")
        goto_rig.nav2()
        buffer = Buffer()
        goto_rig.robot_at(buffer, 1.0)
        goto_rig.serve(_handler(), tf_buffer=buffer)
        stamps = goto_rig.heartbeats()
        handle = goto_rig.send(1.5, pose_tolerance=0.05, yaw_tolerance=0.05)
        until(lambda: len(drive.goals) == 1, "drive_on_heading goal")
        _behavior_output(goto_rig, 12.25)
        until(lambda: 12.25 in stamps, "heartbeat of the drive output")
        assert stamps == [12.25]
        drive.holding = False
        wrapped = goto_rig.result(handle)
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        until(lambda: len(goto_rig.registrations) == 2, "beat release after the straight move")


_XY = "goal_checker.xy_goal_tolerance"
_YAW = "goal_checker.yaw_goal_tolerance"


class TestGotoPoseHandlerNav2Tolerance:
    def test_tighter_tolerances_set_the_goal_checker_for_the_goal_and_restore_it(self, goto_rig):
        from tf2_ros import Buffer

        from arena_robots_msgs.action import GotoPose

        sets = goto_rig.controller(**{_XY: 0.25, _YAW: 0.25})
        goto_rig.nav2()
        buffer = Buffer()
        goto_rig.robot_at(buffer, 0.0)
        goto_rig.serve(_handler(), tf_buffer=buffer)
        wrapped = goto_rig.result(goto_rig.send(pose_tolerance=0.05, yaw_tolerance=0.04))
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert sets == [{_XY: pytest.approx(0.05), _YAW: pytest.approx(0.04)}, {_XY: 0.25, _YAW: 0.25}]

    def test_looser_tolerances_leave_the_goal_checker_alone(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        sets = goto_rig.controller(**{_XY: 0.25, _YAW: 0.25})
        goto_rig.nav2()
        goto_rig.serve(_handler())
        wrapped = goto_rig.result(goto_rig.send(pose_tolerance=1.0, yaw_tolerance=0.5))
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert sets == []

    def test_base_settled_outside_the_tolerance_is_sent_again(self, goto_rig):
        from arena_robots.task_server_handlers.goto_pose.nav2 import _PRECISE_RESENDS
        from arena_robots_msgs.action import GotoPose
        from tf2_ros import Buffer

        goto_rig.controller(**{_XY: 0.25, _YAW: 0.25})
        nav2 = goto_rig.nav2()
        buffer = Buffer()
        goto_rig.robot_at(buffer, 0.1)
        goto_rig.serve(_handler(), tf_buffer=buffer)
        wrapped = goto_rig.result(goto_rig.send(pose_tolerance=0.05))
        assert nav2.received == 1 + _PRECISE_RESENDS
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED

    def test_base_settled_within_the_tolerance_is_not_sent_again(self, goto_rig):
        from tf2_ros import Buffer

        goto_rig.controller(**{_XY: 0.25, _YAW: 0.25})
        nav2 = goto_rig.nav2()
        buffer = Buffer()
        goto_rig.robot_at(buffer, 0.03)
        goto_rig.serve(_handler(), tf_buffer=buffer)
        goto_rig.result(goto_rig.send(pose_tolerance=0.05))
        assert nav2.received == 1


class TestGotoPoseHandlerNav2StraightMoves:
    def _drive(self, goto_rig, base_x, *, target_x, behaviors=("backup", "drive_on_heading"), base_yaw=0.0, **goal):
        from nav2_msgs.action import BackUp, DriveOnHeading
        from tf2_ros import Buffer

        servers = {name: goto_rig.behavior(action, name) for name, action in (("backup", BackUp), ("drive_on_heading", DriveOnHeading)) if name in behaviors}
        nav2 = goto_rig.nav2()
        buffer = Buffer()
        goto_rig.robot_at(buffer, base_x, yaw=base_yaw)
        goto_rig.serve(_handler(), tf_buffer=buffer)
        wrapped = goto_rig.result(goto_rig.send(target_x, **goal))
        return wrapped, nav2, servers

    def test_goal_straight_behind_backs_up_by_its_distance(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        wrapped, nav2, servers = self._drive(goto_rig, 2.0, target_x=1.5, pose_tolerance=0.05, yaw_tolerance=0.05)
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert nav2.received == 0
        assert len(servers["backup"].goals) == 1
        assert servers["drive_on_heading"].goals == []
        goal = servers["backup"].goals[0]
        assert goal.target.x == pytest.approx(0.5)
        assert goal.speed == pytest.approx(0.1)
        assert goal.time_allowance.sec == 25

    def test_goal_straight_ahead_drives_on_heading_by_its_distance(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        wrapped, nav2, servers = self._drive(goto_rig, 1.0, target_x=1.5, pose_tolerance=0.05, yaw_tolerance=0.05)
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert nav2.received == 0
        assert servers["backup"].goals == []
        assert len(servers["drive_on_heading"].goals) == 1
        assert servers["drive_on_heading"].goals[0].target.x == pytest.approx(0.5)

    def test_goal_beside_a_turned_base_goes_to_nav2(self, goto_rig):
        _, nav2, servers = self._drive(goto_rig, 1.0, target_x=1.5, base_yaw=1.5707963, pose_tolerance=0.05)
        assert nav2.received == 1
        assert servers["drive_on_heading"].goals == []

    def test_goal_with_lateral_offset_beyond_tolerance_goes_to_nav2(self, goto_rig):
        _, nav2, servers = self._drive(goto_rig, 2.0, target_x=1.7, y=0.2, pose_tolerance=0.05)
        assert nav2.received == 1
        assert servers["backup"].goals == []

    def test_goal_with_yaw_change_beyond_tolerance_goes_to_nav2(self, goto_rig):
        _, nav2, servers = self._drive(goto_rig, 2.0, target_x=1.7, yaw=0.5, yaw_tolerance=0.05)
        assert nav2.received == 1
        assert servers["backup"].goals == []

    def test_goal_beyond_one_meter_goes_to_nav2(self, goto_rig):
        _, nav2, servers = self._drive(goto_rig, 3.0, target_x=1.5)
        assert nav2.received == 1
        assert servers["backup"].goals == []

    def test_goal_within_two_centimeters_goes_to_nav2(self, goto_rig):
        _, nav2, servers = self._drive(goto_rig, 1.0, target_x=1.01)
        assert nav2.received == 1
        assert servers["drive_on_heading"].goals == []

    def test_missing_behavior_server_falls_back_to_nav2(self, goto_rig):
        from arena_robots_msgs.action import GotoPose

        wrapped, nav2, servers = self._drive(goto_rig, 2.0, target_x=1.7, behaviors=("drive_on_heading",), pose_tolerance=0.05, yaw_tolerance=0.05)
        assert wrapped.result.status == GotoPose.Result.STATUS_SUCCEEDED
        assert nav2.received == 1
        assert servers["drive_on_heading"].goals == []
