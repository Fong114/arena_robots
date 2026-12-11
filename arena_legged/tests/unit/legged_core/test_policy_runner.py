"""PolicyStepEngine morphology neutrality, rate check, deadlines, backward clock, and fault deregistration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pytest
from arena_legged.contract import PolicyContract
from arena_legged.policy_runner import (
    PolicyStepEngine,
    build_deregister_payload,
    lockstep_channel_spec,
    validate_sim_tick,
)
from arena_legged.state import LeggedState
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState


@dataclass
class _DeterministicEchoBackend:
    """Real stateful PolicyBackend implementation for quadruped and humanoid test contracts."""

    contract: PolicyContract
    delay_on_step: float = 0.0
    emit_nan_on_step: int | None = None
    missing_joint_on_step: int | None = None
    reset_calls: int = 0
    step_calls: int = 0
    seen_states: list[LeggedState] = field(default_factory=list)

    def reset(self) -> None:
        self.reset_calls += 1
        self.step_calls = 0

    def step(self, state: LeggedState) -> dict[str, float]:
        import time

        self.step_calls += 1
        self.seen_states.append(state)
        if self.delay_on_step > 0.0:
            time.sleep(self.delay_on_step)
        targets = {name: float(state.joint_pos[name]) + 0.1 * float(state.cmd_vel[0]) for name in self.contract.joint_names}
        if self.emit_nan_on_step == self.step_calls:
            targets[self.contract.joint_names[0]] = math.nan
        if self.missing_joint_on_step == self.step_calls:
            del targets[self.contract.joint_names[-1]]
        return targets


def _contract(n_joints: int, control_dt_s: float = 0.02) -> PolicyContract:
    names = tuple(f"j_{i}" for i in range(n_joints))
    return PolicyContract(
        backend="unitree_rl_gym",
        weights="model/g1/motion.pt",
        control_dt_s=control_dt_s,
        joint_scope="whole_body" if n_joints > 12 else "legs_only",
        joint_names=names,
        default_angles=tuple(0.05 * i for i in range(n_joints)),
        action_scale=0.25,
        imu_frames=("torso_imu", "imu_sensor_link"),
        backend_params=MappingProxyType({}),
    )


def _tick_pair(contract: PolicyContract, stamp_s: float, *, vx: float = 0.0) -> tuple[JointState, Imu, Twist]:
    sec = int(math.floor(stamp_s))
    nanosec = int(round((stamp_s - sec) * 1e9))
    js = JointState()
    js.header.stamp.sec = sec
    js.header.stamp.nanosec = nanosec
    js.name = list(contract.joint_names)
    js.position = [float(a) for a in contract.default_angles]
    js.velocity = [0.0] * len(contract.joint_names)

    imu = Imu()
    imu.header.stamp = js.header.stamp
    imu.header.frame_id = contract.imu_frames[0]
    imu.orientation.w = 1.0

    cmd = Twist()
    cmd.linear.x = vx
    return js, imu, cmd


@pytest.mark.parametrize("n_joints", [12, 29])
def test_engine_steps_arbitrary_morphologies_and_matches_lockstep_channel(n_joints: int) -> None:
    contract = _contract(n_joints=n_joints, control_dt_s=0.02)
    validate_sim_tick(contract.control_dt_s, sim_tick_s=0.02)
    spec = lockstep_channel_spec("/env_0/robot_0", contract.control_dt_s)
    assert spec == {
        "name": "legged_action",
        "topic": "/env_0/robot_0/legged/action",
        "type": "sensor_msgs/msg/JointState",
        "period_s": 0.02,
        "hard": True,
    }

    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    js, imu, cmd = _tick_pair(contract, 1.02, vx=0.5)
    engine.on_cmd_vel(cmd)
    assert engine.on_joint_state(js) is None
    out = engine.on_imu(imu)
    assert out is not None
    assert tuple(out.name) == contract.joint_names
    assert (out.header.stamp.sec, out.header.stamp.nanosec) == (1, 20_000_000)
    expected = [a + 0.05 for a in contract.default_angles]
    np.testing.assert_allclose(out.position, expected, atol=1e-6)


def test_rate_mismatch_fails_fast() -> None:
    with pytest.raises(ValueError, match="control_dt_s"):
        validate_sim_tick(control_dt_s=0.01, sim_tick_s=0.02)


def test_deadlines_track_wall_overrun_and_sim_tick_gaps_and_backward_clock_recovers() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract, delay_on_step=0.0)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append)

    js0, imu0, _ = _tick_pair(contract, 1.00)
    engine.on_joint_state(js0)
    assert engine.on_imu(imu0) is not None
    assert engine.missed_deadlines == 0

    js_gap, imu_gap, _ = _tick_pair(contract, 1.06)
    engine.on_joint_state(js_gap)
    assert engine.on_imu(imu_gap) is not None
    assert engine.missed_deadlines == 2

    backend.delay_on_step = 0.03
    js_slow, imu_slow, _ = _tick_pair(contract, 1.08)
    engine.on_joint_state(js_slow)
    assert engine.on_imu(imu_slow) is not None
    assert engine.missed_deadlines == 3
    backend.delay_on_step = 0.0

    resets_before = backend.reset_calls
    js_hi, imu_hi, _ = _tick_pair(contract, 53.934)
    engine.on_joint_state(js_hi)
    assert engine.on_imu(imu_hi) is not None
    js_jump, imu_jump, _ = _tick_pair(contract, 16.660)
    engine.on_joint_state(js_jump)
    assert engine.on_imu(imu_jump) is not None
    assert backend.reset_calls == resets_before + 1
    for i in range(1, 6):
        js_k, imu_k, _ = _tick_pair(contract, 16.660 + i * 0.02)
        engine.on_joint_state(js_k)
        assert engine.on_imu(imu_k) is not None

    engine.on_reset_start(sim_time_sec=20.0)
    js_r, imu_r, _ = _tick_pair(contract, 16.800)
    assert engine.on_joint_state(js_r) is None
    assert engine.on_imu(imu_r) is None
    engine.on_reset_end()
    js_stale, imu_stale, _ = _tick_pair(contract, 19.500)
    engine.on_joint_state(js_stale)
    assert engine.on_imu(imu_stale) is None
    js_fresh, imu_fresh, _ = _tick_pair(contract, 20.020)
    engine.on_joint_state(js_fresh)
    assert engine.on_imu(imu_fresh) is not None


@pytest.mark.parametrize("fault_kind", ["nan", "missing_joint"])
def test_fault_suppresses_publish_and_marks_engine_failed(fault_kind: str) -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(
        contract,
        emit_nan_on_step=1 if fault_kind == "nan" else None,
        missing_joint_on_step=1 if fault_kind == "missing_joint" else None,
    )
    published: list[JointState] = []
    faults: list[str] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append, on_fault=faults.append)
    js, imu, _ = _tick_pair(contract, 1.00)
    engine.on_joint_state(js)
    with pytest.raises(RuntimeError):
        engine.on_imu(imu)
    assert published == []
    assert engine.failed is True
    assert len(faults) == 1
    dereg = build_deregister_payload("/env_0/robot_0/policy_runner", "/env_0")
    assert dereg == {"caller": "/env_0/robot_0/policy_runner", "env": "/env_0", "channels": []}


def test_reset_end_holds_the_standing_pose_when_no_pair_is_newer_than_the_reset() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append)
    reset_start_s = 16.800
    engine.on_reset_start(sim_time_sec=reset_start_s)
    js_r, imu_r, _ = _tick_pair(contract, reset_start_s)
    assert engine.on_joint_state(js_r) is None
    assert engine.on_imu(imu_r) is None
    held = engine.on_reset_end()
    assert held is not None
    assert published == [held]
    assert backend.step_calls == 0
    assert held.header.stamp == js_r.header.stamp
    assert list(held.position) == pytest.approx(list(contract.default_angles))


def test_reset_holds_at_the_newest_stamp_and_steps_the_first_pair_after_it() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    physics_dt_s = 0.002
    imu_period_s = 0.01
    reset_start_s = 14.82
    js, imu, _ = _tick_pair(contract, reset_start_s)
    engine.on_joint_state(js)
    engine.on_reset_start(sim_time_sec=reset_start_s)
    engine.on_imu(imu)
    js_after, _, _ = _tick_pair(contract, reset_start_s + physics_dt_s)
    engine.on_joint_state(js_after)
    held = engine.on_reset_end()
    assert held is not None
    assert held.header.stamp == js_after.header.stamp
    assert backend.step_calls == 0
    js_next, imu_next, _ = _tick_pair(contract, reset_start_s + imu_period_s)
    engine.on_joint_state(js_next)
    assert engine.on_imu(imu_next) is not None
    assert backend.step_calls == 1


def test_pair_from_inside_the_reset_window_is_stepped_however_late_the_reset_end_arrives() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=_DeterministicEchoBackend(contract), on_publish=published.append)
    reset_start_s = 7.6
    engine.on_reset_start(sim_time_sec=reset_start_s)
    js, imu, _ = _tick_pair(contract, reset_start_s + contract.control_dt_s)
    engine.on_joint_state(js)
    engine.on_imu(imu)
    engine.on_reset_end()
    assert len(published) == 1


@pytest.mark.parametrize(
    ("reset_ns", "pair_stamp_s"),
    [(1_160_000_000, 1.16), (8_812_000_000, 8.811999999)],
    ids=["float_rounding_above_the_stamp", "simulator_stamp_truncated_to_the_ns_below"],
)
def test_pair_stamped_at_the_reset_instant_is_stepped(reset_ns: int, pair_stamp_s: float) -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append)
    engine.on_reset_start(sim_time_sec=reset_ns * 1e-9)
    engine.on_reset_end()
    js, imu, _ = _tick_pair(contract, pair_stamp_s)
    engine.on_joint_state(js)
    engine.on_imu(imu)
    assert len(published) == 1


def test_pair_from_before_the_reset_instant_is_still_rejected() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append)
    reset_s = 8.812
    engine.on_reset_start(sim_time_sec=reset_s)
    engine.on_reset_end()
    js, imu, _ = _tick_pair(contract, reset_s - contract.control_dt_s)
    engine.on_joint_state(js)
    engine.on_imu(imu)
    assert published == []


def test_sensor_pair_needs_a_joint_state_and_an_imu_sample_of_one_instant() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    engine = PolicyStepEngine(contract=contract, backend=_DeterministicEchoBackend(contract), armed=False)
    js, imu, _ = _tick_pair(contract, 4.402)
    _, next_imu, _ = _tick_pair(contract, 4.402 + contract.control_dt_s)
    assert not engine.has_sensor_pair()
    engine.on_joint_state(js)
    engine.on_imu(next_imu)
    assert not engine.has_sensor_pair()
    engine.on_imu(imu)
    assert engine.has_sensor_pair()


@pytest.mark.parametrize("imu_lag_samples", [8, 40])
def test_a_late_imu_sample_still_finds_its_joint_state_in_a_physics_rate_stream(imu_lag_samples: int) -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    engine = PolicyStepEngine(contract=contract, backend=_DeterministicEchoBackend(contract), armed=False)
    physics_dt_s = 0.002
    stamps = [4.0 + i * physics_dt_s for i in range(imu_lag_samples + 1)]
    for stamp in stamps:
        js, _, _ = _tick_pair(contract, stamp)
        engine.on_joint_state(js)
    _, imu, _ = _tick_pair(contract, stamps[0])
    engine.on_imu(imu)
    assert engine.has_sensor_pair()


def test_buffered_tick_steps_when_the_lockstep_gate_opens() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    published: list[JointState] = []
    engine = PolicyStepEngine(contract=contract, backend=backend, on_publish=published.append, armed=False)
    js, imu, _ = _tick_pair(contract, 4.402)
    assert engine.on_joint_state(js) is None
    assert engine.on_imu(imu) is None
    assert engine.on_armed() is not None
    assert len(published) == 1


@pytest.mark.parametrize(("joint_state_lag_s", "steps"), [(0.02, 1), (0.04, 0)])
def test_an_imu_sample_without_its_joint_state_steps_on_one_a_control_period_older(joint_state_lag_s: float, steps: int) -> None:
    contract = _contract(12)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    js, _, _ = _tick_pair(contract, 10.0 - joint_state_lag_s)
    _, imu, _ = _tick_pair(contract, 10.0)
    engine.on_joint_state(js)
    assert engine.on_imu(imu) is None
    out = engine.step_unpaired()
    assert backend.step_calls == steps
    if steps:
        assert out is not None
        assert out.header.stamp == imu.header.stamp


def test_an_unpaired_imu_sample_never_steps_on_a_joint_state_from_before_the_reset() -> None:
    contract = _contract(12)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    js, _, _ = _tick_pair(contract, 9.98)
    _, imu, _ = _tick_pair(contract, 10.0)
    engine.on_reset_start(9.99)
    engine.on_reset_end()
    engine.on_joint_state(js)
    engine.on_imu(imu)
    assert engine.step_unpaired() is None
    assert backend.step_calls == 0


def test_a_clock_jump_back_below_the_reset_floor_resets_the_backend_and_keeps_stepping() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    engine.on_reset_start(sim_time_sec=10.0)
    engine.on_reset_end()
    js, imu, _ = _tick_pair(contract, 10.02)
    engine.on_joint_state(js)
    assert engine.on_imu(imu) is not None
    resets = backend.reset_calls
    js_back, imu_back, _ = _tick_pair(contract, 2.0)
    engine.on_joint_state(js_back)
    assert engine.on_imu(imu_back) is not None
    assert backend.reset_calls == resets + 1
    js_next, imu_next, _ = _tick_pair(contract, 2.02)
    engine.on_joint_state(js_next)
    assert engine.on_imu(imu_next) is not None


def test_a_reset_drops_the_last_velocity_command() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend)
    js, imu, cmd = _tick_pair(contract, 1.00, vx=0.5)
    engine.on_cmd_vel(cmd)
    engine.on_joint_state(js)
    assert engine.on_imu(imu) is not None
    assert backend.seen_states[-1].cmd_vel[0] == pytest.approx(0.5)
    engine.on_reset_start(sim_time_sec=2.0)
    engine.on_reset_end()
    js_fresh, imu_fresh, _ = _tick_pair(contract, 2.02)
    engine.on_joint_state(js_fresh)
    assert engine.on_imu(imu_fresh) is not None
    assert tuple(backend.seen_states[-1].cmd_vel) == (0.0, 0.0, 0.0)


def _step_at(engine: PolicyStepEngine, contract: PolicyContract, stamp_s: float) -> None:
    js, imu, _ = _tick_pair(contract, stamp_s)
    engine.on_joint_state(js)
    assert engine.on_imu(imu) is not None


def test_a_velocity_command_older_than_the_timeout_drops_to_zero() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend, cmd_vel_timeout_s=0.5)
    _, _, cmd = _tick_pair(contract, 1.00, vx=0.5)
    engine.on_cmd_vel(cmd)
    for i in range(26):
        _step_at(engine, contract, 1.00 + 0.02 * i)
    assert backend.seen_states[-1].cmd_vel[0] == pytest.approx(0.5)
    _step_at(engine, contract, 1.52)
    assert tuple(backend.seen_states[-1].cmd_vel) == (0.0, 0.0, 0.0)
    engine.on_cmd_vel(cmd)
    _step_at(engine, contract, 1.54)
    assert backend.seen_states[-1].cmd_vel[0] == pytest.approx(0.5)


def test_a_clock_jump_back_drops_the_last_velocity_command() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend, cmd_vel_timeout_s=0.5)
    _, _, cmd = _tick_pair(contract, 50.00, vx=0.5)
    engine.on_cmd_vel(cmd)
    _step_at(engine, contract, 50.00)
    assert backend.seen_states[-1].cmd_vel[0] == pytest.approx(0.5)
    _step_at(engine, contract, 2.00)
    _step_at(engine, contract, 2.60)
    assert tuple(backend.seen_states[-1].cmd_vel) == (0.0, 0.0, 0.0)


def test_a_velocity_command_is_clipped_to_the_command_range() -> None:
    contract = _contract(n_joints=12, control_dt_s=0.02)
    backend = _DeterministicEchoBackend(contract)
    engine = PolicyStepEngine(contract=contract, backend=backend, cmd_vel_limits=((-0.5, 0.5), (-0.3, 0.3), (-0.2, 0.2)))
    cmd = Twist()
    cmd.linear.x, cmd.linear.y, cmd.angular.z = 2.0, -1.0, 0.1
    engine.on_cmd_vel(cmd)
    _step_at(engine, contract, 1.00)
    assert tuple(backend.seen_states[-1].cmd_vel) == pytest.approx((0.5, -0.3, 0.1))
