"""unitree_rl_gym 47-dim obs, backend-owned t0, TorchScript motion.pt ref, and reset."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from arena_legged.backends.unitree_rl_gym import UnitreeRlGymBackend
from arena_legged.contract import PolicyContract, load_policy_contract
from arena_legged.state import LeggedState
from arena_legged.weights import resolve_weights

POLICY_PATH = Path(__file__).resolve().parents[4] / "arena_robots" / "robots" / "g1" / "config" / "policies" / "rl_gym.yaml"


def _make_state(
    contract: PolicyContract,
    *,
    sim_time_s: float,
    dt_s: float = 0.02,
    ang_vel: tuple[float, float, float] = (0.4, -0.8, 1.2),
    cmd_vel: tuple[float, float, float] = (0.5, -0.3, 0.4),
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> LeggedState:
    joint_pos = {name: float(angle) + 0.05 * (i + 1) for i, (name, angle) in enumerate(zip(contract.joint_names, contract.default_angles, strict=True))}
    joint_vel = {name: 0.2 * (i + 1) for i, name in enumerate(contract.joint_names)}
    return LeggedState(
        sim_time_s=sim_time_s,
        dt_s=dt_s,
        base_ang_vel=ang_vel,
        base_quat_xyzw=quat_xyzw,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        cmd_vel=cmd_vel,
    )


def _reference_obs(
    contract: PolicyContract,
    state: LeggedState,
    last_action: np.ndarray,
    t0_s: float,
) -> np.ndarray:
    params = contract.backend_params
    ang_vel_scale = cast(float, params["ang_vel_scale"])
    dof_pos_scale = cast(float, params["dof_pos_scale"])
    dof_vel_scale = cast(float, params["dof_vel_scale"])
    gait_period_s = cast(float, params["gait_period_s"])
    cmd_scale = cast(list[float], params["cmd_scale"])

    x, y, z, w = state.base_quat_xyzw
    grav = np.array(
        [2.0 * (-z * x + w * y), -2.0 * (z * y + w * x), 1.0 - 2.0 * (w * w + z * z)],
        dtype=np.float32,
    )
    q = np.array([state.joint_pos[n] for n in contract.joint_names], dtype=np.float32)
    qd = np.array([state.joint_vel[n] for n in contract.joint_names], dtype=np.float32)
    q0 = np.array(contract.default_angles, dtype=np.float32)

    phase = ((state.sim_time_s - t0_s) % gait_period_s) / gait_period_s
    angle = 2.0 * math.pi * phase
    return np.concatenate(
        [
            np.array(state.base_ang_vel, dtype=np.float32) * ang_vel_scale,
            grav,
            np.array(state.cmd_vel, dtype=np.float32) * np.array(cmd_scale, dtype=np.float32),
            (q - q0) * dof_pos_scale,
            qd * dof_vel_scale,
            last_action,
            np.array([math.sin(angle), math.cos(angle)], dtype=np.float32),
        ]
    ).astype(np.float32)


def test_observation_targets_and_deterministic_reset_against_torchscript_ref() -> None:
    contract = load_policy_contract(POLICY_PATH)
    weights_path = resolve_weights(contract.weights)
    backend = UnitreeRlGymBackend(contract, weights_path)

    ref_mod = torch.jit.load(str(weights_path), map_location="cpu")
    ref_mod.eval()

    t0_s = 1.0
    state0 = _make_state(contract, sim_time_s=t0_s)
    state1 = _make_state(contract, sim_time_s=1.2)

    obs0 = backend.build_observation(state0)
    ref_obs0 = _reference_obs(contract, state0, np.zeros(12, dtype=np.float32), t0_s=t0_s)
    assert obs0.shape == (47,)
    np.testing.assert_allclose(obs0, ref_obs0, atol=1e-6)

    targets0 = backend.step(state0)
    with torch.no_grad():
        raw0 = ref_mod(torch.from_numpy(ref_obs0).unsqueeze(0)).squeeze(0).numpy()
    expected0 = contract.action_scale * raw0 + np.array(contract.default_angles, dtype=np.float32)
    assert tuple(targets0.keys()) == contract.joint_names
    np.testing.assert_allclose([targets0[n] for n in contract.joint_names], expected0, atol=1e-6)

    obs1 = backend.build_observation(state1)
    ref_obs1 = _reference_obs(contract, state1, raw0, t0_s=t0_s)
    np.testing.assert_allclose(obs1, ref_obs1, atol=1e-6)
    targets1 = backend.step(state1)
    with torch.no_grad():
        raw1 = ref_mod(torch.from_numpy(ref_obs1).unsqueeze(0)).squeeze(0).numpy()
    expected1 = contract.action_scale * raw1 + np.array(contract.default_angles, dtype=np.float32)
    np.testing.assert_allclose([targets1[n] for n in contract.joint_names], expected1, atol=1e-6)

    # reset() clears LSTM hidden/cell state, last_action, and backend-owned t0.
    backend.reset()
    replay0 = backend.step(_make_state(contract, sim_time_s=5.0))
    np.testing.assert_allclose(
        [replay0[n] for n in contract.joint_names],
        [targets0[n] for n in contract.joint_names],
        atol=1e-6,
    )


def test_missing_joint_and_nan_sensor_raise() -> None:
    contract = load_policy_contract(POLICY_PATH)
    backend = UnitreeRlGymBackend(contract, resolve_weights(contract.weights))
    state = _make_state(contract, sim_time_s=1.0)

    bad_pos = dict(state.joint_pos)
    del bad_pos[contract.joint_names[-1]]
    missing_state = LeggedState(
        sim_time_s=state.sim_time_s,
        dt_s=state.dt_s,
        base_ang_vel=state.base_ang_vel,
        base_quat_xyzw=state.base_quat_xyzw,
        joint_pos=bad_pos,
        joint_vel=state.joint_vel,
        cmd_vel=state.cmd_vel,
    )
    with pytest.raises(KeyError, match=contract.joint_names[-1]):
        backend.step(missing_state)

    nan_vel = dict(state.joint_vel)
    nan_vel[contract.joint_names[0]] = math.nan
    nan_state = LeggedState(
        sim_time_s=state.sim_time_s,
        dt_s=state.dt_s,
        base_ang_vel=state.base_ang_vel,
        base_quat_xyzw=state.base_quat_xyzw,
        joint_pos=state.joint_pos,
        joint_vel=nan_vel,
        cmd_vel=state.cmd_vel,
    )
    with pytest.raises(RuntimeError):
        backend.step(nan_state)
