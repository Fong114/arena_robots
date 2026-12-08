"""unitree_rl_lab v0 480-dim per-term 5-frame history ONNX backend."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime as ort
import pytest
from arena_legged.backends.unitree_rl_lab import UnitreeRlLabBackend
from arena_legged.contract import PolicyContract, load_policy_contract
from arena_legged.state import LeggedState
from arena_legged.weights import resolve_weights

POLICY_PATH = Path(__file__).resolve().parents[4] / "arena_robots" / "robots" / "g1" / "config" / "policies" / "rl_lab_v0.yaml"


def _make_state(contract: PolicyContract, step_idx: int) -> LeggedState:
    return LeggedState(
        sim_time_s=step_idx * contract.control_dt_s,
        dt_s=contract.control_dt_s,
        base_ang_vel=(0.1 * (step_idx + 1), -0.2 * (step_idx + 1), 0.3 * (step_idx + 1)),
        base_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        joint_pos={n: float(a) + 0.01 * (i + 1) + 0.002 * step_idx for i, (n, a) in enumerate(zip(contract.joint_names, contract.default_angles, strict=True))},
        joint_vel={n: 0.05 * (i + 1) + 0.01 * step_idx for i, n in enumerate(contract.joint_names)},
        cmd_vel=(0.4, -0.1, 0.15),
    )


def _unitree_reference_terms(
    contract: PolicyContract,
    state: LeggedState,
    last_action: np.ndarray,
) -> tuple[np.ndarray, ...]:
    params = contract.backend_params
    ang_vel_scale = cast(float, params["ang_vel_scale"])
    dof_pos_scale = cast(float, params["dof_pos_scale"])
    dof_vel_scale = cast(float, params["dof_vel_scale"])
    cmd_scale = np.array(cast(list[float], params["cmd_scale"]), dtype=np.float32)
    x, y, z, w = state.base_quat_xyzw
    grav = np.array(
        [2.0 * (-z * x + w * y), -2.0 * (z * y + w * x), 1.0 - 2.0 * (w * w + z * z)],
        dtype=np.float32,
    )
    q = np.array([state.joint_pos[n] for n in contract.joint_names], dtype=np.float32)
    qd = np.array([state.joint_vel[n] for n in contract.joint_names], dtype=np.float32)
    q0 = np.array(contract.default_angles, dtype=np.float32)
    return (
        np.array(state.base_ang_vel, dtype=np.float32) * ang_vel_scale,
        grav,
        np.array(state.cmd_vel, dtype=np.float32) * cmd_scale,
        (q - q0) * dof_pos_scale,
        qd * dof_vel_scale,
        last_action.astype(np.float32),
    )


def test_per_term_5_frame_history_matches_unitree_reference_and_runs_v0_onnx() -> None:
    contract = load_policy_contract(POLICY_PATH)
    weights_path = resolve_weights(contract.weights)
    backend = UnitreeRlLabBackend(contract, weights_path)

    session = ort.InferenceSession(str(weights_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    assert session.get_inputs()[0].shape == [1, 480]

    ref_buffers: tuple[deque[np.ndarray], ...] = tuple(deque(maxlen=5) for _ in range(6))
    ref_last_action = np.zeros(29, dtype=np.float32)

    for k in range(7):
        state = _make_state(contract, k)
        obs = backend.build_observation(state)
        assert obs.shape == (1, 480)
        assert obs.dtype == np.float32

        terms = _unitree_reference_terms(contract, state, ref_last_action)
        if k == 0:
            for buf, term in zip(ref_buffers, terms, strict=True):
                for _ in range(5):
                    buf.append(term.copy())
        else:
            for buf, term in zip(ref_buffers, terms, strict=True):
                buf.append(term.copy())
        ref_obs = np.concatenate([np.concatenate(list(buf)) for buf in ref_buffers])[None, :].astype(np.float32)
        np.testing.assert_allclose(obs, ref_obs, atol=1e-6)

        targets = backend.step(state)
        assert tuple(targets.keys()) == contract.joint_names
        target_vec = np.array([targets[n] for n in contract.joint_names], dtype=np.float32)
        assert np.all(np.isfinite(target_vec))

        ref_raw = np.asarray(session.run(None, {input_name: ref_obs})[0], dtype=np.float32).reshape(-1)
        ref_targets = contract.action_scale * ref_raw + np.array(contract.default_angles, dtype=np.float32)
        np.testing.assert_allclose(target_vec, ref_targets, atol=1e-6)
        ref_last_action = ref_raw

    # reset() clears ring buffers and last_action so next step replicates frame-0 5-copy fill.
    backend.reset()
    replay0 = backend.step(_make_state(contract, 0))
    first0 = UnitreeRlLabBackend(contract, weights_path).step(_make_state(contract, 0))
    np.testing.assert_allclose(
        [replay0[n] for n in contract.joint_names],
        [first0[n] for n in contract.joint_names],
        atol=1e-6,
    )


def test_missing_joint_and_bad_onnx_shape_raise() -> None:
    contract = load_policy_contract(POLICY_PATH)
    weights_path = resolve_weights(contract.weights)
    backend = UnitreeRlLabBackend(contract, weights_path)
    state = _make_state(contract, 0)
    bad_pos = dict(state.joint_pos)
    del bad_pos[contract.joint_names[5]]
    with pytest.raises(KeyError, match=contract.joint_names[5]):
        backend.step(
            LeggedState(
                sim_time_s=state.sim_time_s,
                dt_s=state.dt_s,
                base_ang_vel=state.base_ang_vel,
                base_quat_xyzw=state.base_quat_xyzw,
                joint_pos=bad_pos,
                joint_vel=state.joint_vel,
                cmd_vel=state.cmd_vel,
            )
        )

    from types import MappingProxyType

    # Real v0 ONNX expects [1, 480] input; a 12-joint x 5-frame contract expects [1, 225].
    wrong_in_contract = PolicyContract(
        backend=contract.backend,
        weights=contract.weights,
        control_dt_s=contract.control_dt_s,
        joint_scope=contract.joint_scope,
        joint_names=contract.joint_names[:12],
        default_angles=contract.default_angles[:12],
        action_scale=contract.action_scale,
        imu_frames=contract.imu_frames,
        backend_params=contract.backend_params,
    )
    with pytest.raises(RuntimeError, match="input shape"):
        UnitreeRlLabBackend(wrong_in_contract, weights_path)

    # 157 joints x 1 frame yields 480 obs inputs, exposing output mismatch against v0's 29 actions.
    wrong_out_names = tuple(f"j_{i}" for i in range(157))
    wrong_out_params = MappingProxyType({**contract.backend_params, "history_length": 1})
    wrong_out_contract = PolicyContract(
        backend=contract.backend,
        weights=contract.weights,
        control_dt_s=contract.control_dt_s,
        joint_scope=contract.joint_scope,
        joint_names=wrong_out_names,
        default_angles=tuple(0.0 for _ in wrong_out_names),
        action_scale=contract.action_scale,
        imu_frames=contract.imu_frames,
        backend_params=wrong_out_params,
    )
    with pytest.raises(RuntimeError, match="output shape"):
        UnitreeRlLabBackend(wrong_out_contract, weights_path)
