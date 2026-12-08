"""Unitree rl_lab v0 ONNX Runtime backend (per-term 5-frame history, oldest first)."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from arena_legged.contract import PolicyContract
from arena_legged.state import LeggedState, extract_joint_vectors, projected_gravity, require_finite_vector


def _require_param_float(contract: PolicyContract, key: str) -> float:
    raw = contract.backend_params[key]
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"backend_params[{key!r}] must be numeric, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"backend_params[{key!r}] must be finite, got {raw!r}")
    return val


def _require_cmd_scale(contract: PolicyContract) -> np.ndarray:
    raw = contract.backend_params["cmd_scale"]
    if not isinstance(raw, list | tuple) or len(raw) != 3:
        raise ValueError(f"backend_params['cmd_scale'] must have 3 elements, got {raw!r}")
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"backend_params['cmd_scale'] must be finite, got {raw!r}")
    return np.array(vals, dtype=np.float32)


def _require_history_length(contract: PolicyContract) -> int:
    raw = contract.backend_params["history_length"]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"backend_params['history_length'] must be a positive integer, got {raw!r}")
    return raw


class UnitreeRlLabBackend:
    """29-DOF whole-body unitree_rl_lab v0 ONNX backend with per-term stacked history."""

    def __init__(self, contract: PolicyContract, weights_path: Path) -> None:
        self.contract = contract
        self._history_length = _require_history_length(contract)
        self._ang_vel_scale = _require_param_float(contract, "ang_vel_scale")
        self._dof_pos_scale = _require_param_float(contract, "dof_pos_scale")
        self._dof_vel_scale = _require_param_float(contract, "dof_vel_scale")
        self._cmd_scale = _require_cmd_scale(contract)
        self._default_angles = np.array(contract.default_angles, dtype=np.float32)

        n_joints = len(contract.joint_names)
        self._expected_obs_dim = self._history_length * (9 + 3 * n_joints)

        try:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(weights_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load ONNX session from {weights_path}: {exc}") from exc

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"Expected single ONNX input/output, got {len(inputs)} inputs and {len(outputs)} outputs")
        in_shape = inputs[0].shape
        out_shape = outputs[0].shape
        if len(in_shape) != 2 or in_shape[1] != self._expected_obs_dim:
            raise RuntimeError(f"ONNX input shape mismatch: got {in_shape}, expected [1, {self._expected_obs_dim}]")
        if len(out_shape) != 2 or out_shape[1] != n_joints:
            raise RuntimeError(f"ONNX output shape mismatch: got {out_shape}, expected [1, {n_joints}]")

        self._input_name = inputs[0].name
        self._session.run(None, {self._input_name: np.zeros((1, self._expected_obs_dim), dtype=np.float32)})
        self._buffers: tuple[deque[np.ndarray], ...] = tuple(deque(maxlen=self._history_length) for _ in range(6))
        self._last_action = np.zeros(n_joints, dtype=np.float32)

    def reset(self) -> None:
        """Clear all per-term history ring buffers and zero previous action."""
        for buf in self._buffers:
            buf.clear()
        self._last_action.fill(0.0)

    def _term_vectors(self, state: LeggedState) -> tuple[np.ndarray, ...]:
        ang_vel = require_finite_vector("base_ang_vel", state.base_ang_vel) * self._ang_vel_scale
        gravity = projected_gravity(state.base_quat_xyzw)
        cmd = require_finite_vector("cmd_vel", state.cmd_vel) * self._cmd_scale
        q, qd = extract_joint_vectors(state, self.contract.joint_names)
        q_rel = (q - self._default_angles) * self._dof_pos_scale
        qd_scaled = qd * self._dof_vel_scale
        return (ang_vel, gravity, cmd, q_rel, qd_scaled, self._last_action.copy())

    def _stack_terms(self, terms: tuple[np.ndarray, ...], *, commit: bool) -> np.ndarray:
        first_frame = len(self._buffers[0]) == 0
        stacked: list[np.ndarray] = []
        for buf, term in zip(self._buffers, terms, strict=True):
            if first_frame:
                frames = [term] * self._history_length
            else:
                frames = [*list(buf)[1:], term] if len(buf) == self._history_length else [*list(buf), term]
            stacked.append(np.concatenate(frames))
            if commit:
                if first_frame:
                    for _ in range(self._history_length):
                        buf.append(term.copy())
                else:
                    buf.append(term.copy())
        obs = np.concatenate(stacked)[None, :].astype(np.float32)
        if obs.shape != (1, self._expected_obs_dim):
            raise RuntimeError(f"Observation shape mismatch: {obs.shape} != (1, {self._expected_obs_dim})")
        return obs

    def build_observation(self, state: LeggedState) -> np.ndarray:
        """Preview the (1, 480) per-term stacked observation tensor without mutating ring buffers."""
        return self._stack_terms(self._term_vectors(state), commit=False)

    def step(self, state: LeggedState) -> dict[str, float]:
        """Push observation terms into history buffers, run ONNX inference, and return named targets (rad)."""
        terms = self._term_vectors(state)
        obs = self._stack_terms(terms, commit=False)
        try:
            outputs = self._session.run(None, {self._input_name: obs})
        except Exception as exc:
            raise RuntimeError(f"ONNX Runtime inference failed: {exc}") from exc

        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        expected = (len(self.contract.joint_names),)
        if raw.shape != expected or not np.all(np.isfinite(raw)):
            raise RuntimeError(f"Invalid ONNX policy output shape/values: {raw.shape}, expected {expected}")

        self._stack_terms(terms, commit=True)
        self._last_action = raw.copy()
        targets = self.contract.action_scale * raw + self._default_angles
        return dict(zip(self.contract.joint_names, map(float, targets), strict=True))
