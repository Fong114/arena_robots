"""Unitree rl_gym TorchScript locomotion backend (47-dim obs + backend-owned gait phase t0)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from arena_legged.contract import PolicyContract
from arena_legged.state import LeggedState, extract_joint_vectors, projected_gravity, require_finite_vector


class _TorchLstmRunner:
    """Typed wrapper around a TorchScript recurrent locomotion policy module."""

    def __init__(self, weights_path: Path) -> None:
        torch.set_num_threads(1)
        self._module: torch.jit.ScriptModule = torch.jit.load(str(weights_path), map_location="cpu")
        self._module.eval()

    def reset_memory(self) -> None:
        """Zero LSTM recurrent buffers inside the loaded TorchScript module."""
        for name, buf in self._module.named_buffers():
            if name in ("hidden_state", "cell_state"):
                buf.zero_()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Run one forward CPU inference step on a 1-D float32 observation vector."""
        with torch.no_grad():
            tensor = torch.from_numpy(obs).unsqueeze(0)
            return np.asarray(self._module(tensor).squeeze(0).cpu().numpy(), dtype=np.float32).reshape(-1)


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


class UnitreeRlGymBackend:
    """12-DOF unitree_rl_gym TorchScript backend owning phase origin t0 and LSTM state."""

    def __init__(self, contract: PolicyContract, weights_path: Path) -> None:
        self.contract = contract
        self._gait_period_s = _require_param_float(contract, "gait_period_s")
        if self._gait_period_s <= 0.0:
            raise ValueError(f"backend_params['gait_period_s'] must be > 0, got {self._gait_period_s}")
        self._ang_vel_scale = _require_param_float(contract, "ang_vel_scale")
        self._dof_pos_scale = _require_param_float(contract, "dof_pos_scale")
        self._dof_vel_scale = _require_param_float(contract, "dof_vel_scale")
        self._cmd_scale = _require_cmd_scale(contract)
        self._default_angles = np.array(contract.default_angles, dtype=np.float32)
        self._runner = _TorchLstmRunner(weights_path)
        self._runner(np.zeros(9 + 3 * len(contract.joint_names) + 2, dtype=np.float32))
        self._runner.reset_memory()
        self._t0_s: float | None = None
        self._last_action = np.zeros(len(contract.joint_names), dtype=np.float32)

    def reset(self) -> None:
        """Clear gait phase origin t0, previous action, and recurrent LSTM buffers."""
        self._t0_s = None
        self._last_action.fill(0.0)
        self._runner.reset_memory()

    def build_observation(self, state: LeggedState) -> np.ndarray:
        """Construct the 47-dim float32 unitree_rl_gym observation vector without mutating state."""
        t0_s = state.sim_time_s if self._t0_s is None else self._t0_s
        return self._build_observation(state, t0_s)

    def _build_observation(self, state: LeggedState, t0_s: float) -> np.ndarray:
        if not math.isfinite(state.sim_time_s):
            raise RuntimeError(f"Non-finite sim_time_s: {state.sim_time_s}")
        ang_vel = require_finite_vector("base_ang_vel", state.base_ang_vel) * self._ang_vel_scale
        gravity = projected_gravity(state.base_quat_xyzw)
        cmd = require_finite_vector("cmd_vel", state.cmd_vel) * self._cmd_scale
        q, qd = extract_joint_vectors(state, self.contract.joint_names)
        q_rel = (q - self._default_angles) * self._dof_pos_scale
        qd_scaled = qd * self._dof_vel_scale
        phase = ((state.sim_time_s - t0_s) % self._gait_period_s) / self._gait_period_s
        angle = 2.0 * math.pi * phase
        phase_vec = np.array([math.sin(angle), math.cos(angle)], dtype=np.float32)
        return np.concatenate([ang_vel, gravity, cmd, q_rel, qd_scaled, self._last_action, phase_vec]).astype(np.float32)

    def step(self, state: LeggedState) -> dict[str, float]:
        """Run one policy inference step and return named target joint positions (rad)."""
        t0_s = state.sim_time_s if self._t0_s is None else self._t0_s
        obs = self._build_observation(state, t0_s)
        try:
            raw = self._runner(obs)
        except Exception as exc:
            raise RuntimeError(f"TorchScript policy inference failed: {exc}") from exc

        expected_shape = (len(self.contract.joint_names),)
        if raw.shape != expected_shape or not np.all(np.isfinite(raw)):
            raise RuntimeError(f"Invalid policy output shape/values: {raw.shape}, expected {expected_shape}")

        self._t0_s = t0_s
        self._last_action = raw.copy()
        targets = self.contract.action_scale * raw + self._default_angles
        return dict(zip(self.contract.joint_names, map(float, targets), strict=True))
