"""Pure sensor/command state dataclass and geometry helpers for arena_legged."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from arena_legged.contract import PolicyContract


@dataclass(frozen=True, slots=True)
class LeggedState:
    """Robot- and middleware-agnostic state snapshot passed to a PolicyBackend on each control tick."""

    sim_time_s: float
    dt_s: float
    base_ang_vel: tuple[float, float, float]
    base_quat_xyzw: tuple[float, float, float, float]
    joint_pos: Mapping[str, float]
    joint_vel: Mapping[str, float]
    cmd_vel: tuple[float, float, float]


def require_finite_vector(label: str, values: Sequence[float]) -> np.ndarray:
    """Convert a float sequence to float32 ndarray after verifying every element is finite."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite sensor input in {label}: {arr.tolist()}")
    return arr.astype(np.float32)


def projected_gravity(quat_xyzw: tuple[float, float, float, float]) -> np.ndarray:
    """Rotate world down (0, 0, -1) into the base frame from normalized quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        raise RuntimeError(f"Non-finite quaternion in base_quat_xyzw: {quat_xyzw!r}")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0:
        raise RuntimeError(f"Zero-norm quaternion in base_quat_xyzw: {quat_xyzw!r}")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            2.0 * (-z * x + w * y),
            -2.0 * (z * y + w * x),
            1.0 - 2.0 * (w * w + z * z),
        ],
        dtype=np.float32,
    )


def extract_joint_vectors(state: LeggedState, joint_names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Extract ordered float32 joint position and velocity vectors, raising KeyError or RuntimeError on faults."""
    n = len(joint_names)
    q = np.empty(n, dtype=np.float32)
    qd = np.empty(n, dtype=np.float32)
    for i, name in enumerate(joint_names):
        if name not in state.joint_pos:
            raise KeyError(f"Missing joint {name!r} in LeggedState.joint_pos")
        if name not in state.joint_vel:
            raise KeyError(f"Missing joint {name!r} in LeggedState.joint_vel")
        pos = float(state.joint_pos[name])
        vel = float(state.joint_vel[name])
        if not math.isfinite(pos):
            raise RuntimeError(f"Non-finite position for joint {name!r}: {pos}")
        if not math.isfinite(vel):
            raise RuntimeError(f"Non-finite velocity for joint {name!r}: {vel}")
        q[i] = pos
        qd[i] = vel
    return q, qd


def require_param_float(contract: PolicyContract, key: str) -> float:
    """The finite number the contract's backend_params holds under ``key``."""
    raw = contract.backend_params[key]
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"backend_params[{key!r}] must be numeric, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"backend_params[{key!r}] must be finite, got {raw!r}")
    return val


def require_cmd_scale(contract: PolicyContract) -> np.ndarray:
    """The contract's three finite backend_params cmd_scale factors."""
    raw = contract.backend_params["cmd_scale"]
    if not isinstance(raw, list | tuple) or len(raw) != 3:
        raise ValueError(f"backend_params['cmd_scale'] must have 3 elements, got {raw!r}")
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"backend_params['cmd_scale'] must be finite, got {raw!r}")
    return np.array(vals, dtype=np.float32)
