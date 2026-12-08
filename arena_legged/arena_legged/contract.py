"""Strict YAML loader and URDF joint validator for arena_legged PolicyContract definitions."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

import yaml

JointScope = Literal["legs_only", "whole_body"]

_VALID_SCOPES = frozenset({"legs_only", "whole_body"})
_REQUIRED_KEYS = frozenset(
    {
        "backend",
        "weights",
        "control_dt_s",
        "joint_scope",
        "joint_names",
        "default_angles",
        "action_scale",
        "imu_frames",
        "backend_params",
    }
)
_OPTIONAL_KEYS = frozenset({"assembly"})


@dataclass(frozen=True, slots=True)
class PolicyContract:
    """Validated immutable execution contract for a legged locomotion or whole-body policy."""

    backend: str
    weights: str
    control_dt_s: float
    joint_scope: JointScope
    joint_names: tuple[str, ...]
    default_angles: tuple[float, ...]
    action_scale: float
    imu_frames: tuple[str, ...]
    backend_params: Mapping[str, object]


def _require_non_empty_str(raw: object, field: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"PolicyContract {field!r} must be a non-empty string, got {raw!r}")
    return raw


def _require_finite_float(raw: object, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"PolicyContract {field!r} must be a number, got {raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"PolicyContract {field!r} must be finite, got {raw!r}")
    return value


def _require_str_tuple(raw: object, field: str) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple) or not raw:
        raise ValueError(f"PolicyContract {field!r} must be a non-empty sequence of strings")
    items: list[str] = []
    for idx, elem in enumerate(raw):
        items.append(_require_non_empty_str(elem, f"{field}[{idx}]"))
    return tuple(items)


def load_policy_contract(path: Path) -> PolicyContract:
    """Parse and strictly validate a policy YAML file into an immutable PolicyContract."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"PolicyContract YAML at {path} must be a mapping")
    keys = {str(k) for k in raw}
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise KeyError(f"PolicyContract {path} is missing required keys: {sorted(missing)}")
    unknown = keys - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise ValueError(f"PolicyContract {path} has unknown keys: {sorted(unknown)}")
    if "assembly" in raw and not isinstance(raw["assembly"], dict):
        raise ValueError(f"PolicyContract {path} 'assembly' must be a mapping")

    backend = _require_non_empty_str(raw["backend"], "backend")
    weights = _require_non_empty_str(raw["weights"], "weights")
    control_dt_s = _require_finite_float(raw["control_dt_s"], "control_dt_s")
    if control_dt_s <= 0.0:
        raise ValueError(f"PolicyContract 'control_dt_s' must be > 0, got {control_dt_s}")

    scope_raw = _require_non_empty_str(raw["joint_scope"], "joint_scope")
    if scope_raw not in _VALID_SCOPES:
        raise ValueError(f"PolicyContract 'joint_scope' must be one of {sorted(_VALID_SCOPES)}, got {scope_raw!r}")
    joint_scope = cast(JointScope, scope_raw)

    joint_names = _require_str_tuple(raw["joint_names"], "joint_names")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(f"PolicyContract {path} contains duplicate joint names")

    angles_raw = raw["default_angles"]
    if not isinstance(angles_raw, list | tuple):
        raise ValueError("PolicyContract 'default_angles' must be a sequence")
    default_angles = tuple(_require_finite_float(v, f"default_angles[{i}]") for i, v in enumerate(angles_raw))
    if len(default_angles) != len(joint_names):
        raise ValueError(f"PolicyContract 'default_angles' length ({len(default_angles)}) != 'joint_names' length ({len(joint_names)})")

    action_scale = _require_finite_float(raw["action_scale"], "action_scale")
    imu_frames = _require_str_tuple(raw["imu_frames"], "imu_frames")

    bp_raw = raw["backend_params"]
    if not isinstance(bp_raw, dict):
        raise ValueError("PolicyContract 'backend_params' must be a mapping")

    return PolicyContract(
        backend=backend,
        weights=weights,
        control_dt_s=control_dt_s,
        joint_scope=joint_scope,
        joint_names=joint_names,
        default_angles=default_angles,
        action_scale=action_scale,
        imu_frames=imu_frames,
        backend_params=MappingProxyType({str(k): v for k, v in bp_raw.items()}),
    )


def validate_urdf_joints(urdf_path: Path, contract: PolicyContract) -> None:
    """Verify every joint declared in the PolicyContract exists in the served URDF."""
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    urdf_joints = {el.get("name", "") for el in root.findall("joint")}
    missing = [name for name in contract.joint_names if name not in urdf_joints]
    if missing:
        raise ValueError(f"URDF {urdf_path} is missing contract joint(s): {', '.join(missing)}")


def validate_sim_tick(control_dt_s: float, sim_tick_s: float) -> None:
    """Require the contract control period to be a whole multiple of the simulator exchange step, naming both rates in hertz."""
    if not (math.isfinite(control_dt_s) and control_dt_s > 0.0):
        raise ValueError(f"contract control_dt_s must be a positive period, got {control_dt_s}")
    if not (math.isfinite(sim_tick_s) and sim_tick_s > 0.0):
        raise ValueError(f"sim_tick_s must be a positive simulator exchange step, got {sim_tick_s}")
    steps = round(control_dt_s / sim_tick_s)
    if steps < 1 or abs(control_dt_s - steps * sim_tick_s) >= 1e-9:
        raise ValueError(f"policy contract control_dt_s={control_dt_s:g} s ({1.0 / control_dt_s:.1f} Hz) is not a whole multiple of the simulator exchange step sim_tick_s={sim_tick_s:g} s ({1.0 / sim_tick_s:.1f} Hz)")
