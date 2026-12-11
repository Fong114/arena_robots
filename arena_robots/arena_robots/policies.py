"""Assembly-level policy variants resolving drives, initial joint pose, mobile limits, and joint scope."""

from __future__ import annotations

import copy
import typing
from collections.abc import Mapping
from pathlib import Path

import attrs
import yaml

POLICIES_SUBDIR = Path("config") / "policies"
POLICY_CONTROLLER = "policy_controller"
"""ros2_control controller that takes the policy's joint position targets, in the order of its `joint_names`."""


@attrs.frozen(slots=True)
class PolicyAssemblySpec:
    """Assembly-time control, actuator, pose, and velocity envelope properties of one policy variant."""

    name: str
    contract_path: Path
    joint_scope: str
    initial_positions: dict[str, float]
    drives: dict[str, dict[str, float]]
    mobile: dict[str, typing.Any]


def deep_merge(base: Mapping[str, typing.Any], overlay_map: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Recursively merge overlay_map over a deep copy of base."""
    out = copy.deepcopy(dict(base))
    for key, val in overlay_map.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_policy_assembly(path: Path) -> PolicyAssemblySpec:
    """Load one policy YAML file into a PolicyAssemblySpec."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: policy YAML must be a mapping")
    joint_scope = str(raw["joint_scope"])
    if joint_scope not in {"legs_only", "whole_body"}:
        raise ValueError(f"{path}: invalid joint_scope {joint_scope!r}")
    joint_names = [str(j) for j in raw["joint_names"]]
    default_angles = [float(a) for a in raw["default_angles"]]
    if len(joint_names) != len(default_angles):
        raise ValueError(f"{path}: joint_names length ({len(joint_names)}) != default_angles length ({len(default_angles)})")
    initial_positions = dict(zip(joint_names, default_angles, strict=True))
    assembly_raw = raw.get("assembly") or {}
    if not isinstance(assembly_raw, dict):
        raise ValueError(f"{path}: 'assembly' must be a mapping")
    drives_raw = assembly_raw.get("drives") or {}
    if not isinstance(drives_raw, dict):
        raise ValueError(f"{path}: 'assembly.drives' must be a mapping")
    drives = {str(j): {str(k): float(v) for k, v in entry.items()} for j, entry in drives_raw.items()}
    mobile_raw = assembly_raw.get("mobile") or {}
    if not isinstance(mobile_raw, dict):
        raise ValueError(f"{path}: 'assembly.mobile' must be a mapping")
    return PolicyAssemblySpec(
        name=path.stem,
        contract_path=path,
        joint_scope=joint_scope,
        initial_positions=initial_positions,
        drives=drives,
        mobile=copy.deepcopy(mobile_raw),
    )


def robot_policies(robot_dir: Path) -> dict[str, PolicyAssemblySpec]:
    """All policy YAML specs declared under robots/<name>/config/policies/ keyed by variant name."""
    policies_dir = robot_dir / POLICIES_SUBDIR
    if not policies_dir.is_dir():
        return {}
    return {path.stem: load_policy_assembly(path) for path in sorted(policies_dir.glob("*.yaml"))}


def resolve_policy(robot_dir: Path, policy_name: str | None, *, default: str | None) -> PolicyAssemblySpec | None:
    """Resolve an optional policy variant name against the robot's declared policies."""
    available = robot_policies(robot_dir)
    if default is None and not available:
        if policy_name is not None:
            raise ValueError(f"robot {robot_dir.name!r} declares no policy variants (got policy={policy_name!r})")
        return None
    target = default if policy_name is None else policy_name
    if target is None or target not in available:
        raise ValueError(f"Unknown policy {target!r} for robot {robot_dir.name!r}; available: {sorted(available)}")
    return available[target]
