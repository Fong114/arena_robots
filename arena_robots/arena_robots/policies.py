"""Assembly-level policy variants resolving drives, initial joint pose, mobile limits, and joint scope."""

from __future__ import annotations

import copy
import functools
import math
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
    drives: dict[str, dict[str, float | str]]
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


def _finite(raw: object, where: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        raise ValueError(f"{where} must be a finite number, got {raw!r}")
    return float(raw)


def policy_joints(raw: Mapping[str, typing.Any], where: str) -> tuple[str, dict[str, float]]:
    """The joint scope and the initial position of each joint, in `joint_names` order, of one policy YAML mapping."""
    joint_scope = raw["joint_scope"]
    if joint_scope not in ("legs_only", "whole_body"):
        raise ValueError(f"{where}: joint_scope must be legs_only or whole_body, got {joint_scope!r}")
    names = raw["joint_names"]
    if not isinstance(names, list | tuple) or not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"{where}: joint_names must be a non-empty sequence of non-empty strings, got {names!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: joint_names contains duplicates")
    angles = raw["default_angles"]
    if not isinstance(angles, list | tuple):
        raise ValueError(f"{where}: default_angles must be a sequence, got {angles!r}")
    if len(angles) != len(names):
        raise ValueError(f"{where}: joint_names length ({len(names)}) != default_angles length ({len(angles)})")
    return joint_scope, {name: _finite(angle, f"{where}: default_angles[{i}]") for i, (name, angle) in enumerate(zip(names, angles, strict=True))}


def load_policy_assembly(path: Path) -> PolicyAssemblySpec:
    """Load one policy YAML file into a PolicyAssemblySpec."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: policy YAML must be a mapping")
    joint_scope, initial_positions = policy_joints(raw, str(path))
    assembly_raw = raw.get("assembly") or {}
    if not isinstance(assembly_raw, dict):
        raise ValueError(f"{path}: 'assembly' must be a mapping")
    drives_raw = assembly_raw.get("drives") or {}
    if not isinstance(drives_raw, dict):
        raise ValueError(f"{path}: 'assembly.drives' must be a mapping")
    drives = {str(j): {str(k): str(v) if k == "command" else float(v) for k, v in entry.items()} for j, entry in drives_raw.items()}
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
    return dict(_load_policies(tuple((path, path.stat().st_mtime_ns) for path in sorted(policies_dir.glob("*.yaml")))))


@functools.lru_cache(maxsize=64)
def _load_policies(files: tuple[tuple[Path, int], ...]) -> tuple[tuple[str, PolicyAssemblySpec], ...]:
    """The parsed policy specs of the given files, memoized per path and modification time."""
    return tuple((path.stem, load_policy_assembly(path)) for path, _ in files)


def resolve_policy(robot_dir: Path, policy_name: str | None, *, default: str | None) -> PolicyAssemblySpec | None:
    """Resolve an optional policy variant name against the robot's declared policies."""
    available = robot_policies(robot_dir)
    if default is None and not available:
        if policy_name is not None:
            raise ValueError(f"robot {robot_dir.name!r} declares no policy variants (got policy={policy_name!r})")
        return None
    target = default if policy_name is None else policy_name
    if target is None or target not in available:
        raise ValueError(f"Unknown policy {target!r} for robot {robot_dir.name!r}, available: {sorted(available)}")
    return available[target]
