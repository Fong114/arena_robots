from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from arena_robots.policies import POLICIES_SUBDIR, load_policy_assembly, robot_policies


def _write_policy(robot_dir: Path, name: str, default_angle: float) -> Path:
    path = robot_dir / POLICIES_SUBDIR / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "joint_scope": "legs_only",
                "joint_names": ["knee"],
                "default_angles": [default_angle],
                "assembly": {"drives": {"knee": {"kp": 100, "kd": 2, "command": "effort"}}},
            }
        )
    )
    return path


def test_a_drive_command_stays_a_string(tmp_path: Path) -> None:
    _write_policy(tmp_path, "walk", 0.1)
    assert robot_policies(tmp_path)["walk"].drives == {"knee": {"kp": 100.0, "kd": 2.0, "command": "effort"}}


def test_policy_files_are_parsed_once_until_one_changes(tmp_path: Path) -> None:
    path = _write_policy(tmp_path, "walk", 0.1)
    first = robot_policies(tmp_path)["walk"]
    assert robot_policies(tmp_path)["walk"] is first
    _write_policy(tmp_path, "walk", 0.3)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    changed = robot_policies(tmp_path)["walk"]
    assert changed is not first
    assert changed.initial_positions == {"knee": 0.3}


@pytest.mark.parametrize(
    ("joint_names", "default_angles"),
    [(["knee", "knee"], [0.1, 0.2]), (["knee", ""], [0.1, 0.2]), (["knee"], [float("nan")]), (["knee"], [True]), (["knee"], [0.1, 0.2])],
)
def test_a_policy_with_invalid_joints_is_rejected(tmp_path: Path, joint_names: list[str], default_angles: list[object]) -> None:
    path = _write_policy(tmp_path, "walk", 0.1)
    raw = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**raw, "joint_names": joint_names, "default_angles": default_angles}))
    with pytest.raises(ValueError, match="joint_names|default_angles"):
        load_policy_assembly(path)
