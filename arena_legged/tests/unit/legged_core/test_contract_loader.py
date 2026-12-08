"""Strict policy contract loading with zero silent defaults."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from arena_legged.contract import PolicyContract, load_policy_contract

POLICIES_DIR = Path(__file__).resolve().parents[4] / "arena_robots" / "robots" / "g1" / "config" / "policies"
REQUIRED_KEYS = (
    "backend",
    "weights",
    "control_dt_s",
    "joint_scope",
    "joint_names",
    "default_angles",
    "action_scale",
    "imu_frames",
    "backend_params",
)


def _base_payload() -> dict[str, object]:
    return yaml.safe_load((POLICIES_DIR / "rl_gym.yaml").read_text())


def test_loads_real_rl_gym_and_rl_lab_v0_contracts() -> None:
    gym = load_policy_contract(POLICIES_DIR / "rl_gym.yaml")
    lab = load_policy_contract(POLICIES_DIR / "rl_lab_v0.yaml")

    assert isinstance(gym, PolicyContract)
    assert gym.backend == "unitree_rl_gym"
    assert gym.joint_scope == "legs_only"
    assert len(gym.joint_names) == 12
    assert len(gym.default_angles) == 12
    assert gym.control_dt_s == pytest.approx(0.02)
    assert gym.imu_frames == ("imu_sensor_link", "imu_in_pelvis", "pelvis")

    assert isinstance(lab, PolicyContract)
    assert lab.backend == "unitree_rl_lab"
    assert lab.joint_scope == "whole_body"
    assert len(lab.joint_names) == 29
    assert len(lab.default_angles) == 29
    assert lab.control_dt_s == pytest.approx(0.02)
    assert lab.imu_frames == ("imu_sensor_link", "imu_in_pelvis", "pelvis")

    with pytest.raises((AttributeError, TypeError)):
        # Frozen contract: the rejected assignment is the assertion, so the checker is told it is deliberate.
        gym.control_dt_s = 0.05  # type: ignore[misc]


@pytest.mark.parametrize("missing_key", REQUIRED_KEYS)
def test_missing_required_field_raises(tmp_path: Path, missing_key: str) -> None:
    payload = _base_payload()
    del payload[missing_key]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises((KeyError, ValueError)):
        load_policy_contract(path)


@pytest.mark.parametrize(
    "mutation",
    [
        {"control_dt_s": 0.0},
        {"control_dt_s": -0.02},
        {"imu_frames": []},
        {"default_angles": [0.0, 0.1]},
        {"joint_scope": "upper_only"},
        {"unexpected_key": 123},
    ],
)
def test_invalid_values_and_unknown_keys_raise(tmp_path: Path, mutation: dict[str, object]) -> None:
    payload = _base_payload()
    payload.update(mutation)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        load_policy_contract(path)
