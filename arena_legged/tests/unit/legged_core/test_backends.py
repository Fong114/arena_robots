"""PolicyBackend registry and factory dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena_legged.backends import BACKEND_REGISTRY, PolicyBackend, create_backend
from arena_legged.backends.unitree_rl_gym import UnitreeRlGymBackend
from arena_legged.backends.unitree_rl_lab import UnitreeRlLabBackend
from arena_legged.contract import PolicyContract, load_policy_contract
from arena_legged.weights import resolve_weights

POLICIES_DIR = Path(__file__).resolve().parents[4] / "arena_robots" / "robots" / "g1" / "config" / "policies"


@pytest.mark.network
def test_registry_instantiates_registered_backends_and_rejects_unknown() -> None:
    assert {"unitree_rl_gym", "unitree_rl_lab"} <= set(BACKEND_REGISTRY)

    gym_contract = load_policy_contract(POLICIES_DIR / "rl_gym.yaml")
    gym_backend = create_backend(gym_contract, resolve_weights(gym_contract.weights))
    assert isinstance(gym_backend, UnitreeRlGymBackend)
    assert isinstance(gym_backend, PolicyBackend)

    lab_contract = load_policy_contract(POLICIES_DIR / "rl_lab_v0.yaml")
    lab_backend = create_backend(lab_contract, resolve_weights(lab_contract.weights))
    assert isinstance(lab_backend, UnitreeRlLabBackend)
    assert isinstance(lab_backend, PolicyBackend)

    bad_contract = PolicyContract(
        backend="unknown_backend_xyz",
        weights=gym_contract.weights,
        control_dt_s=gym_contract.control_dt_s,
        joint_scope=gym_contract.joint_scope,
        joint_names=gym_contract.joint_names,
        default_angles=gym_contract.default_angles,
        action_scale=gym_contract.action_scale,
        imu_frames=gym_contract.imu_frames,
        backend_params=gym_contract.backend_params,
    )
    with pytest.raises(KeyError) as exc_info:
        create_backend(bad_contract, resolve_weights(gym_contract.weights))
    assert "unitree_rl_gym" in str(exc_info.value)
    assert "unitree_rl_lab" in str(exc_info.value)
